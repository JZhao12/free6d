"""
Full YCB-V `test_all` Live Side-by-Side Demo Video Renderer (Milestone M3 / Feature F13).

Compares:
  - Left : Original Free6D (Offline Unbatched: SAM2-L AMG + DINOv3-L CLS + DINOv3-L L19 PoseEstimator)
  - Right: StreamSym-6D (Dir A+B+C: FastGPUAMG keyframe + SAM2-Tiny Streaming Tracker
                         + SharedDINOv3 ViT-B/16 L9 @ 336 + SymmetryGroupManager
                         + DepthSilhouetteDecoupledRefiner + SpecularRobustMatcher)

Strict Data Isolation:
  - NEVER reads dataset ground-truth JSON files.
  - Uses pure live Stage-1 discovery on keyframe 0 (and auto-reinit if needed) against
    cached YCB-V descriptors (`descriptors_dinov3_vitl16_pyrender_level0.pth`).
  - Uses label-free telemetry only: `Sil-IoU`, `Depth Res (mm)`, and rolling 60-frame
    temporal jitter (`dt` mm/frame, `dR` deg/frame, active tracked count).
  - Never emits quantitative CSV/JSON tables into `outputs/next_bop23/`, `results/`, or `paper/`.

Usage:
    unset DISPLAY
    PYOPENGL_PLATFORM=egl flock /tmp/free6d_gpu.lock \\
      /home/work/miniforge3/envs/free6d/bin/python -m src.scripts.render_ycbv_test_all_demo
"""
from __future__ import annotations

import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import argparse
import collections
import json
import math
import os.path as osp
import subprocess
import time
from types import SimpleNamespace
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.dataloader.bop import load_rgb_uint8
from src.model.dinov3 import CustomDINOv3
from src.model.loss import PairwiseSimilarity
from src.model.sam2 import CustomSam2AutomaticMaskGenerator, load_sam2
from src.model.utils import Detections
from src.next.batched_refiner import BatchedPoseConfig, BatchedPoseEstimator
from src.next.decoupled_refine import (
    DecoupledRefineConfig,
    DepthSilhouetteDecoupledRefiner,
    filter_stage1_detections,
)
from src.next.fast_sam2 import FastGPUAMG, SAM2StreamingTracker
from src.next.gl_context import reset_shared_offscreen_renderer
from src.next.shared_features import SharedDINOv3Encoder
from src.next.specular_matching import SpecularRobustMatcher
from src.next.specular_render import (
    SpecularTemplateRenderer,
    build_lighting_invariant_bank_entry,
    classify_object_material_from_templates,
    should_apply_stage1_tone_remap,
    suppress_specular_for_sam2,
)
from src.next.symmetry import SymmetryGroupManager
from src.pose.bop_io import cad_dir, load_models_info
from src.pose.estimator import PoseConfig, PoseEstimator
from src.pose.features import DenseDINOv3
from src.pose.render import ObjectRenderer
from src.pose.templates import TemplateBank
from src.robot.hud_video import draw_oriented_bbox_and_axes
from src.scripts.visualize_results import _clay_shade, obj_color

DEFAULT_TEST_ALL_DIR = "/home/work/jianyu/Pose-Pipeline/datasets/ycbv/test_all"
DEFAULT_BOP_ROOT = "./datasets/bop23_challenge"
DEFAULT_OUT_MP4 = "outputs/next_m1_m4/videos/demo_1_ycbv_test_all_streamsym_vs_baseline.mp4"
DEFAULT_CLIPS = "000048:1601:250,000059:151:250"

HEADER_H = 52
CANVAS_H = 480
PANEL_W = 640
FRAME_W = PANEL_W * 2  # 1280
FOOTER_H = 84
FRAME_H = HEADER_H + CANVAS_H + FOOTER_H  # 616 (even)


class _SpecularHybridBank:
    """Routes gated specular/metallic objects to 3-rig Cook-Torrance PBR entries."""

    def __init__(self, base_bank: TemplateBank, overrides: Dict[int, Dict]):
        self.base_bank = base_bank
        self.overrides = overrides

    def get(self, obj_id: int) -> Dict:
        oid = int(obj_id)
        if oid in self.overrides:
            return self.overrides[oid]
        return self.base_bank.get(oid)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Render YCB-V test_all live comparison demo video.")
    p.add_argument("--test_all_dir", default=DEFAULT_TEST_ALL_DIR)
    p.add_argument("--bop_root", default=DEFAULT_BOP_ROOT)
    p.add_argument("--out_mp4", default=DEFAULT_OUT_MP4)
    p.add_argument(
        "--clips",
        default=DEFAULT_CLIPS,
        help="Comma-separated <scene>:<start_frame>:<num_frames> specs (1-indexed).",
    )
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--fps", type=float, default=25.0)
    p.add_argument("--crf", type=int, default=23)
    p.add_argument("--track", choices=["rgbd", "rgb"], default="rgbd")
    p.add_argument("--stage1_min_score", type=float, default=0.50)
    p.add_argument("--max_objs", type=int, default=6)
    p.add_argument("--reinit_patience", type=int, default=3)
    p.add_argument("--transition_sec", type=float, default=0.5)
    p.add_argument("--device", default="cuda")
    return p


def parse_clips_spec(clips_str: str) -> List[Tuple[int, int, int]]:
    """Parse '<scene>:<start_frame>:<num_frames>,...' into [(scene_id, start_frame, num_frames)]."""
    clips: List[Tuple[int, int, int]] = []
    for raw in str(clips_str).split(","):
        tok = raw.strip()
        if not tok:
            continue
        parts = tok.split(":")
        if len(parts) != 3:
            raise ValueError(f"Invalid clip spec {tok!r}; expected <scene>:<start_frame>:<num_frames>")
        try:
            sc = int(parts[0])
            start = int(parts[1])
            count = int(parts[2])
        except ValueError as exc:
            raise ValueError(f"Non-integer field in clip spec {tok!r}") from exc
        if sc < 0 or start < 1 or count < 1:
            raise ValueError(f"Clip spec values out of range in {tok!r}")
        clips.append((sc, start, count))
    if not clips:
        raise ValueError("At least one valid clip must be specified in --clips")
    return clips


def select_top1_per_object(
    dets: Sequence[Dict],
    max_objs: int = 6,
) -> List[Dict]:
    """Keep the highest-scoring detection per unique `obj_id`, capped to `max_objs`."""
    best_by_oid: Dict[int, Dict] = {}
    for d in dets:
        oid = int(d["obj_id"])
        sc = float(d["score"])
        prev = best_by_oid.get(oid)
        if prev is None or sc > float(prev["score"]):
            best_by_oid[oid] = d
    ordered = sorted(best_by_oid.values(), key=lambda x: -float(x["score"]))
    if max_objs > 0:
        ordered = ordered[: int(max_objs)]
    return ordered


def compute_pose_jitter(
    prev_by_oid: Dict[int, Tuple[np.ndarray, np.ndarray]],
    curr_poses: Sequence[Optional[Dict]],
) -> Tuple[Optional[float], Optional[float], Dict[int, Tuple[np.ndarray, np.ndarray]]]:
    """
    Compute median frame-to-frame translation (mm) and rotation (deg) delta across
    shared `obj_id`s between consecutive frames, plus the updated pose map.
    """
    dts: List[float] = []
    drs: List[float] = []
    curr_by_oid: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for p in curr_poses:
        if p is None:
            continue
        oid = int(p["obj_id"])
        R = np.asarray(p["R"], dtype=np.float64).reshape(3, 3)
        t = np.asarray(p["t"], dtype=np.float64).reshape(3)
        curr_by_oid[oid] = (R, t)
        if oid in prev_by_oid:
            R_prev, t_prev = prev_by_oid[oid]
            dts.append(float(np.linalg.norm(t - t_prev)))
            tr = float(np.trace(R @ R_prev.T))
            cos_a = float(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))
            drs.append(float(math.degrees(math.acos(cos_a))))
    med_dt = float(np.median(dts)) if dts else None
    med_dr = float(np.median(drs)) if drs else None
    return med_dt, med_dr, curr_by_oid


def compute_label_free_metrics(
    dets: Sequence[Dict],
    poses: Sequence[Optional[Dict]],
    rendered_depths: Sequence[Optional[np.ndarray]],
    sensor_depth_mm: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """
    Compute label-free Sil-IoU (rendered CAD silhouette vs segmentation mask) and
    Depth Res (median |Z_render - Z_sensor| in mm on valid overlapping pixels).
    """
    sil_ious: List[float] = []
    depth_res: List[float] = []
    for d, p, r_depth in zip(dets, poses, rendered_depths):
        if p is None or r_depth is None:
            continue
        q_mask = np.asarray(d["mask"], dtype=bool)
        r_mask = np.asarray(r_depth > 0.0, dtype=bool)
        union = int(np.count_nonzero(q_mask | r_mask))
        if union > 0:
            inter = int(np.count_nonzero(q_mask & r_mask))
            sil_ious.append(float(inter) / float(union))
        if sensor_depth_mm is not None:
            valid = q_mask & r_mask & (sensor_depth_mm > 10.0)
            if int(np.count_nonzero(valid)) >= 20:
                res = np.abs(r_depth[valid] - sensor_depth_mm[valid])
                depth_res.append(float(np.median(res)))
    return {
        "sil_iou": float(np.median(sil_ious)) if sil_ious else None,
        "depth_res_mm": float(np.median(depth_res)) if depth_res else None,
    }


def render_pose_overlay(
    rgb: np.ndarray,
    K: np.ndarray,
    dets: Sequence[Dict],
    poses: Sequence[Optional[Dict]],
    renderer: ObjectRenderer,
    mesh_extents: Dict[int, np.ndarray],
    mesh_centroids: Dict[int, np.ndarray],
    clay_alpha: float = 0.18,
) -> Tuple[np.ndarray, List[Optional[np.ndarray]]]:
    """
    Render subtle z-buffered CAD clay tint, 2 px anti-aliased CAD silhouette contours,
    3D oriented bounding boxes + XYZ axes, and compact clamped `#obj_id` badges.
    Returns `(annotated_rgb, per_det_rendered_depth_list)`.
    """
    H, W = rgb.shape[:2]
    zbuf = np.full((H, W), np.inf, dtype=np.float32)
    label = np.full((H, W), -1, dtype=np.int32)
    fill = np.zeros((H, W, 3), dtype=np.float32)
    rendered_depths: List[Optional[np.ndarray]] = [None] * len(poses)

    valid_indices: List[int] = []
    for i, p in enumerate(poses):
        if p is None:
            continue
        oid = int(p["obj_id"])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.asarray(p["R"], dtype=np.float64).reshape(3, 3)
        T[:3, 3] = np.asarray(p["t"], dtype=np.float64).reshape(3)
        if T[2, 3] <= 10.0:
            continue
        _, depth_r = renderer.render(oid, T, K, (H, W))
        rendered_depths[i] = depth_r
        valid_indices.append(i)
        vis = (depth_r > 0.0) & (depth_r < zbuf)
        if not vis.any():
            continue
        shade = _clay_shade(depth_r, K)
        col = np.asarray(obj_color(oid), dtype=np.float32)
        clay_rgb = (0.65 * (255.0 * (0.35 + 0.60 * shade))[..., None] + 0.35 * col[None, None, :])
        fill[vis] = clay_rgb[vis]
        zbuf[vis] = depth_r[vis]
        label[vis] = i

    out = rgb.astype(np.float32)
    fg = label >= 0
    if fg.any():
        out[fg] = (1.0 - clay_alpha) * out[fg] + clay_alpha * fill[fg]
    out_u8 = np.clip(out + 0.5, 0, 255).astype(np.uint8)

    order = sorted(valid_indices, key=lambda idx: -float(poses[idx]["t"][2]))
    for idx in order:
        p = poses[idx]
        oid = int(p["obj_id"])
        col = tuple(int(c) for c in obj_color(oid))
        m_vis = (label == idx).astype(np.uint8)
        if m_vis.any():
            contours, _ = cv2.findContours(m_vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out_u8, contours, -1, col, 2, cv2.LINE_AA)
        out_u8 = draw_oriented_bbox_and_axes(
            out_u8,
            p["R"],
            p["t"],
            K,
            mesh_extents[oid],
            mesh_centroids[oid],
            color_rgb=col,
            thickness=2,
            draw_axes=True,
        )

    # Draw compact `#obj_id` badge clamped strictly inside frame bounds
    for idx in order:
        p = poses[idx]
        oid = int(p["obj_id"])
        col = tuple(int(c) for c in obj_color(oid))
        m_vis = label == idx
        if m_vis.any():
            ys, xs = np.nonzero(m_vis)
            cx = int(np.mean(xs))
            ty = int(ys.min()) - 6
        else:
            proj = K @ np.asarray(p["t"], dtype=np.float64)
            if proj[2] <= 10.0:
                continue
            cx = int(round(proj[0] / proj[2]))
            ty = int(round(proj[1] / proj[2])) - 18
        tag = f"#{oid:02d}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        bw, bh = tw + 8, th + 6
        bx = max(4, min(W - bw - 4, cx - bw // 2))
        by = max(4, min(H - bh - 4, ty - bh))
        cv2.rectangle(out_u8, (bx, by), (bx + bw, by + bh), (18, 22, 30), -1)
        cv2.rectangle(out_u8, (bx, by), (bx + bw, by + bh), col, 1)
        cv2.putText(out_u8, tag, (bx + 4, by + bh - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 245, 255), 1, cv2.LINE_AA)

    return out_u8, rendered_depths


def _draw_pill(
    img: np.ndarray,
    x: int,
    y: int,
    text: str,
    bg_rgb: Tuple[int, int, int],
    fg_rgb: Tuple[int, int, int] = (15, 18, 24),
    font_scale: float = 0.50,
    thickness: int = 2,
    pad_x: int = 8,
    pad_y: int = 5,
) -> int:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    bw, bh = tw + 2 * pad_x, th + 2 * pad_y
    cv2.rectangle(img, (x, y), (x + bw, y + bh), bg_rgb, -1)
    cv2.putText(
        img,
        text,
        (x + pad_x, y + bh - pad_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        fg_rgb,
        thickness,
        cv2.LINE_AA,
    )
    return x + bw


def _draw_sparkline(
    footer: np.ndarray,
    x0: int,
    y0: int,
    w: int,
    h: int,
    base_dt_hist: Sequence[Optional[float]],
    stream_dt_hist: Sequence[Optional[float]],
    base_active: int,
    stream_active: int,
) -> None:
    cv2.rectangle(footer, (x0, y0), (x0 + w, y0 + h), (22, 27, 36), -1)
    cv2.rectangle(footer, (x0, y0), (x0 + w, y0 + h), (52, 60, 74), 1)
    cv2.putText(
        footer,
        f"60f Jitter dt (mm/f) | Active: {base_active} vs {stream_active}",
        (x0 + 8, y0 + 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (195, 205, 220),
        1,
        cv2.LINE_AA,
    )
    px0, py0 = x0 + 8, y0 + 20
    pw, ph = w - 16, h - 26
    vals = [v for v in list(base_dt_hist) + list(stream_dt_hist) if v is not None]
    ymax = max(10.0, float(np.percentile(vals, 95)) * 1.15) if vals else 20.0
    ymax = min(ymax, 80.0)

    # Subtle horizontal midpoint guide
    ymid = py0 + ph // 2
    cv2.line(footer, (px0, ymid), (px0 + pw, ymid), (38, 45, 58), 1)

    def _plot_series(hist: Sequence[Optional[float]], col: Tuple[int, int, int]) -> None:
        n = len(hist)
        if n < 2:
            return
        pts = []
        for idx, v in enumerate(hist):
            if v is None:
                if len(pts) >= 2:
                    cv2.polylines(footer, [np.array(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)
                pts = []
                continue
            vx = px0 + int(round((idx / max(n - 1, 1)) * (pw - 1)))
            frac = float(np.clip(v / ymax, 0.0, 1.0))
            vy = py0 + ph - 1 - int(round(frac * (ph - 1)))
            pts.append([vx, vy])
        if len(pts) >= 2:
            cv2.polylines(footer, [np.array(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)

    _plot_series(base_dt_hist, (240, 85, 75))
    _plot_series(stream_dt_hist, (55, 230, 115))


def compose_demo_frame(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    scene_id: int,
    clip_frame_idx: int,
    clip_total_frames: int,
    im_id: int,
    track_mode: str,
    base_stats: Dict,
    stream_stats: Dict,
    base_dt_hist: Deque[Optional[float]],
    stream_dt_hist: Deque[Optional[float]],
) -> np.ndarray:
    """Compose the unobstructed 1280x616 comparison frame (52 px header + 480 px canvas + 84 px footer)."""
    canvas = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)

    # 1. Top Header Bar (1280 x 52)
    header = np.full((HEADER_H, FRAME_W, 3), (18, 22, 30), dtype=np.uint8)
    cv2.line(header, (0, HEADER_H - 1), (FRAME_W - 1, HEADER_H - 1), (45, 54, 68), 1)

    cv2.circle(header, (14, 26), 5, (240, 80, 70), -1, cv2.LINE_AA)
    b_title = "Original Free6D (Offline Unbatched)"
    (btw_l, _), _ = cv2.getTextSize(b_title, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    cv2.putText(
        header,
        b_title,
        (25, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (238, 242, 250),
        1,
        cv2.LINE_AA,
    )
    b_hz = 1000.0 / max(float(base_stats["tot_ms"]), 1e-3)
    _draw_pill(header, 25 + btw_l + 8, 14, f"{b_hz:.2f} Hz", (240, 80, 70), (15, 18, 22), font_scale=0.45)

    center_txt = f"YCB-V test_all | Sc {scene_id:06d} | {clip_frame_idx+1:03d}/{clip_total_frames:03d} (#{im_id:06d})"
    (cw, _), _ = cv2.getTextSize(center_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
    cx = (FRAME_W - cw) // 2
    cv2.rectangle(header, (cx - 10, 12), (cx + cw + 10, 40), (30, 36, 48), -1)
    cv2.rectangle(header, (cx - 10, 12), (cx + cw + 10, 40), (62, 72, 90), 1)
    cv2.putText(header, center_txt, (cx, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (225, 232, 244), 1, cv2.LINE_AA)

    track_label = "RGB-D" if track_mode == "rgbd" else "Pure-RGB"
    s_hz = 1000.0 / max(float(stream_stats["tot_ms"]), 1e-3)
    speedup = float(base_stats["tot_ms"]) / max(float(stream_stats["tot_ms"]), 1e-3)
    badge_s = f"{s_hz:.1f} Hz ({speedup:.1f}x)"
    (btw, _), _ = cv2.getTextSize(badge_s, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 2)
    pill_w = btw + 16
    pill_x = FRAME_W - pill_w - 10
    _draw_pill(header, pill_x, 14, badge_s, (55, 225, 115), (15, 18, 22), font_scale=0.45)
    s_title = f"StreamSym-6D (Dir A+B+C {track_label})"
    (stw, _), _ = cv2.getTextSize(s_title, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    tx = pill_x - stw - 10
    cv2.circle(header, (tx - 10, 26), 5, (55, 225, 115), -1, cv2.LINE_AA)
    cv2.putText(header, s_title, (tx, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (238, 242, 250), 1, cv2.LINE_AA)
    canvas[:HEADER_H] = header

    # 2. Middle Unobstructed Canvas (1280 x 480) + 2 px center divider
    mid = canvas[HEADER_H : HEADER_H + CANVAS_H]
    mid[:, :PANEL_W] = left_rgb[:CANVAS_H, :PANEL_W]
    mid[:, PANEL_W:] = right_rgb[:CANVAS_H, :PANEL_W]
    mid[:, PANEL_W - 1 : PANEL_W + 1] = (45, 54, 68)

    # 3. Bottom Telemetry Bar (1280 x 84)
    footer = np.full((FOOTER_H, FRAME_W, 3), (18, 22, 30), dtype=np.uint8)
    cv2.line(footer, (0, 0), (FRAME_W - 1, 0), (45, 54, 68), 1)

    def _fmt_opt(val: Optional[float], fmt: str, unit: str = "") -> str:
        return "n/a" if val is None else f"{val:{fmt}}{unit}"

    b_lines = [
        f"Seg: {base_stats['seg_ms']:6.1f} ms | Pose: {base_stats['pose_ms']:6.1f} ms | Tot: {base_stats['tot_ms']:6.1f} ms",
        f"Objs: {base_stats['n_objs']} | Sil-IoU: {_fmt_opt(base_stats['sil_iou'], '.2f')} | Depth Res: {_fmt_opt(base_stats['depth_res_mm'], '.1f', ' mm')}",
        f"Jitter dt: {_fmt_opt(base_stats['dt_mm'], '.1f', ' mm/f')} | dR: {_fmt_opt(base_stats['dr_deg'], '.1f', ' deg/f')}",
    ]
    for i, line in enumerate(b_lines):
        cv2.putText(footer, line, (14, 24 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 228, 240), 1, cv2.LINE_AA)

    _draw_sparkline(
        footer,
        444,
        8,
        392,
        68,
        base_dt_hist,
        stream_dt_hist,
        int(base_stats["n_objs"]),
        int(stream_stats["n_objs"]),
    )

    s_lines = [
        f"Track: {stream_stats['seg_ms']:5.1f} ms | Pose: {stream_stats['pose_ms']:5.1f} ms | Tot: {stream_stats['tot_ms']:5.1f} ms",
        f"Objs: {stream_stats['n_objs']} | Sil-IoU: {_fmt_opt(stream_stats['sil_iou'], '.2f')} | Depth Res: {_fmt_opt(stream_stats['depth_res_mm'], '.1f', ' mm')}",
        f"Jitter dt: {_fmt_opt(stream_stats['dt_mm'], '.1f', ' mm/f')} | dR: {_fmt_opt(stream_stats['dr_deg'], '.1f', ' deg/f')}",
    ]
    for i, line in enumerate(s_lines):
        cv2.putText(footer, line, (852, 24 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 228, 240), 1, cv2.LINE_AA)

    canvas[HEADER_H + CANVAS_H :] = footer
    return canvas


def build_transition_card(
    scene_id: int,
    start_frame: int,
    end_frame: int,
    num_frames: int,
    fps: float,
    progress_frac: float,
) -> np.ndarray:
    """Render a crisp transition card frame between continuous `test_all` clips."""
    card = np.full((FRAME_H, FRAME_W, 3), (16, 20, 28), dtype=np.uint8)
    title = f"YCB-V test_all  |  Scene {scene_id:06d}"
    sub = f"Frames {start_frame:06d} - {end_frame:06d} ({num_frames} contiguous frames @ {fps:.0f} fps)"
    note = "Live Stage-1 Discovery (Keyframes) + Real-Time Streaming 6D Pose & Symmetry/RGB-D Lock"

    for txt, y, scale, col, thick in (
        (title, 260, 1.05, (240, 245, 255), 2),
        (sub, 310, 0.62, (110, 225, 165), 1),
        (note, 348, 0.50, (185, 196, 214), 1),
    ):
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(card, txt, ((FRAME_W - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)

    bx0, by0, bw, bh = 440, 386, 400, 8
    cv2.rectangle(card, (bx0, by0), (bx0 + bw, by0 + bh), (42, 48, 60), -1)
    fill_w = max(4, int(round(bw * float(np.clip(progress_frac, 0.0, 1.0)))))
    cv2.rectangle(card, (bx0, by0), (bx0 + fill_w, by0 + bh), (60, 230, 115), -1)
    return card


class FFmpegStreamWriter:
    """Streams `1280x616` RGB24 frames directly to `ffmpeg` H.264 `yuv420p` pipe."""

    def __init__(self, out_mp4: str, width: int, height: int, fps: float, crf: int):
        os.makedirs(osp.dirname(osp.abspath(out_mp4)), exist_ok=True)
        self.width = width - (width % 2)
        self.height = height - (height % 2)
        cmd = [
            "ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{self.width}x{self.height}",
            "-r", f"{fps:.2f}",
            "-i", "-",
            "-an",
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", str(int(crf)),
            "-preset", "medium",
            "-movflags", "+faststart",
            out_mp4,
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame_rgb: np.ndarray) -> None:
        arr = np.ascontiguousarray(frame_rgb[: self.height, : self.width, :3], dtype=np.uint8)
        self.proc.stdin.write(arr.tobytes())

    def close(self) -> None:
        if self.proc.stdin is not None and not self.proc.stdin.closed:
            self.proc.stdin.close()
        err = self.proc.stderr.read() if self.proc.stderr is not None else b""
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}): {err.decode('utf-8', errors='replace')}")


def _load_scene_camera(test_all_dir: str, scene_id: int) -> Dict[str, Dict]:
    cam_path = osp.join(test_all_dir, f"{scene_id:06d}", "scene_camera.json")
    if not osp.isfile(cam_path):
        raise FileNotFoundError(f"Missing scene_camera.json: {cam_path}")
    with open(cam_path) as f:
        return json.load(f)


def _load_depth_mm(test_all_dir: str, scene_id: int, im_id: int, cam_entry: Dict) -> Optional[np.ndarray]:
    d_path = osp.join(test_all_dir, f"{scene_id:06d}", "depth", f"{im_id:06d}.png")
    if not osp.isfile(d_path):
        return None
    raw = cv2.imread(d_path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    dscale = float(cam_entry.get("depth_scale", 1.0))
    depth_mm = raw.astype(np.float32) * dscale
    depth_mm[~np.isfinite(depth_mm)] = 0.0
    return depth_mm


def _run_baseline_stage1(
    rgb: np.ndarray,
    base_amg: CustomSam2AutomaticMaskGenerator,
    base_cls: CustomDINOv3,
    ref_cls: torch.Tensor,
    all_obj_ids: List[int],
    max_objs: int,
    min_score: float = 0.50,
) -> List[Dict]:
    proposals = base_amg.generate_masks(rgb)
    dets = Detections(proposals)
    dets.remove_very_small_detections(SimpleNamespace(min_box_size=0.05, min_mask_size=3e-4))
    if len(dets) == 0:
        return []
    with torch.amp.autocast(device_type="cuda", enabled=False):
        q_descs = base_cls(rgb, dets).float()
    sim = PairwiseSimilarity("cosine")(q_descs, ref_cls)  # (Q, O, T)
    k_agg = min(5, sim.shape[-1])
    obj_scores = torch.topk(sim, k=k_agg, dim=-1)[0].mean(dim=-1)
    best_scores, best_oidx = obj_scores.max(dim=-1)
    keep = torch.arange(len(best_scores), device=best_scores.device)[best_scores > float(min_score)]
    if len(keep) == 0:
        return []
    dets.filter(keep)
    dets.add_attribute("scores", best_scores[keep].float())
    dets.add_attribute("score_distribution", obj_scores[keep].float())
    dets.add_attribute("object_ids", best_oidx[keep])
    dets.apply_nms_per_object_id(nms_thresh=0.25)
    if len(dets) > 100:
        _, top_idx = torch.topk(dets.scores, k=100)
        dets.filter(top_idx)

    masks_np = dets.masks.detach().cpu().numpy().astype(bool)
    scores_list = dets.scores.detach().cpu().tolist()
    oids_list = dets.object_ids.detach().cpu().tolist()
    raw_dets = [
        {"obj_id": all_obj_ids[int(oi)], "mask": m, "score": float(sc)}
        for m, sc, oi in zip(masks_np, scores_list, oids_list)
        if m.any()
    ]
    return select_top1_per_object(raw_dets, max_objs=max_objs)


def _run_stream_stage1_keyframe(
    rgb: np.ndarray,
    fast_amg: FastGPUAMG,
    enc_cls: SharedDINOv3Encoder,
    ref_cls: torch.Tensor,
    all_obj_ids: List[int],
    max_objs: int,
    min_score: float = 0.50,
) -> List[Dict]:
    H, W = rgb.shape[:2]
    img_area = float(max(H * W, 1))
    use_tone = should_apply_stage1_tone_remap(rgb, mode="auto")
    sam_inp = suppress_specular_for_sam2(rgb, clahe_clip=2.2, glare_knee=225.0) if use_tone else rgb
    props = fast_amg.generate_masks(sam_inp)
    masks_t, boxes_t = props["masks"], props["boxes"]
    if len(masks_t) == 0:
        return []

    b_f = boxes_t.float()
    box_areas = ((b_f[:, 2] - b_f[:, 0]).clamp(min=0) * (b_f[:, 3] - b_f[:, 1]).clamp(min=0)) / img_area
    mask_areas = masks_t.flatten(1).sum(dim=1).float() / img_area
    keep_sz = (box_areas > (0.05**2)) & (mask_areas > 3e-4) & (mask_areas <= 0.65)
    masks_t, boxes_t = masks_t[keep_sz], boxes_t[keep_sz]
    if len(masks_t) == 0:
        return []

    descs = enc_cls.extract_proposals_cls(rgb, masks_t, boxes_t)
    sim = torch.einsum("qd,otd->qot", descs.float(), ref_cls).clamp(0.0, 1.0)
    k_agg = min(5, sim.shape[-1])
    obj_scores = torch.topk(sim, k=k_agg, dim=-1)[0].mean(dim=-1)
    best_scores, best_oidx = obj_scores.max(dim=-1)
    keep_sc = best_scores > float(min_score)
    if not bool(keep_sc.any()):
        return []

    dets = Detections({"masks": masks_t[keep_sc], "boxes": boxes_t[keep_sc]})
    dets.add_attribute("scores", best_scores[keep_sc].float())
    dets.add_attribute("object_ids", best_oidx[keep_sc])
    dets.apply_nms_per_object_id(nms_thresh=0.25)

    masks_np = dets.masks.detach().cpu().numpy().astype(bool)
    scores_list = dets.scores.detach().cpu().tolist()
    oids_list = dets.object_ids.detach().cpu().tolist()
    candidates = [
        {"obj_id": all_obj_ids[int(oi)], "mask": m, "score": float(sc)}
        for m, sc, oi in zip(masks_np, scores_list, oids_list)
        if m.any()
    ]
    candidates = filter_stage1_detections(
        candidates, (H, W), min_score=float(min_score), max_area_frac=0.65, min_area_px=120, min_compactness=0.03
    )
    selected = select_top1_per_object(candidates, max_objs=max_objs)
    for tid, d in enumerate(selected):
        d["track_id"] = tid
    return selected


def run_demo(args: argparse.Namespace) -> None:
    clips = parse_clips_spec(args.clips)
    ds = "ycbv"
    ds_dir = osp.join(args.bop_root, "datasets", ds)
    tpl_dir = osp.join(args.bop_root, "datasets", "templates_pyrender", ds)
    cad = cad_dir(ds_dir, ds)
    models_info = load_models_info(ds_dir, ds)
    all_obj_ids = sorted(models_info.keys())
    device = args.device

    # Exactly ONE ObjectRenderer in the entire process, closed only in finally:.
    renderer = ObjectRenderer(cad, ds)
    stream_est = None
    writer = None
    try:
        mesh_extents: Dict[int, np.ndarray] = {}
        mesh_centroids: Dict[int, np.ndarray] = {}
        for oid in all_obj_ids:
            info = renderer.mesh_info(oid)
            mesh_extents[oid] = info["extents"]
            mesh_centroids[oid] = info["centroid"]

        ref_cls_path = osp.join(tpl_dir, "descriptors_dinov3_vitl16_pyrender_level0.pth")
        ref_cls = torch.load(ref_cls_path, map_location=device, weights_only=True).float()
        ref_cls = F.normalize(ref_cls, dim=-1)

        # ---- Baseline Stack (Original Free6D) ----
        sam_l = load_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2_repo/checkpoints/sam2.1_hiera_large.pt", device)
        base_amg = CustomSam2AutomaticMaskGenerator(
            sam_l,
            points_per_side=32,
            points_per_batch=64,
            pred_iou_thresh=0.8,
            stability_score_thresh=0.85,
            box_nms_thresh=0.7,
            min_mask_region_area=0,
            output_mode="binary_mask",
            segmentor_width_size=640,
        )
        base_hub = (
            torch.hub.load(
                "./dinov3_repo",
                "dinov3_vitl16",
                source="local",
                weights="./dinov3_repo/weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
            )
            .eval()
            .to(device)
            .requires_grad_(False)
        )
        base_cls = CustomDINOv3("dinov3_vitl16", base_hub, "x_norm_clstoken", 224, 16)
        base_dense = DenseDINOv3(layers=(19,), device=device, amp=True)
        base_cache_dir = osp.join(
            tpl_dir,
            "pose_bank",
            "dinov3_vitl16_L19_dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd_auto42_S448_pad1.1_v5",
        )
        base_bank = TemplateBank(
            ds, cad, tpl_dir, models_info, "auto42", base_dense, renderer,
            crop_size=448, cache_dir=base_cache_dir, device=device,
        )
        for oid in all_obj_ids:
            base_bank.get(oid)
        base_est = PoseEstimator(base_dense, base_bank, renderer, PoseConfig(n_hyp=3, refine_iters=2), device=device)

        # ---- StreamSym-6D Stack (Dir A+B+C) ----
        fast_amg = FastGPUAMG(
            sam_l,
            points_per_side=32,
            points_per_batch=256,
            pred_iou_thresh=0.8,
            stability_score_thresh=0.85,
            box_nms_thresh=0.7,
            segmentor_width_size=640,
            amp=True,
        )
        enc_cls = SharedDINOv3Encoder(existing_model=base_hub, device=device, amp=True)
        sam_t = load_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2_repo/checkpoints/sam2.1_hiera_tiny.pt", device)
        tracker = SAM2StreamingTracker(sam_t, amp=True, max_non_cond_mem=3, min_obj_logit=-1.0, min_area_ratio=0.15)
        enc_s = SharedDINOv3Encoder(
            model_name="dinov3_vitb16",
            weights="./dinov3_repo/weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
            layers=(9,),
            device=device,
            amp=True,
        )
        stream_bank = TemplateBank(ds, cad, tpl_dir, models_info, "auto42", enc_s, renderer, crop_size=336, device=device)
        for oid in all_obj_ids:
            e = stream_bank.get(oid)
            renderer.render(oid, e["poses"][0].cpu().numpy(), e["K"][0].cpu().numpy(), (336, 336))

        object_profiles = {oid: classify_object_material_from_templates(tpl_dir, oid) for oid in all_obj_ids}
        cand_oids = [oid for oid in all_obj_ids if object_profiles[oid]["is_specular_candidate"]]
        specular_bank = None
        if cand_oids:
            spec_renderer = SpecularTemplateRenderer(cad, metallic_factor=0.78, roughness_factor=0.28, preserve_textures=True)
            spec_overrides = {
                oid: build_lighting_invariant_bank_entry(
                    obj_id=oid,
                    diameter_mm=float(models_info[oid]["diameter"]),
                    extractor=enc_s,
                    spec_renderer=spec_renderer,
                    views="level0",
                    rig_indices=(0, 1, 2),
                    crop_size=336,
                    device=device,
                )
                for oid in cand_oids
            }
            spec_renderer.close()
            specular_bank = _SpecularHybridBank(stream_bank, spec_overrides)

        sym_mgr = SymmetryGroupManager(models_info=models_info)
        use_rgbd = args.track == "rgbd"
        dec_refiner = DepthSilhouetteDecoupledRefiner(
            DecoupledRefineConfig(
                sil_weight=0.30,
                edge_weight=0.15,
                depth_weight=0.30,
                rgb_sil_weight=0.0,
                rgb_edge_weight=0.0,
                use_rgbd=use_rgbd,
                enable_rgb_z_lock=False,
            )
        )
        spec_matcher = SpecularRobustMatcher(specular_downweight=0.65, edge_boost=0.35)
        stream_cfg = BatchedPoseConfig(
            crop_size=336,
            n_hyp=3,
            refine_iters=2,
            batch_refine=True,
            pnp_workers=6,
            stream_refine_iters=1,
            stream_min_fm=0.26,
            stream_min_inliers=6,
            use_symmetry_diversity=use_rgbd,
            use_decoupled_refine=True,
            decoupled_use_rgbd=use_rgbd,
            use_specular_weights=True,
            adaptive_thin_cover=True,
        )
        stream_est = BatchedPoseEstimator(
            enc_s,
            stream_bank,
            renderer,
            stream_cfg,
            device=device,
            symmetry_manager=sym_mgr,
            decoupled_refiner=dec_refiner,
            specular_matcher=spec_matcher,
            specular_bank=specular_bank,
            object_profiles=object_profiles,
        )

        # Warm up both pipelines on the first frame before timing loop
        sc0, st0, _ = clips[0]
        cams0 = _load_scene_camera(args.test_all_dir, sc0)
        rgb_w = load_rgb_uint8(osp.join(args.test_all_dir, f"{sc0:06d}", "rgb", f"{st0:06d}.png"))
        K_w = np.asarray(cams0[str(st0)]["cam_K"], dtype=np.float64).reshape(3, 3)
        d_w = _load_depth_mm(args.test_all_dir, sc0, st0, cams0[str(st0)]) if use_rgbd else None
        w_dets = _run_stream_stage1_keyframe(
            rgb_w, fast_amg, enc_cls, ref_cls, all_obj_ids, args.max_objs, args.stage1_min_score
        )
        if w_dets:
            _ = base_est.estimate_image(rgb_w, K_w, w_dets[:2])
            _ = tracker.init_tracks(
                rgb_w,
                torch.stack([torch.from_numpy(d["mask"]) for d in w_dets], dim=0).to(device),
                [{"track_id": d["track_id"], "obj_id": d["obj_id"], "score": d["score"]} for d in w_dets],
            )
            _ = tracker.track_frame(rgb_w)
            _ = stream_est.estimate_image(rgb_w, K_w, w_dets, depth_mm=d_w)
        tracker.reset()
        torch.cuda.synchronize()

        writer = FFmpegStreamWriter(args.out_mp4, FRAME_W, FRAME_H, args.fps, args.crf)
        base_dt_hist: Deque[Optional[float]] = collections.deque(maxlen=60)
        stream_dt_hist: Deque[Optional[float]] = collections.deque(maxlen=60)

        n_transition = max(0, int(round(args.transition_sec * args.fps)))
        for clip_idx, (sc, start_frame, num_frames) in enumerate(clips):
            if clip_idx > 0 and n_transition > 0:
                end_frame = start_frame + (num_frames - 1) * args.stride
                for ti in range(n_transition):
                    card = build_transition_card(sc, start_frame, end_frame, num_frames, args.fps, (ti + 1) / n_transition)
                    writer.write(card)

            cams = _load_scene_camera(args.test_all_dir, sc)
            im_ids = [start_frame + i * args.stride for i in range(num_frames)]
            for im_id in im_ids:
                if str(im_id) not in cams:
                    raise KeyError(f"Frame {im_id} missing in {sc:06d}/scene_camera.json")

            prev_base_poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            prev_stream_poses_by_tid: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            prev_stream_poses_by_oid: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            bad_streak = 0
            tracker.reset()

            print(f"[Clip {clip_idx+1}/{len(clips)}] Scene {sc:06d}: frames {im_ids[0]}..{im_ids[-1]} ({len(im_ids)} frames)")
            for fidx, im_id in enumerate(im_ids):
                rgb = load_rgb_uint8(osp.join(args.test_all_dir, f"{sc:06d}", "rgb", f"{im_id:06d}.png"))
                cam_entry = cams[str(im_id)]
                K = np.asarray(cam_entry["cam_K"], dtype=np.float64).reshape(3, 3)
                depth_mm = _load_depth_mm(args.test_all_dir, sc, im_id, cam_entry)

                # ---- 1. Baseline (Left Panel, live every frame) ----
                torch.cuda.synchronize()
                tb0 = time.perf_counter()
                b_dets = _run_baseline_stage1(
                    rgb, base_amg, base_cls, ref_cls, all_obj_ids, args.max_objs, args.stage1_min_score
                )
                torch.cuda.synchronize()
                tb1 = time.perf_counter()
                b_poses = base_est.estimate_image(rgb, K, b_dets) if b_dets else []
                torch.cuda.synchronize()
                tb2 = time.perf_counter()
                b_seg_ms = (tb1 - tb0) * 1000.0
                b_pose_ms = (tb2 - tb1) * 1000.0
                b_tot_ms = b_seg_ms + b_pose_ms

                # ---- 2. StreamSym-6D (Right Panel) ----
                s_depth_in = depth_mm if use_rgbd else None
                torch.cuda.synchronize()
                ts0 = time.perf_counter()
                need_keyframe = fidx == 0 or not tracker.is_initialized
                if not need_keyframe:
                    tr = tracker.track_frame(rgb)
                    s_dets = []
                    for idx_m, meta in enumerate(tracker.track_meta):
                        m_np = tr["masks"][idx_m].detach().cpu().numpy().astype(bool)
                        if int(m_np.sum()) >= 50:
                            s_dets.append({
                                "track_id": meta["track_id"],
                                "obj_id": meta["obj_id"],
                                "mask": m_np,
                                "score": meta["score"],
                            })
                    bad_streak = (bad_streak + 1) if tr["needs_reinit"] else 0
                    if len(s_dets) == 0 or bad_streak >= args.reinit_patience:
                        need_keyframe = True
                    else:
                        torch.cuda.synchronize()
                        ts1 = time.perf_counter()
                        s_poses = stream_est.estimate_streaming_frame(
                            rgb, K, s_dets, prev_stream_poses_by_tid, depth_mm=s_depth_in
                        )
                        torch.cuda.synchronize()
                        ts2 = time.perf_counter()
                        s_seg_ms = (ts1 - ts0) * 1000.0
                        s_pose_ms = (ts2 - ts1) * 1000.0

                if need_keyframe:
                    s_dets = _run_stream_stage1_keyframe(
                        rgb, fast_amg, enc_cls, ref_cls, all_obj_ids, args.max_objs, args.stage1_min_score
                    )
                    if s_dets:
                        tracker.init_tracks(
                            rgb,
                            torch.stack([torch.from_numpy(d["mask"]) for d in s_dets], dim=0).to(device),
                            [{"track_id": d["track_id"], "obj_id": d["obj_id"], "score": d["score"]} for d in s_dets],
                        )
                    else:
                        tracker.reset()
                    torch.cuda.synchronize()
                    ts1 = time.perf_counter()
                    s_poses = stream_est.estimate_image(rgb, K, s_dets, depth_mm=s_depth_in) if s_dets else []
                    torch.cuda.synchronize()
                    ts2 = time.perf_counter()
                    s_seg_ms = (ts1 - ts0) * 1000.0
                    s_pose_ms = (ts2 - ts1) * 1000.0
                    prev_stream_poses_by_tid = {}
                    bad_streak = 0

                for d, p in zip(s_dets, s_poses):
                    if p is not None:
                        prev_stream_poses_by_tid[d["track_id"]] = (p["R"], p["t"])
                s_tot_ms = s_seg_ms + s_pose_ms

                # ---- 3. Render Overlays & Label-Free Telemetry (after CUDA sync timing!) ----
                left_rgb, b_rdepths = render_pose_overlay(
                    rgb, K, b_dets, b_poses, renderer, mesh_extents, mesh_centroids
                )
                right_rgb, s_rdepths = render_pose_overlay(
                    rgb, K, s_dets, s_poses, renderer, mesh_extents, mesh_centroids
                )

                b_lf = compute_label_free_metrics(b_dets, b_poses, b_rdepths, depth_mm)
                s_lf = compute_label_free_metrics(s_dets, s_poses, s_rdepths, depth_mm)
                b_dt, b_dr, prev_base_poses = compute_pose_jitter(prev_base_poses, b_poses)
                s_dt, s_dr, prev_stream_poses_by_oid = compute_pose_jitter(prev_stream_poses_by_oid, s_poses)
                base_dt_hist.append(b_dt)
                stream_dt_hist.append(s_dt)

                b_n_valid = sum(1 for p in b_poses if p is not None)
                s_n_valid = sum(1 for p in s_poses if p is not None)
                frame_out = compose_demo_frame(
                    left_rgb=left_rgb,
                    right_rgb=right_rgb,
                    scene_id=sc,
                    clip_frame_idx=fidx,
                    clip_total_frames=len(im_ids),
                    im_id=im_id,
                    track_mode=args.track,
                    base_stats={
                        "seg_ms": b_seg_ms,
                        "pose_ms": b_pose_ms,
                        "tot_ms": b_tot_ms,
                        "n_objs": b_n_valid,
                        "sil_iou": b_lf["sil_iou"],
                        "depth_res_mm": b_lf["depth_res_mm"],
                        "dt_mm": b_dt,
                        "dr_deg": b_dr,
                    },
                    stream_stats={
                        "seg_ms": s_seg_ms,
                        "pose_ms": s_pose_ms,
                        "tot_ms": s_tot_ms,
                        "n_objs": s_n_valid,
                        "sil_iou": s_lf["sil_iou"],
                        "depth_res_mm": s_lf["depth_res_mm"],
                        "dt_mm": s_dt,
                        "dr_deg": s_dr,
                    },
                    base_dt_hist=base_dt_hist,
                    stream_dt_hist=stream_dt_hist,
                )
                writer.write(frame_out)

                if (fidx + 1) % 25 == 0 or fidx == 0 or (fidx + 1) == len(im_ids):
                    print(
                        f"  Frame {fidx+1:03d}/{len(im_ids):03d} (#{im_id:06d}) | "
                        f"Base: {b_tot_ms:6.1f} ms ({b_n_valid} objs) | "
                        f"StreamSym: {s_tot_ms:5.1f} ms ({s_n_valid} objs, kf={int(need_keyframe)})",
                        flush=True,
                    )
    finally:
        if writer is not None:
            writer.close()
        if stream_est is not None:
            stream_est.close()
        renderer.close()
        reset_shared_offscreen_renderer(delete=True)
    print(f"Done: wrote {args.out_mp4}")


def main() -> None:
    args = build_arg_parser().parse_args()
    run_demo(args)


if __name__ == "__main__":
    main()
