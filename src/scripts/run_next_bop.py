"""
Independent BOP'23 Dual-Track Runner for StreamSym-6D (`src/next/`).

Preserves all original Free6D files (`run_inference.py`, `run_pose.py`, `configs/`,
`src/model/`, `src/pose/`) untouched while providing a BOP-compliant CLI for:
- Pure-RGB track (`--track rgb`, fair comparison with Free6D)
- RGB-D track (`--track rgbd`, depth-silhouette decoupled upper bound)
- Ablation modes (`dirabatched`, `dirabrgb`, `dirabcrgb`, `dirabcrgbd`, `dirdmv`)
- Full export of Stage-1 COCO JSON, Stage-2 BOP'19 CSV, `*_stats.json`, and
  HB/ITODD `mask_visib` diagnostic JSON (`*_diag.json`).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import os.path as osp
import re
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms

from src.dataloader.bop import load_rgb_uint8
from src.model.sam2 import load_sam2
from src.model.utils import force_binary_mask, mask_to_rle
from src.next.batched_refiner import BatchedPoseConfig, BatchedPoseEstimator
from src.next.decoupled_refine import (
    DecoupledRefineConfig,
    DepthSilhouetteDecoupledRefiner,
    filter_stage1_detections,
)
from src.next.fast_sam2 import FastGPUAMG
from src.next.gl_context import reset_shared_offscreen_renderer
from src.next.multiview_fusion import (
    MultiViewPoseGraphFuser,
    ViewObservation,
    invert_se3,
    relative_camera_transform,
)
from src.next.shared_features import SharedDINOv3Encoder
from src.next.specular_matching import SpecularRobustMatcher
from src.next.specular_render import (
    SpecularTemplateRenderer,
    build_lighting_invariant_bank_entry,
    classify_object_material_from_templates,
    detect_specular_highlights,
    should_apply_stage1_tone_remap,
    suppress_specular_for_sam2,
)
from src.next.symmetry import SymmetryGroupManager
from src.next.uncertainty import TrainingFreePoseUncertainty
from src.pose.bop_io import (
    QuickEval,
    SceneReader,
    det_mask,
    load_detections,
    load_models_info,
    load_targets,
    save_bop_csv,
)
from src.pose.estimator import _np64, _pose_matrix
from src.pose.geometry import (
    backproject_to_model,
    box_to_square_crop,
    crop_intrinsics,
    crop_resize,
    mask_to_box,
    normalize_rgb,
    patch_centers,
    patch_pool_mask,
    patch_pool_xyz,
)
from src.pose.matching import mutual_nn
from src.pose.render import ObjectRenderer
from src.pose.templates import TemplateBank
from src.poses.utils import load_index_level_in_level2
from src.robot.transforms import make_se3
from src.utils.bbox_utils import xyxy_to_xywh
from src.utils.bop_meta import BOP23_DATASETS, cad_dir, split_dashed, split_name

VALID_MODES = ("dirabatched", "dirabrgb", "dirabcrgb", "dirabcrgbd", "dirdmv")
DEFAULT_RGB_Z_LOCK = False  # Tuned in M1.2 via bench_direction_ab.py


class _SpecularHybridBank:
    """Routes gated metallic/specular objects to 3-rig PBR consensus entries."""

    def __init__(self, base_bank: TemplateBank, overrides: Dict[int, Dict]):
        self.base_bank = base_bank
        self.overrides = overrides

    def get(self, obj_id: int) -> Dict:
        oid = int(obj_id)
        if oid in self.overrides:
            return self.overrides[oid]
        return self.base_bank.get(oid)


def init_quick_eval(ds_dir: str, ds: str, no_quick_eval: bool = False) -> Optional[QuickEval]:
    """Instantiate QuickEval only when enabled and `models_eval/models_info.json` exists."""
    if no_quick_eval:
        return None
    if not osp.isfile(osp.join(ds_dir, "models_eval", "models_info.json")):
        return None
    return QuickEval(ds_dir, ds)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="StreamSym-6D BOP'23 Dual-Track Runner")
    p.add_argument("--dataset", required=True, choices=list(BOP23_DATASETS))
    p.add_argument("--track", choices=["rgb", "rgbd"], default="rgb")
    p.add_argument("--mode", choices=list(VALID_MODES), default=None)
    p.add_argument("--method", default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--root", default="./datasets/bop23_challenge")
    p.add_argument("--out_diag_dir", default="./outputs/next_bop23")
    p.add_argument("--detections", default=None)
    p.add_argument("--points_per_side", type=int, default=32)
    p.add_argument("--stage1_tone_remap", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--stage1_bg_max_area", type=float, default=0.65)
    p.add_argument("--stage1_min_score", type=float, default=0.15)
    p.add_argument("--n_hyp", type=int, default=3)
    p.add_argument("--refine_iters", type=int, default=2)
    p.add_argument("--pose_set", default="auto42")
    p.add_argument("--cache", action="store_true")
    p.add_argument("--image_stride", type=int, default=1)
    p.add_argument("--max_images", type=int, default=0)
    p.add_argument("--mv_views", type=int, default=3)
    p.add_argument("--mv_uncert_thresh", type=float, default=0.42)
    p.add_argument("--rgb_z_lock", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no_quick_eval", action="store_true")
    return p


def resolve_and_validate_args(args: argparse.Namespace) -> Tuple[str, str, str]:
    """Validate CLI compatibility and BOP naming rules; return `(mode, method, full_method)`."""
    track = str(args.track)
    mode = args.mode
    if mode is None:
        mode = "dirabcrgb" if track == "rgb" else "dirabcrgbd"

    if mode in ("dirabatched", "dirabrgb", "dirabcrgb") and track != "rgb":
        raise ValueError(f"--mode {mode} requires --track rgb (got --track {track})")
    if mode == "dirabcrgbd" and track != "rgbd":
        raise ValueError(f"--mode {mode} requires --track rgbd (got --track {track})")

    method = args.method
    if method is None:
        auto_methods = {
            "dirabcrgb": "streamsymrgb",
            "dirabcrgbd": "streamsymrgbd",
            "dirabatched": "dirabatched",
            "dirabrgb": "dirabrgb",
            "dirdmv": "dirdmvrgb" if track == "rgb" else "dirdmvrgbd",
        }
        method = auto_methods[mode]

    if not re.fullmatch(r"[A-Za-z0-9]+", str(method)):
        raise ValueError(f"--method must match [A-Za-z0-9]+ (no '_' or '-'), got {method!r}")
    if not re.fullmatch(r"[A-Za-z0-9]*", str(args.tag)):
        raise ValueError(f"--tag must match [A-Za-z0-9]* (no '_' or '-'), got {args.tag!r}")
    if int(args.image_stride) < 1:
        raise ValueError(f"--image_stride must be >= 1, got {args.image_stride}")
    if int(args.max_images) < 0:
        raise ValueError(f"--max_images must be >= 0, got {args.max_images}")
    if (int(args.max_images) > 0 or int(args.image_stride) > 1) and not str(args.tag):
        raise ValueError("Subset runs (--max_images > 0 or --image_stride > 1) require non-empty --tag")
    if int(args.n_hyp) < 1:
        raise ValueError(f"--n_hyp must be >= 1, got {args.n_hyp}")
    if int(args.refine_iters) < 0:
        raise ValueError(f"--refine_iters must be >= 0, got {args.refine_iters}")
    if int(args.mv_views) < 2:
        raise ValueError(f"--mv_views must be >= 2, got {args.mv_views}")

    full_method = f"{method}{args.tag}"
    return mode, str(method), full_method


def load_depth_mm(reader: SceneReader, dataset: str, scene_id: int, im_id: int) -> Optional[np.ndarray]:
    """Load depth map in millimeters (supports `.png` uint16 and `.tif` float32 for ITODD)."""
    cams = reader._scene_json(scene_id, "scene_camera")
    if cams is None or str(im_id) not in cams:
        return None
    dscale = float(cams[str(im_id)].get("depth_scale", 1.0))
    exts = (".tif", ".png") if dataset == "itodd" else (".png", ".tif")
    for ext in exts:
        path = osp.join(reader.split_dir, f"{scene_id:06d}", "depth", f"{im_id:06d}{ext}")
        if not osp.isfile(path):
            continue
        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            return None
        depth_mm = raw.astype(np.float32) * dscale
        depth_mm[~np.isfinite(depth_mm)] = 0.0
        return depth_mm
    return None


def build_stage1_coco_entry(
    scene_id: int,
    image_id: int,
    category_id: int,
    box_xyxy: np.ndarray,
    score: float,
    mask_np: np.ndarray,
    runtime_s: float,
) -> Dict:
    """Construct a single BOP'22 COCO JSON detection dict with uncompressed RLE mask."""
    bbox = xyxy_to_xywh(np.asarray(box_xyxy, dtype=np.float32)).tolist()
    rle = mask_to_rle(force_binary_mask(np.asarray(mask_np)))
    return {
        "scene_id": int(scene_id),
        "image_id": int(image_id),
        "category_id": int(category_id),
        "bbox": [float(v) for v in bbox],
        "score": float(score),
        "time": float(runtime_s),
        "segmentation": rle,
    }


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    return float(inter / union) if union > 0 else 0.0


def compute_mask_visib_diagnostics(
    reader: SceneReader,
    dataset: str,
    images: List[Tuple[int, int]],
    kept_masks_by_img: Dict[Tuple[int, int], List[np.ndarray]],
    bg_slab_raw_count: int,
    bg_slab_fp_count: int,
    total_estimates: int,
    total_instances: int,
    stage1_times: List[float],
    pose_times: List[float],
    total_times: List[float],
    full_method: str,
    track: str,
    mode: str,
) -> Optional[Dict]:
    """
    Compute class-agnostic Stage-1 recall@0.5 and high-glare recall@0.5 directly from
    `<split_dir>/<scene>/mask_visib/<im>_*.png` (works even when `scene_gt.json` is absent
    on HB and ITODD). Returns None if no `mask_visib` files are found.
    """
    total_gt = 0
    total_hit = 0
    glare_gt = 0
    glare_hit = 0
    has_any_mv = False

    for sc, im in images:
        mv_dir = osp.join(reader.split_dir, f"{sc:06d}", "mask_visib")
        if not osp.isdir(mv_dir):
            continue
        paths = sorted(glob.glob(osp.join(mv_dir, f"{im:06d}_*.png")))
        if not paths:
            continue
        has_any_mv = True
        rgb = load_rgb_uint8(reader.image_path(sc, im))
        pred_masks = kept_masks_by_img.get((sc, im), [])
        for mp in paths:
            gm = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if gm is None:
                continue
            gb = gm > 0
            if int(gb.sum()) < 400:
                continue
            total_gt += 1
            best_iou = max((_mask_iou(pm, gb) for pm in pred_masks), default=0.0)
            hit = int(best_iou >= 0.5)
            total_hit += hit
            hl = detect_specular_highlights(rgb, gb)
            if hl["spec_240_frac"] > 0.02:
                glare_gt += 1
                glare_hit += hit

    if not has_any_mv:
        return None

    mean_s1 = float(np.mean(stage1_times)) if stage1_times else 0.0
    mean_pose = float(np.mean(pose_times)) if pose_times else 0.0
    mean_tot = float(np.mean(total_times)) if total_times else (mean_s1 + mean_pose)
    return {
        "method": full_method,
        "dataset": dataset,
        "track": track,
        "mode": mode,
        "n_images": len(images),
        "total_gt_visib_masks": int(total_gt),
        "stage1_recall_at_05": round(total_hit / max(total_gt, 1), 4),
        "bg_slab_fp_count": int(bg_slab_fp_count),
        "bg_slab_raw_count": int(bg_slab_raw_count),
        "high_glare_gt_count": int(glare_gt),
        "high_glare_recall_at_05": round(glare_hit / max(glare_gt, 1), 4) if glare_gt > 0 else None,
        "estimates_over_instances": round(total_estimates / max(total_instances, 1), 4),
        "mean_stage1_time_per_image": round(mean_s1, 4),
        "mean_pose_time_per_image": round(mean_pose, 4),
        "mean_total_time_per_image": round(mean_tot, 4),
    }


def _load_or_compute_stage1_ref_cls(
    tpl_dir: str,
    obj_ids: List[int],
    encoder: SharedDINOv3Encoder,
    device: str,
) -> torch.Tensor:
    cache_path = osp.join(tpl_dir, "descriptors_dinov3_vitl16_pyrender_level0.pth")
    if osp.isfile(cache_path):
        cached = torch.load(cache_path, map_location=device, weights_only=True)
        if cached.shape == (len(obj_ids), 42, encoder.cls_dim):
            return F.normalize(cached.float(), dim=-1)

    idx42 = load_index_level_in_level2(0, "all")
    all_descs = []
    for oid in obj_ids:
        obj_dir = osp.join(tpl_dir, f"obj_{int(oid):06d}")
        crops = []
        for idx in idx42:
            p = osp.join(obj_dir, f"{int(idx):06d}.png")
            im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if im is None:
                crops.append(torch.zeros((3, 224, 224), dtype=torch.float32))
                continue
            if im.ndim == 3 and im.shape[2] == 4:
                rgba = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)
                mask = rgba[..., 3] > 127
                rgb = rgba[..., :3]
            elif im.ndim == 3 and im.shape[2] == 3:
                rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                mask = rgb.sum(-1) > 0
            else:
                rgb = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
                mask = rgb.sum(-1) > 0
            box = mask_to_box(mask)
            if box is None:
                crops.append(torch.zeros((3, 224, 224), dtype=torch.float32))
                continue
            l, t, s = box_to_square_crop(box, 1.0)
            rgb_t = normalize_rgb(torch.from_numpy(np.ascontiguousarray(rgb)).to(device))
            m_t = torch.from_numpy(np.ascontiguousarray(mask)).to(device)
            m_c = crop_resize(m_t[None].float(), l, t, s, 224)[0] > 0.5
            crops.append((crop_resize(rgb_t, l, t, s, 224) * m_c[None].float()).cpu())
        feats = encoder.extract_cls(torch.stack(crops, dim=0))
        all_descs.append(feats)
    out = F.normalize(torch.stack(all_descs, dim=0).float().to(device), dim=-1)
    return out


def _cam_w2c_from_reader(reader: SceneReader, sc: int, im: int) -> np.ndarray:
    c = reader._scene_json(sc, "scene_camera")[str(im)]
    if "cam_R_w2c" not in c or "cam_t_w2c" not in c:
        raise RuntimeError(
            f"--mode dirdmv requires 'cam_R_w2c' and 'cam_t_w2c' in scene_camera.json "
            f"(missing on scene {sc:06d}, im {im:06d})"
        )
    R = np.asarray(c["cam_R_w2c"], dtype=np.float64).reshape(3, 3)
    t = np.asarray(c["cam_t_w2c"], dtype=np.float64).reshape(3)
    return make_se3(R, t)


@torch.no_grad()
def _extract_corresp_in_full_image(
    rgb: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    obj_id: int,
    R_init: np.ndarray,
    t_init: np.ndarray,
    encoder: SharedDINOv3Encoder,
    renderer,
    crop_size: int = 448,
    crop_pad: float = 1.1,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    box = mask_to_box(mask)
    if box is None:
        return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0,))
    left, top, side = box_to_square_crop(box, crop_pad)
    S = crop_size
    K_c = crop_intrinsics(K, left, top, side, S)

    rgb_r, depth_r = renderer.render(obj_id, _pose_matrix(R_init, t_init), K_c, (S, S))
    depth_t = torch.from_numpy(depth_r).to(device)
    r_mask = depth_t > 0
    if int(r_mask.sum()) < 64:
        return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0,))

    img_t = normalize_rgb(torch.from_numpy(np.ascontiguousarray(rgb)).to(device))
    m_t = torch.from_numpy(np.ascontiguousarray(mask)).to(device)
    m_c = crop_resize(m_t[None].float(), left, top, side, S)[0] > 0.5
    q_img = crop_resize(img_t, left, top, side, S) * m_c
    r_img = normalize_rgb(torch.from_numpy(rgb_r).to(device)) * r_mask

    feats = encoder.extract(torch.stack([q_img, r_img], dim=0))
    Fq, Fr = feats[0], feats[1]
    q_valid = patch_pool_mask(m_c) >= 0.4
    xyz_map, _ = backproject_to_model(depth_t, K_c, R_init, t_init)
    r_xyz, r_cover = patch_pool_xyz(xyz_map, r_mask)
    r_valid = r_cover >= 0.5
    if not bool(q_valid.any()) or not bool(r_valid.any()):
        return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0,))

    centers = patch_centers(S, device)
    sim = Fq[q_valid] @ Fr[r_valid].T
    dist = torch.cdist(centers[q_valid], centers[r_valid])
    sim = sim.masked_fill(dist > 0.35 * S, float("-inf"))
    ia, ib = mutual_nn(sim)
    if len(ia) < 4:
        return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0,))

    pts3d = _np64(r_xyz[r_valid][ib])
    pts2d_crop = _np64(centers[q_valid][ia])
    weights = _np64(sim[ia, ib].clamp(0.1, 1.0))
    s = side / float(S)
    pts2d_full = np.stack(
        [left + (pts2d_crop[:, 0] + 0.5) * s - 0.5, top + (pts2d_crop[:, 1] + 0.5) * s - 0.5],
        axis=-1,
    )
    return pts3d, pts2d_full, weights


def run_bop_pipeline(args: argparse.Namespace) -> Dict:
    mode, _, full_method = resolve_and_validate_args(args)
    ds = args.dataset
    ds_dir = osp.join(args.root, "datasets", ds)
    tpl_dir = osp.join(args.root, "datasets", "templates_pyrender", ds)
    cad = cad_dir(ds_dir, ds)
    models_info = load_models_info(ds_dir, ds)
    all_obj_ids = sorted(models_info.keys())
    targets = load_targets(ds_dir)
    reader = SceneReader(ds_dir, ds)

    images = sorted(targets.keys())[:: int(args.image_stride)]
    if int(args.max_images) > 0:
        images = images[: int(args.max_images)]
    if not images:
        raise RuntimeError(f"No target images selected for dataset {ds}")

    if mode == "dirdmv":
        # Fail fast if dataset lacks camera extrinsics (`cam_R_w2c` / `cam_t_w2c`)
        _cam_w2c_from_reader(reader, images[0][0], images[0][1])

    stem = f"{full_method}_{ds}-{split_dashed(ds)}"
    seg_json_path = osp.join(args.root, "results", "seg_exps", f"{stem}.json")
    pose_csv_path = osp.join(args.root, "results", "pose_exps", f"{stem}.csv")
    stats_path = osp.join(args.root, "results", "pose_exps", f"{stem}_stats.json")
    diag_path = osp.join(args.out_diag_dir, f"{full_method}_{ds}_diag.json")
    os.makedirs(osp.dirname(osp.abspath(seg_json_path)), exist_ok=True)
    os.makedirs(osp.dirname(osp.abspath(pose_csv_path)), exist_ok=True)
    os.makedirs(osp.abspath(args.out_diag_dir), exist_ok=True)

    on_cuda = torch.device(args.device).type == "cuda"
    encoder = SharedDINOv3Encoder(device=args.device, amp=True)

    # ---------------- Stage 1: Detection ----------------
    stage1_dets_by_img: Dict[Tuple[int, int], List[Dict]] = {}
    kept_masks_by_img: Dict[Tuple[int, int], List[np.ndarray]] = {}
    stage1_times: List[float] = []
    bg_slab_raw_count = 0
    bg_slab_fp_count = 0
    use_dir_c = mode in ("dirabcrgb", "dirabcrgbd", "dirdmv")
    bg_max_area = float(args.stage1_bg_max_area) if use_dir_c else 1.0

    if args.detections is not None:
        loaded = load_detections(args.detections)
        known_times = [
            float(ds_list[0]["time"])
            for ds_list in loaded.values()
            if ds_list and "time" in ds_list[0] and float(ds_list[0]["time"]) > 0.0
        ]
        fb_time = float(np.mean(known_times)) if known_times else 0.0
        for sc, im in images:
            dets_raw = loaded.get((sc, im), [])
            t_s1 = float(dets_raw[0]["time"]) if (dets_raw and "time" in dets_raw[0]) else fb_time
            stage1_times.append(t_s1)
            kept_img = []
            masks_img = []
            H = W = None
            for d in dets_raw:
                m = det_mask(d)
                if H is None:
                    H, W = m.shape[:2]
                frac = float(m.sum()) / float(max(H * W, 1))
                if frac > 0.65:
                    bg_slab_raw_count += 1
                if frac > bg_max_area:
                    continue
                if frac > 0.65:
                    bg_slab_fp_count += 1
                kept_img.append(d)
                masks_img.append(m)
            stage1_dets_by_img[(sc, im)] = kept_img
            kept_masks_by_img[(sc, im)] = masks_img
    else:
        sam_model = load_sam2(
            "configs/sam2.1/sam2.1_hiera_l.yaml",
            "sam2_repo/checkpoints/sam2.1_hiera_large.pt",
            args.device,
        )
        amg = FastGPUAMG(
            sam_model,
            points_per_side=int(args.points_per_side),
            points_per_batch=256,
            pred_iou_thresh=0.8,
            stability_score_thresh=0.85,
            box_nms_thresh=0.7,
            segmentor_width_size=640,
            amp=True,
        )
        ref_cls = _load_or_compute_stage1_ref_cls(tpl_dir, all_obj_ids, encoder, args.device)
        coco_rows: List[Dict] = []

        # Warmup once on first image so timing reflects steady-state
        w_rgb = load_rgb_uint8(reader.image_path(*images[0]))
        _ = amg.generate_masks(w_rgb)
        if on_cuda:
            torch.cuda.synchronize()

        for n_i, (sc, im) in enumerate(images, 1):
            rgb = load_rgb_uint8(reader.image_path(sc, im))
            H, W = rgb.shape[:2]
            img_area = float(max(H * W, 1))

            if on_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            use_tone = use_dir_c and should_apply_stage1_tone_remap(rgb, mode=args.stage1_tone_remap)
            sam_inp = suppress_specular_for_sam2(rgb, clahe_clip=2.2, glare_knee=225.0) if use_tone else rgb
            props = amg.generate_masks(sam_inp)
            masks_t, boxes_t = props["masks"], props["boxes"]

            if len(masks_t) > 0:
                b_f = boxes_t.float()
                box_areas = ((b_f[:, 2] - b_f[:, 0]).clamp(min=0) * (b_f[:, 3] - b_f[:, 1]).clamp(min=0)) / img_area
                mask_areas = masks_t.flatten(1).sum(dim=1).float() / img_area
                keep_sz = (box_areas > (0.05**2)) & (mask_areas > 3e-4)
                bg_slab_raw_count += int(((mask_areas > 0.65) & keep_sz).sum().item())
                if bg_max_area < 1.0:
                    keep_sz = keep_sz & (mask_areas <= bg_max_area)
                masks_t, boxes_t = masks_t[keep_sz], boxes_t[keep_sz]

            img_dets: List[Dict] = []
            img_masks: List[np.ndarray] = []
            if len(masks_t) > 0:
                descs = encoder.extract_proposals_cls(rgb, masks_t, boxes_t)
                sim = torch.einsum("qd,otd->qot", descs.float(), ref_cls).clamp(0.0, 1.0)
                k_agg = min(5, sim.shape[-1])
                obj_scores = torch.topk(sim, k=k_agg, dim=-1)[0].mean(dim=-1)
                best_scores, best_oidx = obj_scores.max(dim=-1)
                keep_sc = best_scores > float(args.stage1_min_score)
                if bool(keep_sc.any()):
                    m_k = masks_t[keep_sc]
                    b_k = boxes_t[keep_sc]
                    s_k = best_scores[keep_sc]
                    o_k = best_oidx[keep_sc]
                    keep_nms = batched_nms(b_k.float(), s_k.float(), o_k, iou_threshold=0.25)
                    if len(keep_nms) > 100:
                        top_order = torch.topk(s_k[keep_nms], k=100).indices
                        keep_nms = keep_nms[top_order]
                    m_f = m_k[keep_nms].detach().cpu().numpy().astype(bool)
                    b_f = b_k[keep_nms].detach().cpu().numpy()
                    s_f = s_k[keep_nms].detach().cpu().tolist()
                    o_f = o_k[keep_nms].detach().cpu().tolist()
                    if on_cuda:
                        torch.cuda.synchronize()
                    s1_time = time.perf_counter() - t0
                    for m_np, box_xyxy, sc_val, oi in zip(m_f, b_f, s_f, o_f):
                        if float(m_np.sum()) / img_area > 0.65:
                            bg_slab_fp_count += 1
                        entry_coco = build_stage1_coco_entry(
                            scene_id=sc,
                            image_id=im,
                            category_id=all_obj_ids[int(oi)],
                            box_xyxy=box_xyxy,
                            score=float(sc_val),
                            mask_np=m_np,
                            runtime_s=s1_time,
                        )
                        coco_rows.append(entry_coco)
                        img_dets.append({"category_id": all_obj_ids[int(oi)], "score": float(sc_val), "mask": m_np, "time": s1_time})
                        img_masks.append(m_np)
                else:
                    if on_cuda:
                        torch.cuda.synchronize()
                    s1_time = time.perf_counter() - t0
            else:
                if on_cuda:
                    torch.cuda.synchronize()
                s1_time = time.perf_counter() - t0

            stage1_times.append(s1_time)
            stage1_dets_by_img[(sc, im)] = img_dets
            kept_masks_by_img[(sc, im)] = img_masks

        with open(seg_json_path, "w") as f:
            json.dump(coco_rows, f)
        del amg, sam_model
        if on_cuda:
            torch.cuda.empty_cache()

    # ---------------- Stage 2: 6D Pose Estimation ----------------
    pose_obj_ids = sorted({oid for im_key in images for oid in targets[im_key]})
    cache_dir = osp.join(tpl_dir, "pose_bank") if args.cache else None
    renderer = ObjectRenderer(cad, ds)
    try:
        t_onboard0 = time.perf_counter()
        base_bank = TemplateBank(
            ds, cad, tpl_dir, models_info, args.pose_set, encoder, renderer,
            crop_size=448, cache_dir=cache_dir, device=args.device,
        )
        bank_info = {}
        for oid in pose_obj_ids:
            e = base_bank.get(oid)
            bank_info[str(oid)] = {
                "shared": bool(e["shared"]),
                "seg_iou": None if math.isnan(float(e["seg_iou"])) else float(e["seg_iou"]),
                "n_truncated": int(e["n_truncated"]),
                "mean_valid_patches": float(e["valid"].sum(1).float().mean()),
            }
            if int(args.refine_iters) > 0 or int(args.n_hyp) > 1:
                renderer.render(oid, e["poses"][0].cpu().numpy(), e["K"][0].cpu().numpy(), (448, 448))

        object_profiles = None
        specular_bank = None
        spec_renderer = None
        if use_dir_c:
            object_profiles = {oid: classify_object_material_from_templates(tpl_dir, oid) for oid in pose_obj_ids}
            cand_oids = [oid for oid in pose_obj_ids if object_profiles[oid]["is_specular_candidate"]]
            if cand_oids:
                spec_renderer = SpecularTemplateRenderer(cad, metallic_factor=0.78, roughness_factor=0.28, preserve_textures=True)
                spec_overrides = {}
                for oid in cand_oids:
                    spec_overrides[oid] = build_lighting_invariant_bank_entry(
                        obj_id=oid,
                        diameter_mm=float(models_info[oid]["diameter"]),
                        extractor=encoder,
                        spec_renderer=spec_renderer,
                        views="level0",
                        rig_indices=(0, 1, 2),
                        crop_size=448,
                        device=args.device,
                    )
                specular_bank = _SpecularHybridBank(base_bank, spec_overrides)
                spec_renderer.close()

        if on_cuda:
            torch.cuda.synchronize()
        onboarding_time = time.perf_counter() - t_onboard0

        sym_mgr = SymmetryGroupManager(models_info=models_info)
        use_rgbd = (args.track == "rgbd")
        if args.rgb_z_lock == "on":
            enable_rgb_z = True
        elif args.rgb_z_lock == "off":
            enable_rgb_z = False
        else:
            enable_rgb_z = DEFAULT_RGB_Z_LOCK

        use_dec = mode != "dirabatched"
        use_sym = (mode != "dirabatched") and use_rgbd
        decoupled_refiner = (
            DepthSilhouetteDecoupledRefiner(
                DecoupledRefineConfig(
                    sil_weight=0.30,
                    edge_weight=0.15,
                    depth_weight=0.30,
                    rgb_sil_weight=0.0,
                    rgb_edge_weight=0.0,
                    use_rgbd=use_rgbd,
                    enable_rgb_z_lock=enable_rgb_z,
                )
            )
            if use_dec
            else None
        )
        spec_matcher = SpecularRobustMatcher(specular_downweight=0.65, edge_boost=0.35) if use_dir_c else None

        pose_cfg = BatchedPoseConfig(
            n_hyp=int(args.n_hyp),
            refine_iters=int(args.refine_iters),
            batch_refine=True,
            pnp_workers=6,
            use_symmetry_diversity=use_sym,
            use_decoupled_refine=use_dec,
            decoupled_use_rgbd=use_rgbd,
            use_specular_weights=use_dir_c,
            adaptive_thin_cover=use_dir_c,
        )
        estimator = BatchedPoseEstimator(
            encoder,
            base_bank,
            renderer,
            pose_cfg,
            device=args.device,
            symmetry_manager=sym_mgr,
            decoupled_refiner=decoupled_refiner,
            specular_matcher=spec_matcher,
            specular_bank=specular_bank,
            object_profiles=object_profiles,
        )

        quick = init_quick_eval(ds_dir, ds, no_quick_eval=bool(args.no_quick_eval))

        rows: List[Dict] = []
        records: List[Dict] = []
        pose_times: List[float] = []
        total_times: List[float] = []
        n_targets = n_instances = n_fallbacks = 0
        n_eval_images = 0

        if mode != "dirdmv":
            for idx_im, (sc, im) in enumerate(images):
                rgb = load_rgb_uint8(reader.image_path(sc, im))
                K = reader.K(sc, im)
                depth_mm = load_depth_mm(reader, ds, sc, im) if use_rgbd else None
                gts = reader.gt(sc, im)
                t_img = targets[(sc, im)]
                dets_raw = stage1_dets_by_img.get((sc, im), [])

                dets = []
                for oid, inst_count in t_img.items():
                    cand = sorted((d for d in dets_raw if int(d["category_id"]) == oid), key=lambda x: -float(x["score"]))
                    for d in cand[:inst_count]:
                        m_np = d["mask"] if "mask" in d else det_mask(d)
                        dets.append({"obj_id": oid, "mask": m_np, "score": float(d["score"])})

                if use_dec:
                    dets = filter_stage1_detections(
                        dets, rgb.shape[:2], min_score=0.0, max_area_frac=bg_max_area, min_area_px=64, min_compactness=0.01
                    )

                n_targets += len(t_img)
                n_instances += sum(t_img.values())

                if on_cuda:
                    torch.cuda.synchronize()
                t_p0 = time.perf_counter()
                results = estimator.estimate_image(rgb, K, dets, depth_mm=depth_mm)
                if on_cuda:
                    torch.cuda.synchronize()
                pose_time = time.perf_counter() - t_p0
                s1_time = stage1_times[idx_im]
                tot_time = s1_time + pose_time
                pose_times.append(pose_time)
                total_times.append(tot_time)

                ests = []
                for res in results:
                    if res is None:
                        continue
                    rows.append({
                        "scene_id": sc, "im_id": im, "obj_id": res["obj_id"],
                        "score": res["score"], "R": res["R"], "t": res["t"], "time": tot_time,
                    })
                    records.append({
                        "scene_id": sc, "im_id": im, "obj_id": res["obj_id"],
                        "score": res["score"], "template": res["template"],
                        "n_matches": res["n_matches"], "n_inliers": res["n_inliers"],
                        "fallback": res["fallback"], "sim": res["sim"],
                        "refine_steps": res["refine_steps"], "fm_score": res["fm_score"],
                        "roll": res["roll"], "hyp_rank": res["hyp_rank"],
                    })
                    n_fallbacks += int(res["fallback"])
                    ests.append({"obj_id": res["obj_id"], "R": res["R"], "t": res["t"]})

                if quick is not None and gts is not None:
                    quick.add_image(sc, im, K, rgb.shape[1], t_img, ests, gts)
                    n_eval_images += 1
        else:
            # Dir-D Multi-View NBV Pose-Graph Fusion per scene
            uq_eval = TrainingFreePoseUncertainty(nbv_threshold=float(args.mv_uncert_thresh), symmetry_manager=sym_mgr)
            fuser = MultiViewPoseGraphFuser()
            by_scene: Dict[int, List[Tuple[int, int]]] = {}
            for idx_im, (sc, im) in enumerate(images):
                by_scene.setdefault(sc, []).append((idx_im, im))

            for sc, sc_items in by_scene.items():
                frame_cache = {}
                for idx_im, im in sc_items:
                    rgb = load_rgb_uint8(reader.image_path(sc, im))
                    K = reader.K(sc, im)
                    T_w2c = _cam_w2c_from_reader(reader, sc, im)
                    depth_mm = load_depth_mm(reader, ds, sc, im) if use_rgbd else None
                    t_img = targets[(sc, im)]
                    dets_raw = stage1_dets_by_img.get((sc, im), [])
                    dets = []
                    for oid, inst_count in t_img.items():
                        cand = sorted((d for d in dets_raw if int(d["category_id"]) == oid), key=lambda x: -float(x["score"]))
                        for d in cand[:inst_count]:
                            m_np = d["mask"] if "mask" in d else det_mask(d)
                            dets.append({"obj_id": oid, "mask": m_np, "score": float(d["score"])})
                    dets = filter_stage1_detections(
                        dets, rgb.shape[:2], min_score=0.0, max_area_frac=bg_max_area, min_area_px=64, min_compactness=0.01
                    )

                    if on_cuda:
                        torch.cuda.synchronize()
                    t_p0 = time.perf_counter()
                    res_list = estimator.estimate_image(rgb, K, dets, depth_mm=depth_mm, return_diagnostics=True)
                    if on_cuda:
                        torch.cuda.synchronize()
                    sv_time = time.perf_counter() - t_p0

                    per_oid_single = {}
                    for d, r in zip(dets, res_list):
                        if r is not None and t_img.get(r["obj_id"], 0) == 1:
                            hl = detect_specular_highlights(rgb, d["mask"])
                            u_rep = uq_eval.evaluate(r, specular_frac=hl["spec_peak_frac"])
                            per_oid_single[r["obj_id"]] = {"det": d, "res": r, "u": u_rep}
                    frame_cache[im] = {
                        "idx_im": idx_im, "rgb": rgb, "K": K, "T_w2c": T_w2c,
                        "t_img": t_img, "dets": dets, "res_list": res_list,
                        "sv_time": sv_time, "per_oid": per_oid_single,
                        "gts": reader.gt(sc, im),
                    }

                for _, im0 in sc_items:
                    fc0 = frame_cache[im0]
                    idx_im = fc0["idx_im"]
                    t_img = fc0["t_img"]
                    n_targets += len(t_img)
                    n_instances += sum(t_img.values())

                    if on_cuda:
                        torch.cuda.synchronize()
                    t_mv0 = time.perf_counter()
                    cam0_pos = invert_se3(fc0["T_w2c"])[:3, 3]
                    fused_by_oid = {}
                    for oid, item0 in fc0["per_oid"].items():
                        u0 = item0["u"]
                        if float(args.mv_uncert_thresh) > 0.0 and not u0.needs_nbv:
                            continue
                        r0 = item0["res"]
                        obj_world = invert_se3(fc0["T_w2c"])[:3, :3] @ r0["t"] + cam0_pos
                        v0 = cam0_pos - obj_world
                        v0 /= max(np.linalg.norm(v0), 1e-6)
                        partners = []
                        for _, imk in sc_items:
                            if imk == im0 or oid not in frame_cache[imk]["per_oid"]:
                                continue
                            camk_pos = invert_se3(frame_cache[imk]["T_w2c"])[:3, 3]
                            vk = camk_pos - obj_world
                            vk /= max(np.linalg.norm(vk), 1e-6)
                            ang = math.degrees(math.acos(np.clip(float(np.dot(v0, vk)), -1.0, 1.0)))
                            if 15.0 <= ang <= 65.0:
                                partners.append((abs(ang - 32.0), imk))
                        partners.sort(key=lambda x: x[0])
                        if not partners:
                            continue

                        raw_views = [
                            ViewObservation(
                                K=fc0["K"], T_camk_from_cam0=np.eye(4), pose_R=r0["R"], pose_t=r0["t"],
                                mask=item0["det"]["mask"], confidence=max(0.15, 1.0 - u0.total_u),
                            )
                        ]
                        partner_meta = [(fc0, item0, np.eye(4))]
                        for _, imk in partners[: int(args.mv_views) - 1]:
                            fck = frame_cache[imk]
                            itk = fck["per_oid"][oid]
                            rk, uk = itk["res"], itk["u"]
                            T_rel = relative_camera_transform(fc0["T_w2c"], fck["T_w2c"])
                            raw_views.append(
                                ViewObservation(
                                    K=fck["K"], T_camk_from_cam0=T_rel, pose_R=rk["R"], pose_t=rk["t"],
                                    mask=itk["det"]["mask"], confidence=max(0.15, 1.0 - uk.total_u),
                                )
                            )
                            partner_meta.append((fck, itk, T_rel))

                        seed_out = fuser.fuse(raw_views, renderer=renderer, obj_id=oid)
                        T_seed0 = _pose_matrix(seed_out["R"], seed_out["t"])
                        cons_views = []
                        for vi, (fci, iti, T_rel_i) in enumerate(partner_meta):
                            T_i = T_rel_i @ T_seed0
                            p3_i, p2_i, w_i = _extract_corresp_in_full_image(
                                fci["rgb"], iti["det"]["mask"], fci["K"], oid,
                                T_i[:3, :3], T_i[:3, 3], encoder, renderer, device=args.device,
                            )
                            cons_views.append(
                                ViewObservation(
                                    K=fci["K"], T_camk_from_cam0=T_rel_i,
                                    pose_R=T_i[:3, :3], pose_t=T_i[:3, 3],
                                    pts3d=p3_i, pts2d=p2_i, weights=w_i,
                                    mask=iti["det"]["mask"], confidence=raw_views[vi].confidence,
                                )
                            )
                        fused_out = fuser.fuse(
                            cons_views, extra_seed_poses_cam0=[(seed_out["R"], seed_out["t"])],
                            renderer=renderer, obj_id=oid,
                        )
                        fused_by_oid[oid] = (fused_out["R"], fused_out["t"])

                    if on_cuda:
                        torch.cuda.synchronize()
                    mv_time = time.perf_counter() - t_mv0
                    pose_time = fc0["sv_time"] + mv_time
                    tot_time = stage1_times[idx_im] + pose_time
                    pose_times.append(pose_time)
                    total_times.append(tot_time)

                    ests = []
                    for res in fc0["res_list"]:
                        if res is None:
                            continue
                        R_use, t_use = fused_by_oid.get(res["obj_id"], (res["R"], res["t"]))
                        rows.append({
                            "scene_id": sc, "im_id": im0, "obj_id": res["obj_id"],
                            "score": res["score"], "R": R_use, "t": t_use, "time": tot_time,
                        })
                        records.append({
                            "scene_id": sc, "im_id": im0, "obj_id": res["obj_id"],
                            "score": res["score"], "template": res["template"],
                            "n_matches": res["n_matches"], "n_inliers": res["n_inliers"],
                            "fallback": res["fallback"], "sim": res["sim"],
                            "refine_steps": res["refine_steps"], "fm_score": res["fm_score"],
                            "roll": res["roll"], "hyp_rank": res["hyp_rank"],
                            "mv_fused": bool(res["obj_id"] in fused_by_oid),
                        })
                        n_fallbacks += int(res["fallback"])
                        ests.append({"obj_id": res["obj_id"], "R": R_use, "t": t_use})

                    if quick is not None and fc0["gts"] is not None:
                        quick.add_image(sc, im0, fc0["K"], fc0["rgb"].shape[1], t_img, ests, fc0["gts"])
                        n_eval_images += 1

        save_bop_csv(pose_csv_path, rows)
        quick_summary = quick.summary() if quick is not None and n_eval_images > 0 else None
        mean_s1 = float(np.mean(stage1_times)) if stage1_times else 0.0
        mean_pose = float(np.mean(pose_times)) if pose_times else 0.0
        mean_tot = float(np.mean(total_times)) if total_times else 0.0
        mean_matches = float(np.mean([r["n_matches"] for r in records])) if records else None
        mean_inliers = float(np.mean([r["n_inliers"] for r in records])) if records else None
        n_img = max(len(images), 1)
        timers = {k: float(v) / n_img for k, v in estimator.timers.items()}

        diag_mv = compute_mask_visib_diagnostics(
            reader=reader,
            dataset=ds,
            images=images,
            kept_masks_by_img=kept_masks_by_img,
            bg_slab_raw_count=bg_slab_raw_count,
            bg_slab_fp_count=bg_slab_fp_count,
            total_estimates=len(rows),
            total_instances=n_instances,
            stage1_times=stage1_times,
            pose_times=pose_times,
            total_times=total_times,
            full_method=full_method,
            track=args.track,
            mode=mode,
        )
        if diag_mv is not None:
            with open(diag_path, "w") as f:
                json.dump(diag_mv, f, indent=2)

        counts_dict = {
            "images": len(images),
            "targets": n_targets,
            "instances": n_instances,
            "estimates": len(rows),
            "fallbacks": n_fallbacks,
        }
        stats = {
            "args": vars(args),
            "track": args.track,
            "mode": mode,
            "method": full_method,
            "dataset": ds,
            "split": split_dashed(ds),
            "counts": counts_dict,
            "images": len(images),
            "targets": n_targets,
            "instances": n_instances,
            "estimates": len(rows),
            "fallbacks": n_fallbacks,
            "onboarding_time": onboarding_time,
            "bank": bank_info,
            "mean_n_matches": mean_matches,
            "mean_n_inliers": mean_inliers,
            "mean_stage1_time_per_image": mean_s1,
            "mean_pose_time_per_image": mean_pose,
            "mean_total_time_per_image": mean_tot,
            "timers": timers,
            "diag": diag_mv,
            "quick_eval": quick_summary,
            "estimate_records": records,
        }
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

        estimator.close()
        summary_msg = (
            f"done: {pose_csv_path} | method={full_method} ds={ds} track={args.track} mode={mode} | "
            f"images={len(images)} instances={n_instances} estimates={len(rows)} fallbacks={n_fallbacks} | "
            f"s1={mean_s1:.3f}s pose={mean_pose:.3f}s tot={mean_tot:.3f}s/img"
        )
        if quick_summary is not None:
            summary_msg += (
                f" | quick: AR_mssd={quick_summary['AR_mssd']:.3f} AR_mspd={quick_summary['AR_mspd']:.3f} "
                f"AR2={quick_summary['AR_mean2']:.3f}"
            )
        if diag_mv is not None:
            summary_msg += (
                f" | diag: s1_rec@0.5={diag_mv['stage1_recall_at_05']:.3f} "
                f"bg_slabs={diag_mv['bg_slab_fp_count']}/{diag_mv['bg_slab_raw_count']} "
                f"glare_rec={diag_mv['high_glare_recall_at_05']}"
            )
        print(summary_msg)
        return {
            "seg_json": seg_json_path if args.detections is None else args.detections,
            "pose_csv": pose_csv_path,
            "stats_json": stats_path,
            "diag_json": diag_path if diag_mv is not None else None,
            "full_method": full_method,
            "stats": stats,
        }
    finally:
        renderer.close()
        reset_shared_offscreen_renderer()


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    run_bop_pipeline(args)


if __name__ == "__main__":
    main()
