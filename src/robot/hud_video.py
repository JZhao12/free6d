"""
Real-Time 6D Pose & Robotic Closed-Loop HUD Video Renderer (OpenCV + H.264 FFmpeg).

Generates publication-grade IROS 2027 multimedia videos with:
- Oriented 3D CAD bounding-box wireframes + RGB 3D coordinate axes
- Semi-transparent mask overlays & contours
- Specular highlight mask overlay (Direction C)
- Live Z-depth error bar (Direction B)
- Live uncertainty gauge & NBV state badge (Direction D)
- Per-stage latency telemetry & real-time FPS counter (Direction A)
- Side-by-side split-screen comparator ("Original Free6D vs StreamSym-6D")
"""
import os
import subprocess
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _project_3d(pts_mm: np.ndarray, R: np.ndarray, t_mm: np.ndarray, K: np.ndarray) -> np.ndarray:
    xc = pts_mm @ R.T + t_mm[None, :]
    z = np.maximum(xc[:, 2], 1e-3)
    u = K[0, 0] * xc[:, 0] / z + K[0, 2]
    v = K[1, 1] * xc[:, 1] / z + K[1, 2]
    return np.stack([u, v], axis=-1)


def draw_oriented_bbox_and_axes(
    img_rgb: np.ndarray,
    R: np.ndarray,
    t_mm: np.ndarray,
    K: np.ndarray,
    extents_mm: np.ndarray,
    centroid_mm: Optional[np.ndarray] = None,
    color_rgb: Tuple[int, int, int] = (50, 235, 110),
    thickness: int = 2,
    draw_axes: bool = True,
) -> np.ndarray:
    """Draw 3D oriented bounding box and RGB XYZ axes onto a copy of `img_rgb`."""
    out = img_rgb.copy()
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t_mm = np.asarray(t_mm, dtype=np.float64).reshape(3)
    if t_mm[2] <= 10.0:
        return out

    ex, ey, ez = np.asarray(extents_mm, dtype=np.float64) * 0.5
    c = np.zeros(3, dtype=np.float64) if centroid_mm is None else np.asarray(centroid_mm, dtype=np.float64)
    corners = np.array(
        [
            [-ex, -ey, -ez],
            [ex, -ey, -ez],
            [ex, ey, -ez],
            [-ex, ey, -ez],
            [-ex, -ey, ez],
            [ex, -ey, ez],
            [ex, ey, ez],
            [-ex, ey, ez],
        ],
        dtype=np.float64,
    ) + c[None, :]

    pts2d = np.rint(_project_3d(corners, R, t_mm, K)).astype(np.int32)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for a, b in edges:
        cv2.line(out, tuple(pts2d[a]), tuple(pts2d[b]), color_rgb, thickness, cv2.LINE_AA)

    if draw_axes:
        axis_len = max(25.0, float(np.mean(extents_mm)) * 0.65)
        ax_pts = np.array(
            [c, c + [axis_len, 0, 0], c + [0, axis_len, 0], c + [0, 0, axis_len]],
            dtype=np.float64,
        )
        ax2d = np.rint(_project_3d(ax_pts, R, t_mm, K)).astype(np.int32)
        o = tuple(ax2d[0])
        cv2.line(out, o, tuple(ax2d[1]), (255, 60, 60), thickness + 1, cv2.LINE_AA)   # X red
        cv2.line(out, o, tuple(ax2d[2]), (60, 255, 60), thickness + 1, cv2.LINE_AA)   # Y green
        cv2.line(out, o, tuple(ax2d[3]), (70, 140, 255), thickness + 1, cv2.LINE_AA)  # Z blue
    return out


def render_hud_panel(
    img_rgb: np.ndarray,
    title: str,
    metrics_lines: List[str],
    badge_text: Optional[str] = None,
    badge_color_rgb: Tuple[int, int, int] = (40, 200, 100),
    z_err_pct: Optional[float] = None,
    uncertainty_val: Optional[float] = None,
    highlight_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Overlay clean translucent telemetry HUD, optional highlight mask, Z-bar, and U-gauge."""
    out = img_rgb.copy()
    H, W = out.shape[:2]

    if highlight_mask is not None and highlight_mask.shape[:2] == (H, W) and highlight_mask.any():
        overlay = out.copy()
        overlay[highlight_mask] = (255, 195, 0)
        out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)

    # Top dark translucent banner
    banner_h = 34
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (W, banner_h), (18, 22, 28), -1)
    out = cv2.addWeighted(overlay, 0.78, out, 0.22, 0)
    cv2.putText(out, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (240, 245, 255), 2, cv2.LINE_AA)

    if badge_text:
        (tw, _), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        bx = W - tw - 20
        cv2.rectangle(out, (bx - 6, 5), (W - 8, 29), badge_color_rgb, -1)
        cv2.putText(out, badge_text, (bx, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 18, 22), 2, cv2.LINE_AA)

    # Bottom-left metrics box
    if metrics_lines:
        box_h = 18 + 20 * len(metrics_lines)
        box_w = min(W - 16, 420)
        y0 = H - box_h - 8
        overlay = out.copy()
        cv2.rectangle(overlay, (8, y0), (8 + box_w, H - 8), (15, 18, 24), -1)
        out = cv2.addWeighted(overlay, 0.75, out, 0.25, 0)
        for i, line in enumerate(metrics_lines):
            cv2.putText(
                out,
                line,
                (16, y0 + 22 + 20 * i),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (225, 235, 245),
                1,
                cv2.LINE_AA,
            )

    # Bottom-right Z-depth error bar or Uncertainty gauge
    if z_err_pct is not None:
        gx0, gy0, gw, gh = W - 180, H - 46, 168, 36
        overlay = out.copy()
        cv2.rectangle(overlay, (gx0, gy0), (gx0 + gw, gy0 + gh), (15, 18, 24), -1)
        out = cv2.addWeighted(overlay, 0.78, out, 0.22, 0)
        frac = min(1.0, abs(z_err_pct) / 15.0)
        bar_col = (50, 220, 100) if abs(z_err_pct) < 3.0 else ((250, 190, 40) if abs(z_err_pct) < 7.0 else (240, 65, 65))
        cv2.putText(out, f"Z err: {z_err_pct:+.1f}%", (gx0 + 8, gy0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 240, 245), 1, cv2.LINE_AA)
        cv2.rectangle(out, (gx0 + 8, gy0 + 22), (gx0 + gw - 8, gy0 + 30), (60, 65, 75), -1)
        cv2.rectangle(out, (gx0 + 8, gy0 + 22), (gx0 + 8 + int((gw - 16) * frac), gy0 + 30), bar_col, -1)

    if uncertainty_val is not None:
        gx0, gy0, gw, gh = W - 180, H - 90, 168, 36
        overlay = out.copy()
        cv2.rectangle(overlay, (gx0, gy0), (gx0 + gw, gy0 + gh), (15, 18, 24), -1)
        out = cv2.addWeighted(overlay, 0.78, out, 0.22, 0)
        u_clip = float(np.clip(uncertainty_val, 0.0, 1.0))
        u_col = (50, 220, 100) if u_clip < 0.42 else (245, 75, 75)
        cv2.putText(out, f"Uncertainty: {u_clip:.2f}", (gx0 + 8, gy0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 240, 245), 1, cv2.LINE_AA)
        cv2.rectangle(out, (gx0 + 8, gy0 + 22), (gx0 + gw - 8, gy0 + 30), (60, 65, 75), -1)
        cv2.rectangle(out, (gx0 + 8, gy0 + 22), (gx0 + 8 + int((gw - 16) * u_clip), gy0 + 30), u_col, -1)

    return out


def write_mp4_h264(frames_rgb: List[np.ndarray], out_path: str, fps: float = 15.0) -> str:
    """Encode RGB frames to a universal H.264 `yuv420p` MP4 via ffmpeg."""
    if not frames_rgb:
        raise ValueError("frames_rgb cannot be empty")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    H, W = frames_rgb[0].shape[:2]
    # H.264 requires even dimensions
    W_even = W - (W % 2)
    H_even = H - (H % 2)
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W_even}x{H_even}",
        "-r", f"{fps:.2f}",
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-preset", "fast",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for fr in frames_rgb:
        arr = np.ascontiguousarray(fr[:H_even, :W_even, :3], dtype=np.uint8)
        proc.stdin.write(arr.tobytes())
    proc.stdin.close()
    err = proc.stderr.read()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {err.decode('utf-8', errors='replace')}")
    return out_path
