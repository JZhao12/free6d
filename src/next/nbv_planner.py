"""
Direction D (Part 3): Uncertainty-Driven Eye-in-Hand Next-Best-View (NBV) Planner.

Given an uncertain single-view estimate (`UncertaintyReport.needs_nbv == True`), proposes
reachable spherical-cap camera viewpoints around the target object and ranks them by
expected information gain tailored to the diagnosed failure cause:
- `SYMMETRY_AMBIGUITY`: maximizes geometric/vertex projection divergence between competing
  top-2 hypotheses (e.g., rotating 30 deg to expose the oblique bevel of a trapezoidal pipe).
- `OCCLUSION`: moves away from the occluded boundary quadrant toward clear viewing elevation.
- `SPECULAR_GLARE`: moves off the specular reflection bisector by 25-35 deg to clear glare.
- `LOW_INLIERS`: maximizes baseline parallax angle (30-45 deg) while minimizing arm travel cost.
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.next.multiview_fusion import invert_se3
from src.next.uncertainty import UncertaintyReport


@dataclass
class NBVCandidate:
    T_base_cam_m: np.ndarray  # (4, 4) target Eye-in-Hand camera pose in robot base frame (meters)
    delta_T_cam0_to_cam1_mm: np.ndarray  # (4, 4) OpenCV relative transform from cam0 to cam1 (mm)
    info_gain: float
    motion_cost: float
    score: float
    az_deg: float
    tilt_deg: float
    reason: str


def _look_at_base(cam_pos_m: np.ndarray, target_pos_m: np.ndarray, up_hint: np.ndarray = None) -> np.ndarray:
    """
    Build a 4x4 camera-to-base transform `T_base_cam` (OpenCV camera convention: +Z toward
    target, +X right, +Y down) positioned at `cam_pos_m` looking at `target_pos_m`.
    """
    if up_hint is None:
        up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z = target_pos_m - cam_pos_m
    zn = np.linalg.norm(z)
    if zn < 1e-6:
        z = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        z = z / zn
    # Camera +Y should point roughly opposite to world +Z ("down")
    if abs(float(np.dot(z, up_hint))) > 0.96:
        up_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x = np.cross(z, up_hint)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x
    T[:3, 1] = y
    T[:3, 2] = z
    T[:3, 3] = cam_pos_m
    return T


class ActiveNBVPlanner:
    """
    Spherical-cap Next-Best-View planner for a generic 6-DoF Eye-in-Hand manipulator.
    """

    def __init__(
        self,
        tilt_angles_deg: Tuple[float, ...] = (25.0, 38.0),
        azimuth_steps: int = 8,
        min_cam_z_m: float = 0.15,
        max_reach_m: float = 0.85,
        motion_weight: float = 0.25,
    ):
        self.tilt_angles_deg = tuple(float(a) for a in tilt_angles_deg)
        self.azimuth_steps = int(azimuth_steps)
        self.min_cam_z_m = float(min_cam_z_m)
        self.max_reach_m = float(max_reach_m)
        self.motion_weight = float(motion_weight)

    def plan(
        self,
        T_base_cam0_m: np.ndarray,
        pose_result: Dict,
        uncertainty: UncertaintyReport,
        mesh_pts_mm: Optional[np.ndarray] = None,
        visited_cam_positions_m: Optional[List[np.ndarray]] = None,
        top_n: int = 3,
    ) -> List[NBVCandidate]:
        """
        Generate and rank candidate NBV camera poses in robot base frame (meters).
        """
        T0 = np.asarray(T_base_cam0_m, dtype=np.float64).reshape(4, 4)
        cam0_pos = T0[:3, 3]
        t_obj_cam0_m = np.asarray(pose_result["t"], dtype=np.float64).reshape(3) / 1000.0
        target_base = (T0[:3, :3] @ t_obj_cam0_m) + cam0_pos

        v0 = cam0_pos - target_base
        radius = float(np.linalg.norm(v0))
        if radius < 0.08:
            radius = 0.35
            v0 = np.array([0.0, 0.0, radius], dtype=np.float64)
        v0_dir = v0 / radius

        # Local orthonormal frame around current viewing ray `v0_dir`
        ref_ax = np.array([1.0, 0.0, 0.0]) if abs(v0_dir[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
        u_ax = np.cross(v0_dir, ref_ax)
        u_ax /= np.linalg.norm(u_ax)
        w_ax = np.cross(v0_dir, u_ax)

        visited = [cam0_pos] + [np.asarray(p, dtype=np.float64) for p in (visited_cam_positions_m or [])]

        # Prepare hypothesis comparison vertices for SYMMETRY_AMBIGUITY gain
        cands_hyp = pose_result.get("cands", [])
        pts_m = None
        if mesh_pts_mm is not None and len(mesh_pts_mm) > 0:
            p = np.asarray(mesh_pts_mm, dtype=np.float64).reshape(-1, 3) / 1000.0
            stride = max(1, len(p) // 128)
            pts_m = p[::stride]
        elif len(cands_hyp) >= 2:
            # Synthesize 6 cardinal probe points (50 mm radius) if mesh vertices not passed
            pts_m = np.vstack([np.eye(3), -np.eye(3)]) * 0.05

        ranked: List[NBVCandidate] = []
        for tilt_deg in self.tilt_angles_deg:
            tilt = math.radians(tilt_deg)
            for k in range(self.azimuth_steps):
                az_deg = 360.0 * k / self.azimuth_steps
                az = math.radians(az_deg)
                dir_cand = (
                    math.cos(tilt) * v0_dir
                    + math.sin(tilt) * (math.cos(az) * u_ax + math.sin(az) * w_ax)
                )
                dir_cand /= np.linalg.norm(dir_cand)
                pos_cand = target_base + radius * dir_cand

                # Workspace & table clearance safety check
                if pos_cand[2] < self.min_cam_z_m or np.linalg.norm(pos_cand) > self.max_reach_m:
                    continue

                T_cand = _look_at_base(pos_cand, target_base)
                # Relative transform cam0 -> cam1 in mm
                T_rel_mm = invert_se3(T_cand) @ T0
                T_rel_mm[:3, 3] *= 1000.0

                # Novelty relative to all visited viewpoints
                min_visit_ang = min(
                    math.degrees(
                        math.acos(
                            np.clip(
                                float(np.dot(dir_cand, (vp - target_base) / max(np.linalg.norm(vp - target_base), 1e-6))),
                                -1.0,
                                1.0,
                            )
                        )
                    )
                    for vp in visited
                )
                novelty_gain = min(1.0, min_visit_ang / 35.0)

                # Cause-specific expected information gain
                if uncertainty.dominant_cause == "SYMMETRY_AMBIGUITY" and len(cands_hyp) >= 2 and pts_m is not None:
                    # Measure 2D angular divergence of the top-2 hypotheses from the candidate viewpoint
                    R1, t1 = np.asarray(cands_hyp[0]["R"]), np.asarray(cands_hyp[0]["t"]) / 1000.0
                    R2, t2 = np.asarray(cands_hyp[1]["R"]), np.asarray(cands_hyp[1]["t"]) / 1000.0
                    T_c0_to_c1_m = invert_se3(T_cand) @ T0
                    X1_c1 = (pts_m @ R1.T + t1) @ T_c0_to_c1_m[:3, :3].T + T_c0_to_c1_m[:3, 3]
                    X2_c1 = (pts_m @ R2.T + t2) @ T_c0_to_c1_m[:3, :3].T + T_c0_to_c1_m[:3, 3]
                    uv1 = X1_c1[:, :2] / np.maximum(X1_c1[:, 2:3], 0.05)
                    uv2 = X2_c1[:, :2] / np.maximum(X2_c1[:, 2:3], 0.05)
                    disambig_gain = float(np.clip(np.linalg.norm(uv1 - uv2, axis=-1).mean() * 5.0, 0.0, 1.5))
                    info_gain = 0.4 * novelty_gain + 0.6 * disambig_gain
                    reason = "disambiguate_hypotheses"
                elif uncertainty.dominant_cause == "SPECULAR_GLARE":
                    # Glare drops steeply when moving 25-40 deg off the current reflection ray
                    glare_clear = math.sin(min(math.pi / 2.0, math.radians(min_visit_ang * 2.0)))
                    info_gain = 0.5 * novelty_gain + 0.5 * glare_clear
                    reason = "avoid_specular_reflection"
                elif uncertainty.dominant_cause == "OCCLUSION":
                    # Prefer higher-elevation oblique angle to look over neighboring occluders
                    elev_bonus = float(np.clip(pos_cand[2] / max(radius + target_base[2], 0.2), 0.0, 1.0))
                    info_gain = 0.65 * novelty_gain + 0.35 * elev_bonus
                    reason = "clear_occlusion"
                else:
                    info_gain = novelty_gain
                    reason = "maximize_parallax"

                motion_cost = float(np.linalg.norm(pos_cand - cam0_pos) / max(radius, 0.1))
                score = info_gain - self.motion_weight * motion_cost
                ranked.append(
                    NBVCandidate(
                        T_base_cam_m=T_cand,
                        delta_T_cam0_to_cam1_mm=T_rel_mm,
                        info_gain=float(info_gain),
                        motion_cost=motion_cost,
                        score=float(score),
                        az_deg=az_deg,
                        tilt_deg=tilt_deg,
                        reason=reason,
                    )
                )

        ranked.sort(key=lambda c: c.score, reverse=True)
        return ranked[:top_n]
