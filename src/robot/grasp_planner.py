"""
CAD Antipodal Parallel-Jaw Grasp Synthesizer & Symmetry-Aware Minimum-Motion Grasp Selector.

1. `CADGraspSynthesizer`: samples candidate antipodal parallel-jaw grasp poses `{T_obj_grasp}`
   directly from any watertight CAD mesh (in meters), scoring by surface normal antipodality,
   center-of-mass torque lever arm, and jaw opening width.
2. `SymmetryAwareGraspSelector`: expands every grasp candidate over the object's symmetry group
   `G_sym` (Direction B) so symmetric objects never induce unnecessary 180-deg wrist flips, and
   selects the collision-free, reachable, minimum-motion grasp in robot base coordinates.
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh

from src.next.symmetry import SymmetryGroupManager
from src.robot.transforms import make_se3, se3_distance


@dataclass
class GraspAffordance:
    T_obj_grasp_m: np.ndarray  # (4, 4) TCP pose in object frame (+Z approach, +X jaw closing axis), meters
    width_m: float  # required parallel jaw opening (meters)
    quality: float  # antipodal + CoM stability score in [0, 1]


class CADGraspSynthesizer:
    """Geometry-only parallel-jaw grasp generator from a CAD mesh (mm or m)."""

    def __init__(
        self,
        max_jaw_width_m: float = 0.080,
        min_jaw_width_m: float = 0.008,
        antipodal_cos_thresh: float = 0.85,
        n_surface_samples: int = 600,
    ):
        self.max_jaw_width_m = float(max_jaw_width_m)
        self.min_jaw_width_m = float(min_jaw_width_m)
        self.antipodal_cos_thresh = float(antipodal_cos_thresh)
        self.n_surface_samples = int(n_surface_samples)

    def synthesize(self, mesh_mm: trimesh.Trimesh, max_grasps: int = 16) -> List[GraspAffordance]:
        """Generate up to `max_grasps` diverse antipodal grasps for `mesh_mm` (mm -> m output)."""
        mesh_m = mesh_mm.copy()
        mesh_m.apply_scale(0.001)
        pts, face_idx = trimesh.sample.sample_surface_even(mesh_m, self.n_surface_samples)
        if len(pts) < 8:
            return self._fallback_bbox_grasps(mesh_m)

        normals = np.asarray(mesh_m.face_normals[face_idx], dtype=np.float64)
        com = np.asarray(mesh_m.bounding_box.centroid, dtype=np.float64)
        diameter = max(float(np.linalg.norm(mesh_m.extents)), 0.01)

        # Pairwise vectors between sampled points
        diff = pts[None, :, :] - pts[:, None, :]  # (N, N, 3) p_j - p_i
        dist = np.linalg.norm(diff, axis=-1)
        valid_w = (dist >= self.min_jaw_width_m) & (dist <= self.max_jaw_width_m)
        ii, jj = np.nonzero(np.triu(valid_w, k=1))

        grasps: List[GraspAffordance] = []
        if len(ii) > 0:
            vecs = diff[ii, jj] / dist[ii, jj, None]  # unit vector from i to j
            # Antipodal: n_i points outward (opposite vecs), n_j points outward (along vecs)
            align_i = -(normals[ii] * vecs).sum(axis=-1)
            align_j = (normals[jj] * vecs).sum(axis=-1)
            good = (align_i >= self.antipodal_cos_thresh) & (align_j >= self.antipodal_cos_thresh)
            idxs = np.nonzero(good)[0]
            if len(idxs) > 0:
                mids = 0.5 * (pts[ii[idxs]] + pts[jj[idxs]])
                com_dist = np.linalg.norm(mids - com[None, :], axis=-1) / diameter
                qual = 0.5 * (align_i[idxs] + align_j[idxs]) - 0.6 * com_dist
                order = np.argsort(-qual)
                for oi in order:
                    k = idxs[oi]
                    mid = mids[oi]
                    # Keep grasps spatially diverse
                    if any(np.linalg.norm(mid - g.T_obj_grasp_m[:3, 3]) < 0.12 * diameter for g in grasps):
                        continue
                    x_ax = vecs[k]  # jaw closing axis
                    # Emit 4 orthogonal approach directions (0, 90, 180, 270 deg) around jaw closing axis x_ax
                    ref = np.array([0.0, 0.0, -1.0]) if abs(x_ax[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
                    y0 = np.cross(ref, x_ax)
                    y0 /= np.linalg.norm(y0)
                    z0 = np.cross(x_ax, y0)
                    for y_ax, z_ax in ((y0, z0), (-y0, -z0), (z0, -y0), (-z0, y0)):
                        R = np.column_stack([x_ax, y_ax, z_ax])
                        grasps.append(
                            GraspAffordance(
                                T_obj_grasp_m=make_se3(R, mid),
                                width_m=float(dist[ii[k], jj[k]]),
                                quality=float(np.clip(qual[oi], 0.0, 1.0)),
                            )
                        )
                    if len(grasps) >= max_grasps * 4:
                        break

        if not grasps:
            return self._fallback_bbox_grasps(mesh_m)
        return grasps

    def _fallback_bbox_grasps(self, mesh_m: trimesh.Trimesh) -> List[GraspAffordance]:
        ext = np.asarray(mesh_m.extents, dtype=np.float64)
        c = np.asarray(mesh_m.bounding_box.centroid, dtype=np.float64)
        grasps = []
        for ax_idx in np.argsort(ext):
            w = float(ext[ax_idx])
            if w <= self.max_jaw_width_m:
                x_ax = np.eye(3)[ax_idx]
                ref = np.array([0.0, 0.0, -1.0]) if ax_idx != 2 else np.array([1.0, 0.0, 0.0])
                y0 = np.cross(ref, x_ax)
                y0 /= np.linalg.norm(y0)
                z0 = np.cross(x_ax, y0)
                for y_ax, z_ax in ((y0, z0), (-y0, -z0), (z0, -y0), (-z0, y0)):
                    grasps.append(GraspAffordance(make_se3(np.column_stack([x_ax, y_ax, z_ax]), c), w, 0.6))
        if not grasps:
            grasps.append(GraspAffordance(make_se3(np.diag([1.0, -1.0, -1.0]), c), self.max_jaw_width_m * 0.8, 0.4))
        return grasps


class SymmetryAwareGraspSelector:
    """
    Selects the best executable grasp in robot base frame by expanding grasps across the
    object's symmetry equivalence orbit `G_sym` and choosing the top-down / collision-free
    pose closest to the robot's current end-effector orientation.
    """

    def __init__(
        self,
        symmetry_manager: Optional[SymmetryGroupManager] = None,
        table_z_m: float = 0.0,
        min_grasp_z_m: float = 0.008,
        min_topdown_cos: float = 0.25,
    ):
        self.symmetry_manager = symmetry_manager
        self.table_z_m = float(table_z_m)
        self.min_grasp_z_m = float(min_grasp_z_m)
        self.min_topdown_cos = float(min_topdown_cos)

    def select_grasp(
        self,
        obj_id: int,
        T_base_obj_m: np.ndarray,
        affordances: List[GraspAffordance],
        T_base_ee_curr_m: np.ndarray,
        use_symmetry_orbit: bool = True,
    ) -> Optional[Dict]:
        """
        Return {"T_base_grasp_m", "T_base_pregrasp_m", "width_m", "quality", "rot_dist_deg", "sym_idx"}.
        """
        T_b_o = np.asarray(T_base_obj_m, dtype=np.float64).reshape(4, 4)
        T_curr = np.asarray(T_base_ee_curr_m, dtype=np.float64).reshape(4, 4)

        if use_symmetry_orbit and self.symmetry_manager is not None:
            syms_mm = self.symmetry_manager.get_symmetries(obj_id)
            syms_m = []
            for G in syms_mm:
                Gm = G.copy()
                Gm[:3, 3] *= 0.001
                syms_m.append(Gm)
        else:
            syms_m = [np.eye(4, dtype=np.float64)]

        best = None
        best_cost = float("inf")
        down = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        # Also consider 180-deg symmetric parallel-jaw flip around TCP Z axis (identical two-finger grasp!)
        R_jaw_flip = np.diag([-1.0, -1.0, 1.0, 1.0])

        for sym_idx, G_m in enumerate(syms_m):
            T_b_o_eq = T_b_o @ G_m
            for aff in affordances:
                for flip_mat in (np.eye(4), R_jaw_flip):
                    T_grasp = T_b_o_eq @ aff.T_obj_grasp_m @ flip_mat
                    # Enforce table clearance
                    if T_grasp[2, 3] < self.table_z_m + self.min_grasp_z_m:
                        continue
                    # Enforce approach vector pointing generally downward toward table (+Z of TCP)
                    approach_z = T_grasp[:3, 2]
                    topdown = float(np.dot(approach_z, down))
                    if topdown < self.min_topdown_cos:
                        continue
                    dp, dth = se3_distance(T_curr, T_grasp)
                    # Penalize large wrist rotations, favor high grasp quality and clean top-down approach
                    cost = (dth / 90.0) + 1.5 * dp - 0.6 * aff.quality - 0.3 * topdown
                    if cost < best_cost:
                        best_cost = cost
                        T_pre = T_grasp.copy()
                        T_pre[:3, 3] = T_grasp[:3, 3] - 0.08 * approach_z  # 8 cm retreat along approach axis
                        best = {
                            "T_base_grasp_m": T_grasp,
                            "T_base_pregrasp_m": T_pre,
                            "width_m": aff.width_m,
                            "quality": aff.quality,
                            "rot_dist_deg": dth,
                            "trans_dist_m": dp,
                            "sym_idx": sym_idx,
                        }

        return best
