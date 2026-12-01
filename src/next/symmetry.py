"""
Direction B (Part 1): Symmetry-Group Equivalence Modeling, Quotient-Space View Clustering,
Automatic CAD Symmetry Discovery, and Symmetry-Breaking Verification.

Addresses Phase 2 diagnostic findings:
1. Symmetric objects suffer from mode collapse in `topk=5` / `n_hyp=3` when equivalent views
   crowd out alternative geometric interpretations (`tless ALL CROTF=20.1%`, `icbin 44.1%`).
2. Custom CAD models (3D-printed flanges, pipes) lack BOP `models_info.json` symmetry annotations,
   requiring automatic PCA + surface-distance symmetry discovery directly from the mesh.
3. Downstream robotic grasp planning needs the full symmetry equivalence orbit
   `{T_cam_obj @ G_i}` to pick the minimum-joint-motion collision-free grasp.
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree


def rotation_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """Geodesic angle in degrees between two SO(3) rotation matrices."""
    cos = (float(np.trace(R1 @ R2.T)) - 1.0) * 0.5
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _rot_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = axis / n
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle_rad) * kx + (1.0 - math.cos(angle_rad)) * (kx @ kx)


def symmetries_from_bop_info(model_info: Optional[Dict], disc_steps: int = 12) -> List[np.ndarray]:
    """
    Build a finite list of 4x4 symmetry transformations (model frame, mm) from a BOP
    `models_info` entry. Always includes identity first.
    """
    syms = [np.eye(4, dtype=np.float64)]
    if not model_info:
        return syms

    for s in model_info.get("symmetries_discrete", []):
        M = np.asarray(s, dtype=np.float64).reshape(4, 4)
        syms.append(M)

    for s in model_info.get("symmetries_continuous", []):
        axis = np.asarray(s["axis"], dtype=np.float64).reshape(3)
        offset = np.asarray(s.get("offset", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        base_syms = list(syms)
        for k in range(1, disc_steps):
            ang = 2.0 * math.pi * k / disc_steps
            R = _rot_axis_angle(axis, ang)
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R
            T[:3, 3] = offset - R @ offset
            for B in base_syms:
                syms.append(T @ B)

    # Deduplicate near-identical symmetry matrices
    unique: List[np.ndarray] = []
    for M in syms:
        is_dup = False
        for U in unique:
            if rotation_angle_deg(M[:3, :3], U[:3, :3]) < 3.0 and np.linalg.norm(M[:3, 3] - U[:3, 3]) < 1.0:
                is_dup = True
                break
        if not is_dup:
            unique.append(M)
    return unique


def discover_cad_symmetries(
    mesh_vertices_mm: np.ndarray,
    tol_ratio: float = 0.025,
    n_sample: int = 1200,
    continuous_steps: int = 12,
) -> Dict:
    """
    Automatically discover discrete and continuous rotational symmetries directly from a CAD
    mesh's vertices (mm), for custom 3D-printed or industrial parts without BOP metadata.

    Tests candidate rotations around the 3 PCA principal axes (2-fold, 3-fold, 4-fold, 6-fold,
    and continuous 12-fold) by measuring mean symmetric Chamfer distance relative to object diameter.
    """
    pts = np.asarray(mesh_vertices_mm, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 16:
        return {"transforms": [np.eye(4, dtype=np.float64)], "is_symmetric": False, "is_continuous": False, "axes": []}

    centroid = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    centered = pts - centroid
    diameter = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    if diameter < 1e-6:
        return {"transforms": [np.eye(4, dtype=np.float64)], "is_symmetric": False, "is_continuous": False, "axes": []}

    if len(centered) > n_sample:
        idx = np.linspace(0, len(centered) - 1, n_sample, dtype=int)
        sample = centered[idx]
    else:
        sample = centered

    # Principal axes via covariance SVD
    cov = sample.T @ sample / len(sample)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axes = [eigvecs[:, i] for i in range(3)]
    tree = cKDTree(sample)
    tol_mm = tol_ratio * diameter

    def _is_sym_rot(R: np.ndarray) -> Tuple[bool, float]:
        rot_pts = sample @ R.T
        dists, _ = tree.query(rot_pts, k=1)
        p90 = float(np.percentile(dists, 90))
        mean_d = float(dists.mean())
        return (mean_d <= tol_mm and p90 <= 2.0 * tol_mm), mean_d

    transforms = [np.eye(4, dtype=np.float64)]
    continuous_axes = []
    discovered_orders = []

    for ax in axes:
        # Check continuous symmetry first (small angle 30 deg & 15 deg)
        ok_30, _ = _is_sym_rot(_rot_axis_angle(ax, math.radians(30.0)))
        ok_15, _ = _is_sym_rot(_rot_axis_angle(ax, math.radians(15.0)))
        if ok_30 and ok_15:
            continuous_axes.append(ax.tolist())
            for k in range(1, continuous_steps):
                R = _rot_axis_angle(ax, 2.0 * math.pi * k / continuous_steps)
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = R
                T[:3, 3] = centroid - R @ centroid
                transforms.append(T)
            continue

        # Check discrete fold orders (6, 4, 3, 2)
        for order in (6, 4, 3, 2):
            R_step = _rot_axis_angle(ax, 2.0 * math.pi / order)
            ok, _ = _is_sym_rot(R_step)
            if ok:
                discovered_orders.append((order, ax.tolist()))
                for k in range(1, order):
                    R = _rot_axis_angle(ax, 2.0 * math.pi * k / order)
                    T = np.eye(4, dtype=np.float64)
                    T[:3, :3] = R
                    T[:3, 3] = centroid - R @ centroid
                    transforms.append(T)
                break

    # Deduplicate
    unique: List[np.ndarray] = []
    for M in transforms:
        if all(rotation_angle_deg(M[:3, :3], U[:3, :3]) >= 5.0 for U in unique):
            unique.append(M)

    return {
        "transforms": unique,
        "is_symmetric": len(unique) > 1,
        "is_continuous": len(continuous_axes) > 0,
        "continuous_axes": continuous_axes,
        "discrete_orders": discovered_orders,
        "diameter_mm": diameter,
    }


class SymmetryGroupManager:
    """
    Manages per-object symmetry groups and provides:
    1. Symmetry-aware geodesic distance `sym_rot_err_deg(obj_id, R1, R2)`.
    2. Symmetry-quotient diverse pair selection (`select_diverse_pairs`) so near-equivalent
       views do not crowd out alternative hypotheses in `topk`.
    3. Symmetry-diverse hypothesis selection (`select_diverse_hypotheses`) for multi-hypothesis
       render-and-compare refinement.
    4. Symmetry orbit generation (`pose_orbit`) for downstream robot grasp planning.
    """

    def __init__(
        self,
        models_info: Optional[Dict[int, Dict]] = None,
        disc_steps: int = 12,
        pair_cluster_deg: float = 18.0,
        hyp_cluster_deg: float = 25.0,
    ):
        self.models_info = models_info or {}
        self.disc_steps = int(disc_steps)
        self.pair_cluster_deg = float(pair_cluster_deg)
        self.hyp_cluster_deg = float(hyp_cluster_deg)
        self._syms: Dict[int, List[np.ndarray]] = {}
        self._sym_R_stack: Dict[int, np.ndarray] = {}

    def register_from_mesh(self, obj_id: int, vertices_mm: np.ndarray, tol_ratio: float = 0.025) -> Dict:
        info = discover_cad_symmetries(vertices_mm, tol_ratio=tol_ratio, continuous_steps=self.disc_steps)
        self._syms[int(obj_id)] = info["transforms"]
        self._sym_R_stack[int(obj_id)] = np.stack([T[:3, :3] for T in info["transforms"]], axis=0)
        return info

    def get_symmetries(self, obj_id: int) -> List[np.ndarray]:
        oid = int(obj_id)
        if oid not in self._syms:
            syms = symmetries_from_bop_info(self.models_info.get(oid), disc_steps=self.disc_steps)
            self._syms[oid] = syms
            self._sym_R_stack[oid] = np.stack([T[:3, :3] for T in syms], axis=0)
        return self._syms[oid]

    def is_symmetric(self, obj_id: int) -> bool:
        return len(self.get_symmetries(obj_id)) > 1

    def sym_rot_err_deg(self, obj_id: int, R1: np.ndarray, R2: np.ndarray) -> float:
        """Minimum geodesic angle (deg) between R1 and R2 @ G over all G in the object's symmetry group."""
        self.get_symmetries(obj_id)
        G = self._sym_R_stack[int(obj_id)]  # (S, 3, 3)
        # R_diff = R1^T @ (R2 @ G) = (R1^T @ R2) @ G
        R_rel = R1.T @ R2
        prod = np.einsum("ij,sjk->sik", R_rel, G)
        traces = prod[:, 0, 0] + prod[:, 1, 1] + prod[:, 2, 2]
        cos = np.clip((traces - 1.0) * 0.5, -1.0, 1.0)
        return float(np.degrees(np.arccos(cos)).min())

    def pose_orbit(self, obj_id: int, R: np.ndarray, t: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return all symmetry-equivalent 6D poses `(R @ G_R, R @ G_t + t)` in camera frame (mm)."""
        orbit = []
        for G in self.get_symmetries(obj_id):
            R_eq = R @ G[:3, :3]
            t_eq = R @ G[:3, 3] + t
            orbit.append((R_eq, t_eq))
        return orbit

    def select_diverse_pairs(
        self,
        obj_id: int,
        scores: torch.Tensor,
        template_poses: torch.Tensor,
        topk: int = 5,
        keep_top_raw: int = 2,
    ) -> List[Tuple[int, int]]:
        """
        Select `topk` `(ki, ti)` pairs balancing top score and symmetry-quotient view diversity.
        Unconditionally preserves the top `keep_top_raw` raw `(ki, ti)` pairs (so strong local
        PnP backups around the peak view are never discarded), then prefers pairs whose effective
        rotation is at least `pair_cluster_deg` away (modulo symmetry) from already selected pairs.
        """
        if int(topk) <= 0:
            return []
        nk, T = scores.shape
        flat_scores = scores.flatten()
        order = torch.argsort(flat_scores, descending=True).tolist()
        if not order:
            return []

        P = template_poses.detach().double().cpu().numpy()  # (T, 4, 4)
        # Precompute simple roll rotations (for nk in {1, 2, 4})
        step = 4 // nk
        Rz_list = [_rot_axis_angle(np.array([0.0, 0.0, 1.0]), k * step * 0.5 * math.pi) for k in range(nk)]

        selected: List[Tuple[int, int]] = []
        selected_R: List[np.ndarray] = []
        deferred: List[Tuple[int, int]] = []
        keep_raw = min(max(0, int(keep_top_raw)), int(topk))

        for flat_idx in order:
            val = float(flat_scores[flat_idx].item())
            if val <= float("-inf"):
                break
            ki, ti = divmod(flat_idx, T)
            R_eff = Rz_list[ki] @ P[ti, :3, :3]
            if len(selected) < keep_raw:
                selected.append((ki, ti))
                selected_R.append(R_eff)
                if len(selected) >= topk:
                    break
                continue
            is_distinct = all(
                self.sym_rot_err_deg(obj_id, R_eff, R_prev) >= self.pair_cluster_deg
                for R_prev in selected_R
            )
            if is_distinct:
                selected.append((ki, ti))
                selected_R.append(R_eff)
                if len(selected) >= topk:
                    break
            else:
                deferred.append((ki, ti))
            if len(selected) + len(deferred) >= max(topk * 4, 24) and len(selected) >= topk:
                break

        # Backfill with highest-scoring deferred pairs if distinct modes < topk
        for pair in deferred:
            if len(selected) >= topk:
                break
            selected.append(pair)
        return selected

    def select_diverse_hypotheses(
        self,
        obj_id: int,
        hyps: List[Dict],
        n_hyp: int = 3,
        min_inlier_ratio: float = 0.5,
    ) -> List[Dict]:
        """
        Given PnP hypotheses already sorted by `(n_inliers, sim)` descending, pick up to
        `n_hyp` hypotheses representing distinct quotient-space pose modes so render-and-compare
        does not waste its budget scoring near-identical symmetry clones. A distant mode only
        displaces higher-inlier modes if it has at least `min_inlier_ratio` of `hyps[0]["n_inliers"]`.
        """
        if int(n_hyp) <= 0:
            return []
        if len(hyps) <= 1 or n_hyp <= 1:
            return hyps[:n_hyp]
        selected = [hyps[0]]
        deferred = []
        top_inl = float(hyps[0].get("n_inliers", 0))
        min_inl_req = max(1, int(float(min_inlier_ratio) * top_inl))
        for h in hyps[1:]:
            if (
                float(h.get("n_inliers", 0)) >= min_inl_req
                and all(
                    self.sym_rot_err_deg(obj_id, h["R"], s["R"]) >= self.hyp_cluster_deg
                    for s in selected
                )
            ):
                selected.append(h)
                if len(selected) >= n_hyp:
                    break
            else:
                deferred.append(h)
        for h in deferred:
            if len(selected) >= n_hyp:
                break
            selected.append(h)
        return selected
