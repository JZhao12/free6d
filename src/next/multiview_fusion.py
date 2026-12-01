"""
Direction D (Part 2): Multi-View Pose-Graph Joint Weighted EPnP-LM Fusion.

Given K >= 2 camera observations with known relative camera poses `T_camk_from_cam0`
(directly from Eye-in-Hand robot forward kinematics `inv(T_base_camk) @ T_base_cam0`, or
from BOP `scene_camera.json` `cam_R_w2c / cam_t_w2c`):
1. Maps all per-view pose hypotheses into the reference camera frame `cam0`.
2. Evaluates multi-view geometric consensus across all K views to select the best initial seed
   (filtering out occluded/ambiguous single-view outliers!).
3. Collects 2D-3D correspondences across all K views (optionally refined against the consensus
   seed via single-pass render-and-match!) and solves ONE joint robust Levenberg-Marquardt
   (`soft_l1` loss) pose optimization over `SE(3)` simultaneously minimizing multi-view
   reprojection error across all cameras.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from src.pose.estimator import _pose_matrix


def invert_se3(T: np.ndarray) -> np.ndarray:
    """Exact inverse of a 4x4 SE(3) rigid transform matrix."""
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -(R.T @ t)
    return inv


def relative_camera_transform(T_w2c_0: np.ndarray, T_w2c_k: np.ndarray) -> np.ndarray:
    """
    Given world-to-camera transforms `T_w2c_0` and `T_w2c_k` (t in mm), return
    `T_camk_from_cam0 = T_w2c_k @ inv(T_w2c_0)` such that `X_camk = T_camk_from_cam0 @ X_cam0`.
    """
    return np.asarray(T_w2c_k, dtype=np.float64) @ invert_se3(T_w2c_0)


def relative_camera_from_fk(T_base_cam0_m: np.ndarray, T_base_camk_m: np.ndarray) -> np.ndarray:
    """
    Convert Eye-in-Hand robot FK camera poses in base frame (meters) to OpenCV relative
    transform `T_camk_from_cam0` with translation in mm.
    """
    T0 = np.asarray(T_base_cam0_m, dtype=np.float64).copy()
    Tk = np.asarray(T_base_camk_m, dtype=np.float64).copy()
    T_rel = invert_se3(Tk) @ T0
    T_rel[:3, 3] *= 1000.0
    return T_rel


@dataclass
class ViewObservation:
    """Single-view observation fed into `MultiViewPoseGraphFuser`."""

    K: np.ndarray  # (3, 3) full-image intrinsics
    T_camk_from_cam0: np.ndarray  # (4, 4) mm, identity for reference view 0
    pose_R: np.ndarray  # (3, 3) single-view estimate R_m2ck
    pose_t: np.ndarray  # (3,) mm single-view estimate t_m2ck
    pts3d: Optional[np.ndarray] = None  # (M, 3) mm in object model frame
    pts2d: Optional[np.ndarray] = None  # (M, 2) pixels in full image frame
    weights: Optional[np.ndarray] = None  # (M,) correspondence weights
    mask: Optional[np.ndarray] = None  # (H, W) bool object mask
    confidence: float = 1.0  # view-level confidence (e.g. 1 - uncertainty)


def _project_points(pts3d: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    xc = pts3d @ R.T + t[None, :]
    z = np.maximum(xc[:, 2], 1e-3)
    u = K[0, 0] * xc[:, 0] / z + K[0, 2]
    v = K[1, 1] * xc[:, 1] / z + K[1, 2]
    return np.stack([u, v], axis=-1), xc[:, 2]


def _consensus_reproj_score(
    T_m2c0: np.ndarray,
    views: List[ViewObservation],
    reproj_sigma_px: float = 15.0,
) -> float:
    """Score a candidate object pose in cam0 across all views via truncated correspondence & mask agreement."""
    total_score = 0.0
    for vw in views:
        T_m2ck = vw.T_camk_from_cam0 @ T_m2c0
        Rk, tk = T_m2ck[:3, :3], T_m2ck[:3, 3]
        if tk[2] <= 10.0:
            continue
        if vw.pts3d is not None and vw.pts2d is not None and len(vw.pts3d) > 0:
            proj, z = _project_points(vw.pts3d, Rk, tk, vw.K)
            err = np.linalg.norm(proj - vw.pts2d, axis=-1)
            valid = z > 10.0
            w = vw.weights if vw.weights is not None else np.ones(len(err), dtype=np.float64)
            inlier_s = np.exp(-err / reproj_sigma_px) * valid.astype(np.float64)
            total_score += float(vw.confidence * (inlier_s * w).sum())
        elif vw.mask is not None:
            # Project object origin into mask as lightweight fallback
            H, W = vw.mask.shape[:2]
            p = vw.K @ tk
            u, v = int(round(p[0] / p[2])), int(round(p[1] / p[2]))
            if 0 <= u < W and 0 <= v < H and vw.mask[v, u]:
                total_score += float(vw.confidence)
    return total_score


class MultiViewPoseGraphFuser:
    """
    Training-free multi-view SE(3) pose-graph optimizer fusing correspondences and pose
    hypotheses across K Eye-in-Hand / multi-camera views.
    """

    def __init__(
        self,
        reproj_loss_scale_px: float = 8.0,
        max_nfev: int = 80,
        consensus_sigma_px: float = 15.0,
    ):
        self.reproj_loss_scale_px = float(reproj_loss_scale_px)
        self.max_nfev = int(max_nfev)
        self.consensus_sigma_px = float(consensus_sigma_px)

    def fuse(
        self,
        views: List[ViewObservation],
        extra_seed_poses_cam0: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        renderer=None,
        obj_id: Optional[int] = None,
    ) -> Dict:
        """
        Fuse K `ViewObservation` objects into a single refined pose `(R, t)` in `cam0` frame (mm).
        """
        if not views:
            raise ValueError("views must be non-empty")
        if len(views) == 1:
            return {
                "R": np.asarray(views[0].pose_R, dtype=np.float64),
                "t": np.asarray(views[0].pose_t, dtype=np.float64),
                "n_views": 1,
                "n_corresp": 0 if views[0].pts3d is None else len(views[0].pts3d),
                "seed_view_idx": 0,
                "mean_reproj_px": None,
                "optimized": False,
            }

        # Step 1: Collect candidate seeds in cam0 from every view's single-view estimate
        seeds: List[Tuple[int, np.ndarray]] = []
        for idx, vw in enumerate(views):
            T_m2ck = _pose_matrix(vw.pose_R, vw.pose_t)
            T_m2c0 = invert_se3(vw.T_camk_from_cam0) @ T_m2ck
            if T_m2c0[2, 3] > 10.0:
                seeds.append((idx, T_m2c0))
        if extra_seed_poses_cam0:
            for R_s, t_s in extra_seed_poses_cam0:
                seeds.append((-1, _pose_matrix(R_s, t_s)))

        if not seeds:
            T0 = _pose_matrix(views[0].pose_R, views[0].pose_t)
            return {
                "R": T0[:3, :3],
                "t": T0[:3, 3],
                "n_views": len(views),
                "n_corresp": 0,
                "seed_view_idx": 0,
                "mean_reproj_px": None,
                "optimized": False,
            }

        # Step 2: Score every seed across ALL views (using correspondences + optional rendered multi-view silhouette IoU)
        best_seed_idx, best_T = seeds[0]
        best_score = float("-inf")
        for idx, T_cand in seeds:
            sc = _consensus_reproj_score(T_cand, views, reproj_sigma_px=self.consensus_sigma_px)
            if renderer is not None and obj_id is not None:
                sil_sum = 0.0
                for vw in views:
                    if vw.mask is None:
                        continue
                    T_ck = vw.T_camk_from_cam0 @ T_cand
                    if T_ck[2, 3] <= 10.0:
                        continue
                    H, W = vw.mask.shape[:2]
                    # Downsample 2x for fast multi-view silhouette verification
                    Hs, Ws = max(64, H // 2), max(64, W // 2)
                    Ks = vw.K.copy()
                    Ks[0, :] *= Ws / float(W)
                    Ks[1, :] *= Hs / float(H)
                    _, d = renderer.render(int(obj_id), T_ck, Ks, (Hs, Ws))
                    r_m = d > 0
                    q_m = cv2.resize(vw.mask.astype(np.uint8), (Ws, Hs), interpolation=cv2.INTER_NEAREST) > 0
                    inter = float((r_m & q_m).sum())
                    union = float((r_m | q_m).sum())
                    sil_sum += vw.confidence * (inter / max(union, 1.0))
                sc += 50.0 * sil_sum
            if sc > best_score:
                best_score = sc
                best_seed_idx = idx
                best_T = T_cand

        # Step 3: Aggregate all 2D-3D correspondences across views
        all_3d, all_2d, all_K, all_Trel, all_w = [], [], [], [], []
        for vw in views:
            if vw.pts3d is None or vw.pts2d is None or len(vw.pts3d) == 0:
                continue
            p3 = np.asarray(vw.pts3d, dtype=np.float64).reshape(-1, 3)
            p2 = np.asarray(vw.pts2d, dtype=np.float64).reshape(-1, 2)
            w = (
                np.asarray(vw.weights, dtype=np.float64).reshape(-1)
                if vw.weights is not None
                else np.ones(len(p3), dtype=np.float64)
            )
            w = np.sqrt(np.clip(w * float(vw.confidence), 1e-4, 1e3))
            all_3d.append(p3)
            all_2d.append(p2)
            all_K.append(vw.K)
            all_Trel.append(vw.T_camk_from_cam0)
            all_w.append(w)

        total_corresp = sum(len(x) for x in all_3d)
        if total_corresp < 6:
            return {
                "R": best_T[:3, :3],
                "t": best_T[:3, 3],
                "n_views": len(views),
                "n_corresp": int(total_corresp),
                "seed_view_idx": int(best_seed_idx),
                "mean_reproj_px": None,
                "optimized": False,
            }

        # Step 4: Joint Multi-View Robust Nonlinear Least Squares (Levenberg-Marquardt / TRF + soft_l1)
        rvec0 = cv2.Rodrigues(best_T[:3, :3])[0].reshape(3)
        tvec0 = best_T[:3, 3].reshape(3)
        x0 = np.concatenate([rvec0, tvec0])

        def residuals(x):
            R0 = cv2.Rodrigues(x[:3].reshape(3, 1))[0]
            t0 = x[3:6]
            T0 = _pose_matrix(R0, t0)
            res_list = []
            for p3, p2, K_k, T_rel, w in zip(all_3d, all_2d, all_K, all_Trel, all_w):
                Tk = T_rel @ T0
                proj, z = _project_points(p3, Tk[:3, :3], Tk[:3, 3], K_k)
                diff = (proj - p2) * w[:, None]
                # Penalize behind-camera points smoothly
                behind = z < 10.0
                if behind.any():
                    diff[behind] += 200.0
                res_list.append(diff.reshape(-1))
            return np.concatenate(res_list, axis=0)

        opt = least_squares(
            residuals,
            x0,
            method="trf",
            loss="soft_l1",
            f_scale=self.reproj_loss_scale_px,
            max_nfev=self.max_nfev,
        )
        R_opt = cv2.Rodrigues(opt.x[:3].reshape(3, 1))[0]
        t_opt = opt.x[3:6].astype(np.float64)
        if not (np.isfinite(R_opt).all() and np.isfinite(t_opt).all()) or t_opt[2] <= 10.0:
            R_opt, t_opt = best_T[:3, :3], best_T[:3, 3]
            optimized = False
        else:
            optimized = True

        # Compute final mean reprojection error across all correspondences
        T_final = _pose_matrix(R_opt, t_opt)
        errs = []
        for p3, p2, K_k, T_rel in zip(all_3d, all_2d, all_K, all_Trel):
            Tk = T_rel @ T_final
            proj, _ = _project_points(p3, Tk[:3, :3], Tk[:3, 3], K_k)
            errs.append(np.linalg.norm(proj - p2, axis=-1))
        mean_err = float(np.median(np.concatenate(errs))) if errs else None

        return {
            "R": R_opt,
            "t": t_opt,
            "n_views": len(views),
            "n_corresp": int(total_corresp),
            "seed_view_idx": int(best_seed_idx),
            "mean_reproj_px": mean_err,
            "optimized": optimized,
        }
