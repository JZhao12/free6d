"""
Direction D (Part 1): Training-Free 6D Pose Uncertainty Quantification.

Constructs a calibrated scalar uncertainty `U(T) in [0, 1]` and root-cause classification
purely from frozen SAM 2 + DINOv3 + PnP internal statistics — zero neural training required:
1. `u_entropy`: normalized entropy of top-K template/roll similarity scores (catches view/symmetry ambiguity).
2. `u_inlier`: inlier count & fallback indicator (catches weak matches / severe occlusion).
3. `u_fm_sil`: featuremetric (`1 - fm`) and silhouette (`1 - sil_iou`) alignment residual.
4. `u_hyp_spread`: geodesic rotation dispersion across top competing PnP hypotheses (modulo symmetry).
"""
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from src.next.symmetry import SymmetryGroupManager, rotation_angle_deg


@dataclass
class UncertaintyReport:
    total_u: float
    needs_nbv: bool
    dominant_cause: str  # "OK", "OCCLUSION", "SYMMETRY_AMBIGUITY", "LOW_INLIERS", "SPECULAR_GLARE"
    components: Dict[str, float]


class TrainingFreePoseUncertainty:
    """
    Training-free uncertainty estimator for gating Eye-in-Hand active NBV motion:
    "Confident -> grasp immediately (0 extra moves); Uncertain -> move 1-2 NBV steps."
    """

    def __init__(
        self,
        nbv_threshold: float = 0.42,
        symmetry_manager: Optional[SymmetryGroupManager] = None,
        min_confident_inliers: int = 24,
        entropy_temp: float = 0.15,
        specular_thresh: float = 0.08,
    ):
        self.nbv_threshold = float(nbv_threshold)
        self.symmetry_manager = symmetry_manager
        self.min_confident_inliers = int(min_confident_inliers)
        self.entropy_temp = float(entropy_temp)
        self.specular_thresh = float(specular_thresh)

    def evaluate(
        self,
        pose_result: Dict,
        specular_frac: float = 0.0,
    ) -> UncertaintyReport:
        """
        Evaluate uncertainty of a single-frame pose dict (ideally produced with
        `return_diagnostics=True` from `BatchedPoseEstimator`).
        """
        obj_id = int(pose_result["obj_id"])
        n_inliers = int(pose_result.get("n_inliers", 0))
        fallback = bool(pose_result.get("fallback", False))
        fm = pose_result.get("fm_score", None)
        sil_iou = pose_result.get("sil_iou", None)

        # 1. Inlier sufficiency uncertainty
        if fallback:
            u_inlier = 1.0
        else:
            u_inlier = float(np.clip(1.0 - (n_inliers / float(self.min_confident_inliers)), 0.0, 1.0))

        # 2. Featuremetric + silhouette residual uncertainty
        fm_val = float(fm) if fm is not None else float(np.clip(pose_result.get("sim", 0.0) / 120.0, 0.0, 1.0))
        u_fm = float(np.clip(1.0 - (fm_val / 0.72), 0.0, 1.0))
        if sil_iou is not None:
            u_sil = float(np.clip(1.0 - (float(sil_iou) / 0.85), 0.0, 1.0))
            u_align = 0.5 * u_fm + 0.5 * u_sil
        else:
            u_sil = u_fm
            u_align = u_fm

        # 3. Hypothesis rotation dispersion (modulo symmetry when available)
        cands = pose_result.get("cands", [])
        if len(cands) >= 2:
            R0 = np.asarray(cands[0]["R"], dtype=np.float64)
            angles = []
            for c in cands[1:]:
                Rc = np.asarray(c["R"], dtype=np.float64)
                if self.symmetry_manager is not None:
                    ang = self.symmetry_manager.sym_rot_err_deg(obj_id, R0, Rc)
                else:
                    ang = rotation_angle_deg(R0, Rc)
                angles.append(ang)
            max_spread = float(max(angles))
            # Ambiguity is high when top-2 hypotheses disagree by > 30 deg AND have similar inlier support
            inl0 = max(1, int(cands[0].get("n_inliers", 1)))
            inl1 = int(cands[1].get("n_inliers", 0))
            support_ratio = min(1.0, inl1 / float(inl0))
            u_hyp = float(np.clip((max_spread / 90.0) * support_ratio, 0.0, 1.0))
        else:
            u_hyp = 0.0

        # 4. Template score entropy (on top-10 candidate scores)
        all_scores = pose_result.get("all_scores", None)
        if all_scores is not None:
            flat = np.asarray(all_scores, dtype=np.float64).reshape(-1)
            flat = flat[np.isfinite(flat)]
            if len(flat) >= 2:
                top_s = np.sort(flat)[-min(10, len(flat)) :]
                s_norm = (top_s - top_s.max()) / max(abs(top_s.max()) * self.entropy_temp, 1e-6)
                probs = np.exp(np.clip(s_norm, -30.0, 0.0))
                probs /= probs.sum()
                ent = -float((probs * np.log(probs + 1e-12)).sum())
                u_entropy = float(np.clip(ent / np.log(len(top_s)), 0.0, 1.0))
            else:
                u_entropy = 0.5
        else:
            u_entropy = 0.5 * u_hyp

        # 5. Specular glare factor
        u_spec = float(np.clip(specular_frac / max(self.specular_thresh * 2.0, 1e-6), 0.0, 1.0))

        # Weighted fusion
        total_u = float(
            np.clip(
                0.35 * u_inlier + 0.30 * u_align + 0.20 * u_hyp + 0.15 * u_entropy,
                0.0,
                1.0,
            )
        )
        # Boost uncertainty if severe specular glare is present alongside alignment drop
        if specular_frac >= self.specular_thresh:
            total_u = float(np.clip(max(total_u, 0.6 * total_u + 0.4 * u_spec), 0.0, 1.0))

        needs_nbv = total_u >= self.nbv_threshold
        if not needs_nbv:
            cause = "OK"
        elif specular_frac >= self.specular_thresh and u_spec >= max(u_hyp, u_inlier):
            cause = "SPECULAR_GLARE"
        elif u_hyp >= 0.35 and u_hyp >= u_inlier * 0.8:
            cause = "SYMMETRY_AMBIGUITY"
        elif u_sil >= 0.45 or pose_result.get("q_valid_frac", 1.0) < 0.22:
            cause = "OCCLUSION"
        else:
            cause = "LOW_INLIERS"

        return UncertaintyReport(
            total_u=total_u,
            needs_nbv=needs_nbv,
            dominant_cause=cause,
            components={
                "u_inlier": u_inlier,
                "u_fm": u_fm,
                "u_sil": u_sil,
                "u_hyp": u_hyp,
                "u_entropy": u_entropy,
                "u_spec": u_spec,
            },
        )
