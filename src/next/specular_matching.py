"""
Direction C (Part 2): Highlight-Masked & Edge-Boosted Patch Matching + Geometry-Aware Stage-1 Re-Ranking.

Works jointly with `SpecularTemplateRenderer` to address:
1. Moving glare hotspots on specular/metallic parts (YCB-V metallic group, ITODD): downweights
   query patches with saturated/peak specular highlights and boosts high-gradient silhouette/edge
   patches where geometry remains invariant to illumination.
2. Textureless class confusion (T-LESS 76.5% Stage-1 misclassification, ITODD 97.9% background box):
   combines DINOv3 CLS cosine similarity with lightweight 2D silhouette shape/compactness and
   aspect-ratio descriptors for Stage-1 re-ranking & background rejection.
"""
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.next.specular_render import detect_specular_highlights
from src.pose.geometry import PATCH
from src.pose.matching import MAX_SIM_ENTRIES


def compute_mask_shape_descriptor(mask_np: np.ndarray) -> np.ndarray:
    """
    Compact 8-D rotation/scale-invariant 2D silhouette descriptor:
    [log_hu_0..5 (6), solidity (1), aspect_ratio_min_over_max (1)].
    Pure CPU, ~0.2 ms per mask, helps disambiguate textureless industrial parts & reject
    amorphous background blobs.
    """
    m = (np.asarray(mask_np) > 0).astype(np.uint8)
    area = float(m.sum())
    if area < 16:
        return np.zeros(8, dtype=np.float32)

    moments = cv2.moments(m)
    hu = cv2.HuMoments(moments).reshape(-1)[:6]
    log_hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    log_hu = np.clip(log_hu / 10.0, -1.0, 1.0)

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        hull_area = float(cv2.contourArea(cv2.convexHull(largest)))
        solidity = min(1.0, area / max(hull_area, 1.0))
        (_, _), (rw, rh), _ = cv2.minAreaRect(largest)
        lo, hi = min(rw, rh), max(rw, rh)
        aspect = float(lo / max(hi, 1e-3))
    else:
        solidity, aspect = 0.0, 0.0

    vec = np.concatenate([log_hu, np.array([solidity, aspect], dtype=np.float32)]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-6)


class SpecularRobustMatcher:
    """
    Computes per-patch trust weights combining specular highlight suppression and geometric edge
    emphasis, and executes weighted mutual-NN template matching compatible with `BatchedPoseEstimator`.
    """

    def __init__(
        self,
        specular_downweight: float = 0.65,
        edge_boost: float = 0.35,
        min_patch_weight: float = 0.15,
    ):
        self.specular_downweight = float(specular_downweight)
        self.edge_boost = float(edge_boost)
        self.min_patch_weight = float(min_patch_weight)

    def compute_patch_weights(self, rgb_u8_crop: torch.Tensor, mask_crop: torch.Tensor) -> torch.Tensor:
        """
        rgb_u8_crop: (S, S, 3) uint8 tensor (GPU or CPU).
        mask_crop: (S, S) bool tensor.
        Returns: (N,) float32 weights in [min_patch_weight, 1 + edge_boost] on `mask_crop.device`.
        """
        dev = mask_crop.device
        rgb_np = rgb_u8_crop.detach().cpu().numpy().astype(np.uint8)
        m_np = mask_crop.detach().cpu().numpy().astype(bool)

        hl = detect_specular_highlights(rgb_np, m_np)
        hl_prob = torch.from_numpy(hl["highlight_prob"]).to(dev)  # (S, S)

        gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        # Normalize gradient robustly inside mask
        if m_np.any():
            p95 = float(np.percentile(grad[m_np], 95)) + 1e-3
            grad_norm = np.clip(grad / p95, 0.0, 1.0)
        else:
            grad_norm = np.zeros_like(grad)
        grad_t = torch.from_numpy(grad_norm).to(dev)

        # Pool highlight probability and edge strength to 16x16 patches
        hl_patch = F.avg_pool2d(hl_prob[None, None], PATCH)[0, 0].reshape(-1)
        edge_patch = F.avg_pool2d(grad_t[None, None], PATCH)[0, 0].reshape(-1)

        weights = (1.0 - self.specular_downweight * hl_patch) * (1.0 + self.edge_boost * edge_patch)
        return weights.clamp(min=self.min_patch_weight)

    def match_templates_weighted(
        self,
        q_feats: torch.Tensor,
        t_feats: torch.Tensor,
        t_valid: torch.Tensor,
        q_weights: torch.Tensor,
        t_stability: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Weighted mutual nearest-neighbour matching against all templates.
        Matches the return dict schema of `src.pose.matching.match_templates` while weighting
        `score_sum` by query highlight/edge trust (and optional template lighting stability).
        """
        T, N, _ = t_feats.shape
        Nq = q_feats.shape[0]
        device = q_feats.device
        nn_qt = torch.zeros(T, Nq, dtype=torch.long, device=device)
        best_sim = torch.zeros(T, Nq, dtype=torch.float32, device=device)
        mutual = torch.zeros(T, Nq, dtype=torch.bool, device=device)
        w_q = q_weights.to(device).float()

        if Nq > 0 and N > 0 and T > 0:
            q = q_feats.float()
            chunk = max(1, int(MAX_SIM_ENTRIES // max(Nq * N, 1)))
            arange_q = torch.arange(Nq, device=device)[None]
            for s in range(0, T, chunk):
                e = min(T, s + chunk)
                sim = torch.einsum("qc,tnc->tqn", q, t_feats[s:e].float())
                if t_stability is not None:
                    sim = sim * (0.5 + 0.5 * t_stability[s:e, None, :].to(device).float())
                sim = sim.masked_fill(~t_valid[s:e, None, :], float("-inf"))
                best, nn = sim.max(dim=-1)  # (t, Nq)
                nn_tq = sim.argmax(dim=1)  # (t, N)
                is_mutual = nn_tq.gather(1, nn) == arange_q
                finite = best > float("-inf")
                nn_qt[s:e] = nn
                best_sim[s:e] = torch.where(finite, best, torch.zeros_like(best))
                mutual[s:e] = is_mutual & finite

        # Weight each mutual match by query patch trust so glare patches cannot hijack template ranking
        weighted_sim = best_sim * mutual.float() * w_q[None, :]
        score_sum = weighted_sim.sum(dim=1)
        count = mutual.sum(dim=1)
        return {
            "nn_qt": nn_qt,
            "best_sim": best_sim,
            "mutual": mutual,
            "score_sum": score_sum,
            "count": count,
        }


def rerank_stage1_with_shape(
    cls_scores: torch.Tensor,
    proposal_masks: torch.Tensor,
    ref_shape_descs: Optional[torch.Tensor] = None,
    shape_weight: float = 0.0,
    max_area_frac: float = 0.65,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Aggregate Stage-1 DINOv3 CLS scores `(N_prop, N_obj, N_tpl)` (optionally fused with 2D
    silhouette shape descriptors `(N_obj, N_tpl, 8)` when `shape_weight > 0`) and suppress
    full-frame background slabs (`area_frac > max_area_frac`).

    Returns `(fused_obj_scores (N_prop, N_obj), valid_prop_mask (N_prop,))`.
    """
    dev = cls_scores.device
    N_prop, N_obj, N_tpl = cls_scores.shape
    H, W = proposal_masks.shape[-2:]
    img_area = float(max(H * W, 1))
    use_shape = bool(float(shape_weight) > 0.0 and ref_shape_descs is not None)

    prop_shapes = []
    valid_props = []
    for i in range(N_prop):
        m_np = proposal_masks[i].detach().cpu().numpy().astype(bool)
        area = int(m_np.sum())
        frac = float(area) / img_area
        valid_props.append(bool(frac <= max_area_frac and area >= 32))
        if use_shape:
            prop_shapes.append(compute_mask_shape_descriptor(m_np))

    if use_shape:
        prop_shape_t = (
            torch.from_numpy(np.stack(prop_shapes, axis=0)).to(dev)
            if N_prop > 0
            else torch.zeros((0, 8), device=dev)
        )
        ref_s = ref_shape_descs.to(dev).float()
        # Cosine similarity in shape space, clipped to [0, 1]
        shape_sim = torch.einsum("pd,otd->pot", prop_shape_t, ref_s).clamp(0.0, 1.0)
        fused_per_tpl = (1.0 - float(shape_weight)) * cls_scores + float(shape_weight) * shape_sim
    else:
        fused_per_tpl = cls_scores

    k = min(5, N_tpl)
    fused_obj = torch.topk(fused_per_tpl, k=k, dim=-1)[0].mean(dim=-1)
    valid_mask = torch.tensor(valid_props, dtype=torch.bool, device=dev)
    fused_obj = torch.where(valid_mask[:, None], fused_obj, torch.zeros_like(fused_obj))
    return fused_obj, valid_mask
