"""
Direction A (Part 3): Batched Multi-Object / Multi-Hypothesis Render-and-Match Estimator
& Streaming Temporal Warm-Start Tracker.

Eliminates the dominant Stage-2 bottlenecks measured in Phase 2:
1. `_refine` invoked `DenseDINOv3.extract()` with `batch=1` 37-90 times per image (827-1978 ms,
   69-77% of refinement). Here all active `(object, hypothesis)` renders across the image are
   stacked into ONE batched GPU forward per iteration.
2. OpenCV `solvePnPRansac` releases the Python GIL, so PnP hypotheses across all objects/pairs
   execute in parallel via `ThreadPoolExecutor` with deterministic output ordering.
3. In streaming / closed-loop robotic execution, `estimate_streaming_frame` warm-starts directly
   from previous poses `T_{t-1}` with 1-step batched render-and-match (skipping 42-template coarse
   matching and 4-roll extraction), falling back to full coarse matching only on tracking loss.
4. Exposes clean hooks for Direction B (symmetry quotient selection + depth-silhouette decoupled
   acceptance/refinement) and Direction C (highlight masking + adaptive thin coverage).
"""
import collections
import contextlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.next.specular_render import should_trigger_query_specular
from src.pose.estimator import PoseConfig, _inplane_rotation, _np64, _pose_matrix, view_direction
from src.pose.geometry import (
    backproject_to_model,
    box_to_square_crop,
    crop_intrinsics,
    crop_resize,
    mask_to_box,
    normalize_rgb,
    patch_centers,
    patch_pool_centers,
    patch_pool_mask,
    patch_pool_xyz,
    rot90_points_back,
)
from src.pose.matching import match_templates, mutual_nn
from src.pose.pnp import pose_from_template, solve_pnp_ransac


@dataclass
class BatchedPoseConfig(PoseConfig):
    # Direction A speedups
    pnp_workers: int = 6
    batch_refine: bool = True
    # Streaming warm-start thresholds
    stream_refine_iters: int = 1
    stream_min_fm: float = 0.42
    stream_min_inliers: int = 8
    # Direction B hooks (disabled by default so pure Direction A can be ablated cleanly)
    use_symmetry_diversity: bool = False
    use_decoupled_refine: bool = False
    decoupled_sil_weight: float = 0.35
    decoupled_depth_lock: bool = True
    decoupled_use_rgbd: bool = False
    rgbd_depth_gate_mm: float = 35.0
    # Direction C hooks (disabled by default so pure Direction A / A+B can be ablated cleanly)
    use_specular_weights: bool = False
    specular_downweight: float = 0.25
    adaptive_thin_cover: bool = False
    min_thin_cover: float = 0.25


def _run_pnp_job(args):
    pts3d, pts2d, K_c, thr, iters = args
    return solve_pnp_ransac(pts3d, pts2d, K_c, thr, iters)


class BatchedPoseEstimator:
    """
    Batched & streaming 6D pose estimator that composes cleanly with Directions A, B, C, and D.
    """

    def __init__(
        self,
        extractor,
        bank,
        renderer,
        cfg: BatchedPoseConfig,
        device: str = "cuda",
        symmetry_manager=None,
        decoupled_refiner=None,
        specular_matcher=None,
        specular_bank=None,
        object_profiles: Optional[Dict[int, Dict]] = None,
    ):
        assert cfg.q_rolls in (1, 2, 4), f"q_rolls must be 1, 2 or 4, got {cfg.q_rolls}"
        self.extractor = extractor
        self.bank = bank
        self.renderer = renderer
        self.cfg = cfg
        self.device = device
        self.ks = [i * (4 // cfg.q_rolls) for i in range(cfg.q_rolls)]
        self.symmetry_manager = symmetry_manager
        self.decoupled_refiner = decoupled_refiner
        self.specular_matcher = specular_matcher
        self.specular_bank = specular_bank
        self.object_profiles = object_profiles
        self.timers = collections.defaultdict(float)
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(cfg.pnp_workers))) if cfg.pnp_workers > 1 else None

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    @contextlib.contextmanager
    def _timed(self, name: str):
        on_cuda = torch.device(self.device).type == "cuda"
        if on_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if on_cuda:
                torch.cuda.synchronize()
            self.timers[name] += time.perf_counter() - t0

    def _run_pnp_batch(self, jobs: List[Tuple]) -> List[Dict]:
        if not jobs:
            return []
        if self._pool is None or len(jobs) == 1:
            return [_run_pnp_job(j) for j in jobs]
        return list(self._pool.map(_run_pnp_job, jobs))

    def _effective_min_cover(self, m_c: torch.Tensor) -> float:
        if not self.cfg.adaptive_thin_cover:
            return self.cfg.q_min_cover
        fg_frac = float(m_c.float().mean().item())
        # Thin/slender objects (scissors, rings, pipes) occupy a tiny fraction of the square crop
        if fg_frac < 0.16:
            return min(self.cfg.q_min_cover, self.cfg.min_thin_cover)
        if fg_frac < 0.25:
            return min(self.cfg.q_min_cover, 0.35)
        return self.cfg.q_min_cover

    @torch.no_grad()
    def estimate_image(
        self,
        image: np.ndarray,
        K: np.ndarray,
        dets: List[Dict],
        depth_mm: Optional[np.ndarray] = None,
        return_diagnostics: bool = False,
    ) -> List[Optional[Dict]]:
        """
        Batched single-frame 6D pose estimation across all detections in `image`.
        `depth_mm`: optional (H, W) float32 depth map in mm (used only when `cfg.decoupled_use_rgbd=True`).
        """
        cfg, S, dev, ks = self.cfg, self.cfg.crop_size, self.device, self.ks
        K = np.asarray(K, dtype=np.float64)
        results: List[Optional[Dict]] = [None] * len(dets)
        queries = []
        q_imgs = []
        q_rgb_raw_crops = []

        with self._timed("prep"):
            img_raw_t = torch.from_numpy(np.ascontiguousarray(image)).to(dev)
            img = normalize_rgb(img_raw_t)
            depth_full_t = (
                torch.from_numpy(np.ascontiguousarray(depth_mm, dtype=np.float32)).to(dev)
                if (depth_mm is not None and cfg.decoupled_use_rgbd)
                else None
            )
            for i, det in enumerate(dets):
                mask = det["mask"]
                box = mask_to_box(mask)
                if box is None:
                    continue
                crop = box_to_square_crop(box, cfg.crop_pad)
                mask_t = torch.from_numpy(np.ascontiguousarray(mask)).to(dev)
                m_c = crop_resize(mask_t[None].float(), *crop, S)[0] > 0.5
                q_img = crop_resize(img, *crop, S) * m_c
                q_imgs.extend(torch.rot90(q_img, k, dims=(1, 2)) for k in ks)
                d_c = (
                    crop_resize(depth_full_t[None], *crop, S, mode="nearest")[0]
                    if depth_full_t is not None
                    else None
                )
                rgb_u8_c = None
                if cfg.use_specular_weights:
                    rgb_f = img_raw_t.permute(2, 0, 1).float()
                    rgb_u8_c = crop_resize(rgb_f, *crop, S).permute(1, 2, 0).clamp(0, 255).byte()
                queries.append((i, crop, m_c, crop_intrinsics(K, *crop, S), d_c, rgb_u8_c))

        if not queries:
            return results

        with self._timed("extract"):
            feats = self.extractor.extract(torch.stack(q_imgs))

        nk = len(ks)
        centers = patch_centers(S, dev)

        # Stage A: Coarse matching across all queries + gather all PnP jobs across the whole image
        per_q_state = []
        all_pnp_jobs = []
        pnp_job_meta = []  # (q_idx, ki, ti, n_matches, score_sum)

        for b, (i, crop, m_c, K_c, d_c, rgb_u8_c) in enumerate(queries):
            det = dets[i]
            obj_id = int(det["obj_id"])
            use_spec_q = False
            if cfg.use_specular_weights and self.specular_matcher is not None and rgb_u8_c is not None:
                if self.object_profiles is not None:
                    use_spec_q = should_trigger_query_specular(
                        rgb_u8_c.detach().cpu().numpy(),
                        m_c.detach().cpu().numpy(),
                        self.object_profiles.get(obj_id),
                    )
                else:
                    use_spec_q = True
            entry = (
                self.specular_bank.get(obj_id)
                if (use_spec_q and self.specular_bank is not None)
                else self.bank.get(obj_id)
            )
            feats_k = feats[b * nk : (b + 1) * nk]
            min_cov = self._effective_min_cover(m_c)

            q_valid, M, q_xy, q_weights = [], [], [], []
            for ki, k in enumerate(ks):
                with self._timed("prep"):
                    m_k = torch.rot90(m_c, k, dims=(0, 1))
                    q_valid.append(patch_pool_mask(m_k) >= min_cov)
                    q_xy.append(patch_pool_centers(m_k) if cfg.q_centroid else centers)
                    if use_spec_q:
                        rgb_k = torch.rot90(rgb_u8_c, k, dims=(0, 1))
                        q_weights.append(self.specular_matcher.compute_patch_weights(rgb_k, m_k))
                    else:
                        q_weights.append(None)
                with self._timed("match"):
                    if use_spec_q and q_weights[-1] is not None:
                        M.append(
                            self.specular_matcher.match_templates_weighted(
                                feats_k[ki][q_valid[ki]],
                                entry["feats"],
                                entry["valid"],
                                q_weights[ki][q_valid[ki]],
                                t_stability=entry.get("stability"),
                            )
                        )
                    else:
                        M.append(match_templates(feats_k[ki][q_valid[ki]], entry["feats"], entry["valid"]))

            scores = torch.stack([m["score_sum"] for m in M])  # (nk, T)
            T = scores.shape[1]
            t_star = None
            if cfg.oracle and "gt_R" in det and "gt_t" in det:
                c_gt = view_direction(
                    np.asarray(det["gt_R"], dtype=np.float64), np.asarray(det["gt_t"], dtype=np.float64)
                )
                P = _np64(entry["poses"])
                t_star = int(np.argmax(view_direction(P[:, :3, :3], P[:, :3, 3]) @ c_gt))
                allowed = torch.full_like(scores, float("-inf"))
                allowed[:, t_star] = scores[:, t_star]
                scores = allowed

            if cfg.use_symmetry_diversity and self.symmetry_manager is not None and t_star is None:
                pairs = self.symmetry_manager.select_diverse_pairs(obj_id, scores, entry["poses"], topk=cfg.topk)
            else:
                top = torch.topk(scores.flatten(), min(cfg.topk, scores.numel()))
                pairs = [
                    (idx // T, idx % T)
                    for val, idx in zip(top.values.tolist(), top.indices.tolist())
                    if val > float("-inf")
                ]

            for ki, ti in pairs:
                sel = M[ki]["mutual"][ti]
                n_matches = int(sel.sum())
                if n_matches < 4:
                    continue
                pts2d = _np64(rot90_points_back(q_xy[ki][q_valid[ki]][sel], ks[ki], S))
                pts3d = _np64(entry["xyz"][ti][M[ki]["nn_qt"][ti][sel]])
                all_pnp_jobs.append((pts3d, pts2d, K_c, cfg.pnp_thr, cfg.pnp_iters))
                pnp_job_meta.append((b, ki, ti, n_matches, float(M[ki]["score_sum"][ti])))

            per_q_state.append(
                {
                    "det_idx": i,
                    "det": det,
                    "obj_id": obj_id,
                    "crop": crop,
                    "m_c": m_c,
                    "K_c": K_c,
                    "d_c": d_c,
                    "rgb_u8_c": rgb_u8_c,
                    "feats_0": feats_k[0],
                    "q_valid_0": q_valid[0],
                    "q_xy_0": q_xy[0],
                    "q_weights_0": q_weights[0],
                    "use_spec": use_spec_q,
                    "M": M,
                    "scores": scores,
                    "t_star": t_star,
                    "entry": entry,
                    "hyps": [],
                }
            )

        # Stage B: Parallel CPU PnP across all queries & candidate pairs
        with self._timed("pnp"):
            pnp_outs = self._run_pnp_batch(all_pnp_jobs)
            for (b, ki, ti, n_matches, sim_sum), res in zip(pnp_job_meta, pnp_outs):
                if not res["ok"]:
                    continue
                per_q_state[b]["hyps"].append(
                    {
                        "R": res["R"],
                        "t": res["t"],
                        "template": ti,
                        "roll": ks[ki],
                        "n_matches": n_matches,
                        "n_inliers": len(res["inliers"]),
                        "sim": sim_sum,
                        "fallback": False,
                        "inliers": res["inliers"],
                    }
                )

        # Select candidate hypotheses per query (with fallback if needed)
        for st in per_q_state:
            hyps = st["hyps"]
            hyps.sort(key=lambda h: (h["n_inliers"], h["sim"]), reverse=True)
            if hyps and hyps[0]["n_inliers"] >= cfg.min_inliers:
                valid_hyps = [h for h in hyps if h["n_inliers"] >= cfg.min_inliers]
                if cfg.use_symmetry_diversity and self.symmetry_manager is not None:
                    cands = self.symmetry_manager.select_diverse_hypotheses(
                        st["obj_id"], valid_hyps, n_hyp=cfg.n_hyp
                    )
                else:
                    cands = valid_hyps[: cfg.n_hyp]
            else:
                scores = st["scores"]
                T = scores.shape[1]
                if st["t_star"] is not None:
                    ki = int(torch.argmax(scores[:, st["t_star"]]))
                    ti = st["t_star"]
                else:
                    flat = int(torch.argmax(scores))
                    ki, ti = divmod(flat, T)
                entry = st["entry"]
                T_t = _np64(entry["poses"][ti])
                R, t = pose_from_template(
                    T_t[:3, :3], T_t[:3, 3], _np64(entry["K"][ti]), _np64(entry["crops"][ti]), K, st["crop"]
                )
                if ks[ki] != 0:
                    R_inp = _inplane_rotation(K, st["crop"], ks[ki])
                    R = R_inp @ R
                    t = R_inp @ t
                cands = [
                    {
                        "R": R,
                        "t": t,
                        "template": ti,
                        "roll": ks[ki],
                        "n_matches": int(st["M"][ki]["count"][ti]),
                        "n_inliers": 0,
                        "sim": float(st["M"][ki]["score_sum"][ti]),
                        "fallback": True,
                    }
                ]
            st["cands"] = cands

        # Stage C: Batched render-and-match refinement across ALL queries & ALL hypotheses
        if cfg.refine_iters > 0 or cfg.n_hyp > 1:
            with self._timed("refine"):
                self._refine_all_batched(per_q_state, centers)

        # Pack results
        for st in per_q_state:
            chosen = st.get("chosen", st["cands"][0])
            res_dict = {
                "R": np.asarray(st.get("best_R", chosen["R"]), dtype=np.float64),
                "t": np.asarray(st.get("best_t", chosen["t"]), dtype=np.float64),
                "obj_id": st["obj_id"],
                "score": float(st["det"]["score"]),
                "template": int(chosen["template"]),
                "n_matches": int(chosen["n_matches"]),
                "n_inliers": int(st.get("best_n_inliers", chosen["n_inliers"])),
                "fallback": bool(st.get("best_fallback", chosen["fallback"])),
                "sim": float(chosen["sim"]),
                "refine_steps": int(st.get("best_refine_steps", 0)),
                "fm_score": st.get("best_fm_score", None),
                "sil_iou": st.get("best_sil_iou", None),
                "roll": int(chosen["roll"]),
                "hyp_rank": int(st.get("best_hyp_rank", 0)),
            }
            if return_diagnostics:
                res_dict["all_scores"] = st["scores"].detach().cpu().numpy()
                res_dict["q_valid_frac"] = float(st["q_valid_0"].float().mean().item())
                res_dict["cands"] = [
                    {"R": c["R"], "t": c["t"], "n_inliers": c["n_inliers"], "sim": c["sim"]}
                    for c in st["cands"]
                ]
            results[st["det_idx"]] = res_dict

        return results

    def _refine_all_batched(self, per_q_state: List[Dict], centers: torch.Tensor):
        """
        Batched synchronous refinement across every `(query_idx, cand_rank)` in the image.
        Every iteration renders all active poses, runs ONE batched `DenseDINOv3.extract()` GPU
        forward, scores them (with optional Direction B decoupled silhouette/depth scoring & lock),
        and executes all PnP updates in parallel threads.
        """
        cfg, S, dev = self.cfg, self.cfg.crop_size, self.device
        min_render_px = max(64, round(1024 * (S / 448.0) ** 2))

        # Active tracks: one per (q_idx, rank)
        tracks = []
        for q_idx, st in enumerate(per_q_state):
            for rank, cand in enumerate(st["cands"]):
                tracks.append(
                    {
                        "q_idx": q_idx,
                        "rank": rank,
                        "cand": cand,
                        "cur": (cand["R"], cand["t"]),
                        "cur_inliers": None,
                        "best": None,  # (pose, combined_score, fm, sil_iou, it, n_inliers)
                        "active": True,
                    }
                )

        for it in range(cfg.refine_iters + 1):
            active_tracks = [tr for tr in tracks if tr["active"]]
            if not active_tracks:
                break

            render_inputs = []
            render_meta = []  # (tr, depth_t, r_mask)
            for tr in active_tracks:
                st = per_q_state[tr["q_idx"]]
                rgb, depth = self.renderer.render(
                    st["obj_id"], _pose_matrix(*tr["cur"]), st["K_c"], (S, S)
                )
                depth_t = torch.from_numpy(depth).to(dev)
                r_mask = depth_t > 0
                if int(r_mask.sum()) < min_render_px:
                    tr["active"] = False
                    continue
                render_inputs.append(normalize_rgb(torch.from_numpy(rgb).to(dev)) * r_mask)
                render_meta.append((tr, depth_t, r_mask))

            if not render_inputs:
                break

            # SINGLE batched DenseDINOv3 forward for ALL active hypotheses across ALL objects!
            if cfg.batch_refine:
                Fr_batch = self.extractor.extract(torch.stack(render_inputs, dim=0))
            else:
                Fr_batch = torch.cat(
                    [self.extractor.extract(inp[None]) for inp in render_inputs], dim=0
                )

            pnp_jobs = []
            pnp_track_refs = []

            for idx, (tr, depth_t, r_mask) in enumerate(render_meta):
                st = per_q_state[tr["q_idx"]]
                Fq = st["feats_0"]
                q_valid = st["q_valid_0"]
                q_pts = st["q_xy_0"]
                Fr = Fr_batch[idx]

                xyz_map, _ = backproject_to_model(depth_t, st["K_c"], tr["cur"][0], tr["cur"][1])
                r_xyz, r_cover = patch_pool_xyz(xyz_map, r_mask)
                r_valid = r_cover >= 0.5
                both = q_valid & r_valid
                union = q_valid | r_valid
                fm = float((Fq * Fr).sum(-1)[both].sum() / union.sum().clamp(min=1))

                # Optional Direction B decoupled silhouette + depth-consistency scoring
                sil_iou = float((st["m_c"] & r_mask).sum().item() / (st["m_c"] | r_mask).sum().clamp(min=1).item())
                if cfg.use_decoupled_refine and self.decoupled_refiner is not None:
                    score = self.decoupled_refiner.score_hypothesis(
                        fm=fm,
                        q_mask=st["m_c"],
                        r_mask=r_mask,
                        r_depth_mm=depth_t,
                        q_depth_mm=st["d_c"],
                    )
                else:
                    score = fm

                if tr["best"] is None or score > tr["best"][1]:
                    tr["best"] = (tr["cur"], score, fm, sil_iou, it, tr["cur_inliers"])
                else:
                    tr["active"] = False
                    continue

                if it == cfg.refine_iters or not bool(q_valid.any()) or not bool(r_valid.any()):
                    tr["active"] = False
                    continue

                sim = Fq[q_valid] @ Fr[r_valid].T
                if cfg.refine_radius > 0:
                    dist = torch.cdist(centers[q_valid], centers[r_valid])
                    sim = sim.masked_fill(dist > cfg.refine_radius * S, float("-inf"))
                ia, ib = mutual_nn(sim)
                if st.get("use_spec", False) and st["q_weights_0"] is not None and len(ia) >= 8:
                    w_m = st["q_weights_0"][q_valid][ia]
                    non_glare = w_m >= 0.70
                    if int(non_glare.sum()) >= 8 and not bool(non_glare.all()):
                        ia = ia[non_glare]
                        ib = ib[non_glare]
                if len(ia) < 4:
                    tr["active"] = False
                    continue
                pnp_jobs.append(
                    (_np64(r_xyz[r_valid][ib]), _np64(q_pts[q_valid][ia]), st["K_c"], cfg.pnp_thr, cfg.pnp_iters)
                )
                pnp_track_refs.append((tr, st, r_mask, depth_t))

            # Execute PnP updates in parallel across CPU threads
            if pnp_jobs:
                pnp_outs = self._run_pnp_batch(pnp_jobs)
                for (tr, st, prev_r_mask, prev_r_depth), res in zip(pnp_track_refs, pnp_outs):
                    if not res["ok"] or len(res["inliers"]) < cfg.min_inliers:
                        tr["active"] = False
                        continue
                    R_new, t_new = res["R"], res["t"]
                    # Optional Direction B decoupled Z-axis scale/depth lock (inner-loop only for RGB-D)
                    if (
                        cfg.use_decoupled_refine
                        and self.decoupled_refiner is not None
                        and cfg.decoupled_use_rgbd
                        and cfg.decoupled_depth_lock
                    ):
                        R_new, t_new = self.decoupled_refiner.correct_z_depth(
                            obj_id=st["obj_id"],
                            R_prev=tr["cur"][0],
                            t_prev=tr["cur"][1],
                            R_new=R_new,
                            t_new=t_new,
                            q_mask=st["m_c"],
                            prev_r_mask=prev_r_mask,
                            K_c=st["K_c"],
                            q_depth_mm=st["d_c"],
                            renderer=self.renderer,
                            crop_size=S,
                        )
                    tr["cur"] = (R_new, t_new)
                    tr["cur_inliers"] = len(res["inliers"])

        # Pick winning hypothesis per query
        best_per_q: Dict[int, Dict] = {}
        for tr in tracks:
            if tr["best"] is None:
                continue
            q_idx = tr["q_idx"]
            if q_idx not in best_per_q or tr["best"][1] > best_per_q[q_idx]["best"][1]:
                best_per_q[q_idx] = tr

        for q_idx, tr in best_per_q.items():
            st = per_q_state[q_idx]
            pose, _, fm, sil_iou, steps, ref_inliers = tr["best"]
            R_fin, t_fin = pose
            # Post-convergence 1-shot Z-depth lock (RGB-D when steps==0, or Pure-RGB when enable_rgb_z_lock=True)
            if cfg.use_decoupled_refine and self.decoupled_refiner is not None and cfg.decoupled_depth_lock:
                if (cfg.decoupled_use_rgbd and steps == 0) or (
                    (not cfg.decoupled_use_rgbd) and self.decoupled_refiner.cfg.enable_rgb_z_lock
                ):
                    R_fin, t_fin = self.decoupled_refiner.correct_z_depth(
                        obj_id=st["obj_id"],
                        R_prev=R_fin,
                        t_prev=t_fin,
                        R_new=R_fin,
                        t_new=t_fin,
                        q_mask=st["m_c"],
                        prev_r_mask=st["m_c"],
                        K_c=st["K_c"],
                        q_depth_mm=st["d_c"],
                        renderer=self.renderer,
                        crop_size=S,
                    )
            st["chosen"] = tr["cand"]
            st["best_hyp_rank"] = tr["rank"]
            st["best_R"], st["best_t"] = R_fin, t_fin
            st["best_refine_steps"] = steps
            st["best_fm_score"] = fm
            st["best_sil_iou"] = sil_iou
            if steps > 0 and ref_inliers is not None:
                st["best_n_inliers"] = int(ref_inliers)
                st["best_fallback"] = False
            else:
                st["best_n_inliers"] = int(tr["cand"]["n_inliers"])
                st["best_fallback"] = bool(tr["cand"]["fallback"])

    @torch.no_grad()
    def estimate_streaming_frame(
        self,
        image: np.ndarray,
        K: np.ndarray,
        dets: List[Dict],
        prev_poses: Dict[int, Tuple[np.ndarray, np.ndarray]],
        depth_mm: Optional[np.ndarray] = None,
    ) -> List[Optional[Dict]]:
        """
        Real-time streaming frame update (Direction A closed-loop tracking).

        For each detection that has a valid `track_id` (or `obj_id`) in `prev_poses`, skips
        42-template coarse search and `q_rolls=4`, running ONE single batched `DenseDINOv3`
        forward covering BOTH query crops and rendered previous-pose crops simultaneously,
        followed by parallel local PnP (+ optional Direction B Z-depth lock).
        Any lost track falls back cleanly to full `estimate_image`.
        """
        cfg, S, dev = self.cfg, self.cfg.crop_size, self.device
        K = np.asarray(K, dtype=np.float64)
        results: List[Optional[Dict]] = [None] * len(dets)
        centers = patch_centers(S, dev)

        warm_items = []
        cold_indices = []
        img_t = normalize_rgb(torch.from_numpy(np.ascontiguousarray(image)).to(dev))
        depth_full_t = (
            torch.from_numpy(np.ascontiguousarray(depth_mm, dtype=np.float32)).to(dev)
            if (depth_mm is not None and cfg.decoupled_use_rgbd)
            else None
        )

        with self._timed("stream_prep"):
            for i, det in enumerate(dets):
                key = det.get("track_id", det["obj_id"])
                mask = det["mask"]
                box = mask_to_box(mask)
                if box is None:
                    continue
                if key not in prev_poses:
                    cold_indices.append(i)
                    continue
                R_p, t_p = prev_poses[key]
                crop = box_to_square_crop(box, cfg.crop_pad)
                K_c = crop_intrinsics(K, *crop, S)
                mask_t = torch.from_numpy(np.ascontiguousarray(mask)).to(dev)
                m_c = crop_resize(mask_t[None].float(), *crop, S)[0] > 0.5
                q_img = crop_resize(img_t, *crop, S) * m_c
                rgb_r, depth_r = self.renderer.render(int(det["obj_id"]), _pose_matrix(R_p, t_p), K_c, (S, S))
                depth_r_t = torch.from_numpy(depth_r).to(dev)
                r_mask = depth_r_t > 0
                if int(r_mask.sum()) < max(64, round(1024 * (S / 448.0) ** 2)):
                    cold_indices.append(i)
                    continue
                r_img = normalize_rgb(torch.from_numpy(rgb_r).to(dev)) * r_mask
                d_c = (
                    crop_resize(depth_full_t[None], *crop, S, mode="nearest")[0]
                    if depth_full_t is not None
                    else None
                )
                warm_items.append(
                    {
                        "det_idx": i,
                        "det": det,
                        "obj_id": int(det["obj_id"]),
                        "crop": crop,
                        "K_c": K_c,
                        "m_c": m_c,
                        "d_c": d_c,
                        "q_img": q_img,
                        "r_img": r_img,
                        "depth_r_t": depth_r_t,
                        "r_mask": r_mask,
                        "R_p": R_p,
                        "t_p": t_p,
                    }
                )

        if warm_items:
            # Single batched ViT forward for ALL query crops AND ALL rendered warm-start crops together!
            with self._timed("stream_extract"):
                stacked = torch.stack(
                    [it["q_img"] for it in warm_items] + [it["r_img"] for it in warm_items], dim=0
                )
                all_feats = self.extractor.extract(stacked)
            M = len(warm_items)
            q_feats = all_feats[:M]
            r_feats = all_feats[M:]

            pnp_jobs = []
            pnp_refs = []
            with self._timed("stream_match_pnp"):
                for idx, it in enumerate(warm_items):
                    min_cov = self._effective_min_cover(it["m_c"])
                    q_valid = patch_pool_mask(it["m_c"]) >= min_cov
                    q_pts = patch_pool_centers(it["m_c"]) if cfg.q_centroid else centers
                    xyz_map, _ = backproject_to_model(it["depth_r_t"], it["K_c"], it["R_p"], it["t_p"])
                    r_xyz, r_cover = patch_pool_xyz(xyz_map, it["r_mask"])
                    r_valid = r_cover >= 0.5
                    both = q_valid & r_valid
                    union = q_valid | r_valid
                    Fq, Fr = q_feats[idx], r_feats[idx]
                    fm = float((Fq * Fr).sum(-1)[both].sum() / union.sum().clamp(min=1))
                    it["fm"] = fm
                    if not bool(q_valid.any()) or not bool(r_valid.any()):
                        cold_indices.append(it["det_idx"])
                        continue
                    sim = Fq[q_valid] @ Fr[r_valid].T
                    if cfg.refine_radius > 0:
                        dist = torch.cdist(centers[q_valid], centers[r_valid])
                        sim = sim.masked_fill(dist > cfg.refine_radius * S, float("-inf"))
                    ia, ib = mutual_nn(sim)
                    if len(ia) < 4:
                        cold_indices.append(it["det_idx"])
                        continue
                    pnp_jobs.append(
                        (_np64(r_xyz[r_valid][ib]), _np64(q_pts[q_valid][ia]), it["K_c"], cfg.pnp_thr, cfg.pnp_iters)
                    )
                    pnp_refs.append((it, len(ia)))

                pnp_outs = self._run_pnp_batch(pnp_jobs)
                for (it, n_m), res in zip(pnp_refs, pnp_outs):
                    n_inl = len(res["inliers"]) if res["ok"] else 0
                    if not res["ok"] or n_inl < cfg.stream_min_inliers or it["fm"] < cfg.stream_min_fm:
                        cold_indices.append(it["det_idx"])
                        continue
                    R_new, t_new = res["R"], res["t"]
                    if cfg.use_decoupled_refine and self.decoupled_refiner is not None:
                        R_new, t_new = self.decoupled_refiner.correct_z_depth(
                            obj_id=it["obj_id"],
                            R_prev=it["R_p"],
                            t_prev=it["t_p"],
                            R_new=R_new,
                            t_new=t_new,
                            q_mask=it["m_c"],
                            prev_r_mask=it["r_mask"],
                            K_c=it["K_c"],
                            q_depth_mm=it["d_c"],
                            renderer=self.renderer,
                            crop_size=S,
                        )
                    results[it["det_idx"]] = {
                        "R": np.asarray(R_new, dtype=np.float64),
                        "t": np.asarray(t_new, dtype=np.float64),
                        "obj_id": it["obj_id"],
                        "score": float(it["det"]["score"]),
                        "template": -1,
                        "n_matches": int(n_m),
                        "n_inliers": int(n_inl),
                        "fallback": False,
                        "sim": float(it["fm"]),
                        "refine_steps": 1,
                        "fm_score": float(it["fm"]),
                        "roll": 0,
                        "hyp_rank": 0,
                        "tracked": True,
                    }

        # Fallback to full single-frame estimation only for lost / newly appearing tracks
        if cold_indices:
            cold_dets = [dets[i] for i in cold_indices]
            cold_res = self.estimate_image(image, K, cold_dets, depth_mm=depth_mm)
            for idx_orig, r in zip(cold_indices, cold_res):
                if r is not None:
                    r["tracked"] = False
                results[idx_orig] = r

        return results
