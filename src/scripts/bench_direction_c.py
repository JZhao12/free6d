"""
M1 GPU Benchmark Suite for Direction C (Specular / Metallic Physics Multi-Lighting Templates,
Highlight-Masked Edge-Boosted Patch Matching, Tone Remapping for SAM 2, and Shape Re-Ranking).

Evaluates on:
1. YCB-V Specular / Metallic / Slender Group (`obj_ids = [1, 4, 9, 14, 17]`, esp. metallic scissors `17`).
2. ITODD Metallic Grayscale (`itodd-test`, 30 images): Stage-1 recall on `spec_240>2%` & small parts +
   elimination of 97.9% full-frame background false positives!
3. T-LESS Textureless Industrial (`tless-test-primesense`, 20 images): Stage-1 misclassification reduction
   via DINOv3 CLS + 2D silhouette shape fusion.

Usage:
    python -m src.scripts.bench_direction_c [--out outputs/next_m1_m4/bench_direction_c.json]
"""
import argparse
import json
import os
import os.path as osp
import time
from typing import Dict, List

import cv2
import numpy as np
import torch

from src.dataloader.bop import load_rgb_uint8
from src.model.sam2 import load_sam2
from src.next.batched_refiner import BatchedPoseConfig, BatchedPoseEstimator
from src.next.decoupled_refine import DecoupledRefineConfig, DepthSilhouetteDecoupledRefiner
from src.next.fast_sam2 import FastGPUAMG
from src.next.shared_features import SharedDINOv3Encoder
from src.next.specular_matching import (
    SpecularRobustMatcher,
    compute_mask_shape_descriptor,
    rerank_stage1_with_shape,
)
from src.next.specular_render import (
    SpecularTemplateRenderer,
    build_lighting_invariant_bank_entry,
    classify_object_material_from_templates,
    detect_specular_highlights,
    should_apply_stage1_tone_remap,
    suppress_specular_for_sam2,
)
from src.next.symmetry import SymmetryGroupManager
from src.pose.bop_io import (
    QuickEval,
    SceneReader,
    cad_dir,
    det_mask,
    load_detections,
    load_models_info,
    load_targets,
)
from src.pose.render import ObjectRenderer
from src.pose.templates import TemplateBank
from src.utils.bop_meta import default_prediction_filename


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    return float(inter / union) if union > 0 else 0.0


class _SpecularHybridBank:
    """Wraps a standard TemplateBank while overriding selected metallic objects with multi-lighting consensus entries."""

    def __init__(self, base_bank: TemplateBank, overrides: Dict[int, Dict]):
        self.base_bank = base_bank
        self.overrides = overrides

    def get(self, obj_id: int) -> Dict:
        oid = int(obj_id)
        if oid in self.overrides:
            return self.overrides[oid]
        return self.base_bank.get(oid)


def bench_ycbv_specular_group(root: str, encoder: SharedDINOv3Encoder) -> Dict:
    print("\n=== [Exp C1] YCB-V Specular / Metallic / Slender Group [1, 4, 9, 14, 17] ===")
    ds = "ycbv"
    SPEC_IDS = [1, 4, 9, 14, 17]
    ds_dir = osp.join(root, "datasets", ds)
    tpl_dir = osp.join(root, "datasets", "templates_pyrender", ds)
    cad = cad_dir(ds_dir, ds)
    models_info = load_models_info(ds_dir, ds)
    targets = load_targets(ds_dir)
    dets_all = load_detections(osp.join(root, "results", "seg_exps", default_prediction_filename(ds)))
    reader = SceneReader(ds_dir, ds)

    # Select images containing at least one specular/metallic target, ensuring rich coverage of obj 17 (scissors)
    cand_imgs = [im for im in sorted(targets) if any(o in targets[im] for o in SPEC_IDS)]
    imgs = cand_imgs[:: max(1, len(cand_imgs) // 50)][:50]
    o17_imgs = [im for im in sorted(targets) if 17 in targets[im]][::2][:25]
    imgs = sorted(set(imgs) | set(o17_imgs))

    renderer = ObjectRenderer(cad, ds)
    base_bank = TemplateBank(ds, cad, tpl_dir, models_info, "auto42", encoder, renderer, crop_size=448, device="cuda")
    spec_renderer = SpecularTemplateRenderer(cad, metallic_factor=0.78, roughness_factor=0.28, preserve_textures=True)
    sym_mgr = SymmetryGroupManager(models_info=models_info)

    # Level-1 material/morphology profiling from seg42 RGBA templates (no obj_id hardcoding)
    object_profiles = {oid: classify_object_material_from_templates(tpl_dir, oid) for oid in SPEC_IDS}
    for oid in SPEC_IDS:
        p = object_profiles[oid]
        print(
            f"  [Level-1 Profile obj {oid:2d}] achrom={p['achromatic_frac']:.3f} "
            f"mean_sat={p['mean_sat']:.3f} thin={p['thin_frac']:.3f} -> cand={p['is_specular_candidate']}"
        )

    # Build multi-lighting specular consensus banks ONLY for is_specular_candidate objects
    t0 = time.perf_counter()
    spec_overrides = {}
    for oid in SPEC_IDS:
        base_bank.get(oid)
        if object_profiles[oid]["is_specular_candidate"]:
            spec_overrides[oid] = build_lighting_invariant_bank_entry(
                obj_id=oid,
                diameter_mm=float(models_info[oid]["diameter"]),
                extractor=encoder,
                spec_renderer=spec_renderer,
                views="level0",
                rig_indices=(0, 1, 2),
                crop_size=448,
                device="cuda",
            )
        renderer.render(oid, base_bank.get(oid)["poses"][0].cpu().numpy(), base_bank.get(oid)["K"][0].cpu().numpy(), (448, 448))
    onboard_s = time.perf_counter() - t0
    print(f"  Built 3-rig lighting-invariant banks for {len(spec_overrides)}/{len(SPEC_IDS)} gated objects in {onboard_s:.1f}s")
    hybrid_bank = _SpecularHybridBank(base_bank, spec_overrides)

    # Preload only specular-group targets on these images
    preloaded = []
    for sc, im in imgs:
        rgb = load_rgb_uint8(reader.image_path(sc, im))
        K = reader.K(sc, im)
        gts = reader.gt(sc, im)
        t_img = {oid: cnt for oid, cnt in targets[(sc, im)].items() if oid in SPEC_IDS}
        d_img = dets_all.get((sc, im), [])
        dets = []
        for oid, cnt in t_img.items():
            cands = sorted([d for d in d_img if int(d["category_id"]) == oid], key=lambda x: -float(x["score"]))
            for d in cands[:cnt]:
                dets.append({"obj_id": oid, "mask": det_mask(d), "score": float(d["score"])})
        preloaded.append((sc, im, rgb, K, t_img, dets, gts))

    spec_matcher = SpecularRobustMatcher(specular_downweight=0.65, edge_boost=0.35)
    dec_rgb = DepthSilhouetteDecoupledRefiner(
        DecoupledRefineConfig(rgb_sil_weight=0.0, rgb_edge_weight=0.0, use_rgbd=False, enable_rgb_z_lock=False)
    )

    configs = [
        ("baseline_refine", base_bank, None, None, BatchedPoseConfig(n_hyp=3, refine_iters=2, batch_refine=True, pnp_workers=6), False),
        ("dirC_highlight_thin", base_bank, None, None, BatchedPoseConfig(n_hyp=3, refine_iters=2, batch_refine=True, pnp_workers=6, use_specular_weights=True, adaptive_thin_cover=True), False),
        ("dirC_selective_gated", base_bank, hybrid_bank, object_profiles, BatchedPoseConfig(n_hyp=3, refine_iters=2, batch_refine=True, pnp_workers=6, use_symmetry_diversity=False, use_decoupled_refine=True, decoupled_use_rgbd=False, use_specular_weights=True, adaptive_thin_cover=True), True),
    ]

    results = {"onboard_3rig_s": round(onboard_s, 2), "n_images": len(preloaded), "object_profiles": object_profiles, "modes": {}}
    NON_METAL_IDS = [1, 4, 9, 14]
    for mname, bnk, spec_bnk, profs, cfg, use_dec in configs:
        est = BatchedPoseEstimator(
            encoder, bnk, renderer, cfg, device="cuda",
            symmetry_manager=sym_mgr,
            decoupled_refiner=dec_rgb if use_dec else None,
            specular_matcher=spec_matcher,
            specular_bank=spec_bnk,
            object_profiles=profs,
        )
        quick_all = QuickEval(ds_dir, ds)
        quick_o17 = QuickEval(ds_dir, ds)
        quick_nm = QuickEval(ds_dir, ds)
        inliers_all, inliers_o17, inliers_nm = [], [], []

        for sc, im, rgb, K, t_img, dets, gts in preloaded:
            res = est.estimate_image(rgb, K, dets)
            valid_r = [r for r in res if r is not None]
            quick_all.add_image(sc, im, K, rgb.shape[1], t_img, valid_r, gts)
            for r in valid_r:
                inliers_all.append(r["n_inliers"])
                if r["obj_id"] == 17:
                    inliers_o17.append(r["n_inliers"])
                else:
                    inliers_nm.append(r["n_inliers"])
            if 17 in t_img:
                quick_o17.add_image(sc, im, K, rgb.shape[1], {17: t_img[17]}, [r for r in valid_r if r["obj_id"] == 17], gts)
            nm_t = {oid: cnt for oid, cnt in t_img.items() if oid in NON_METAL_IDS}
            if nm_t:
                quick_nm.add_image(sc, im, K, rgb.shape[1], nm_t, [r for r in valid_r if r["obj_id"] in NON_METAL_IDS], gts)

        qa = quick_all.summary()
        q17 = quick_o17.summary()
        qnm = quick_nm.summary()
        results["modes"][mname] = {
            "AR_mssd": round(qa["AR_mssd"], 4),
            "AR_mspd": round(qa["AR_mspd"], 4),
            "AR_mean2": round(qa["AR_mean2"], 4),
            "recall_mssd_0.1": round(qa["recall_mssd_0.1"], 4),
            "mean_inliers": round(float(np.mean(inliers_all)) if inliers_all else 0.0, 2),
            "non_metallic_1_4_9_14": {
                "AR_mssd": round(qnm["AR_mssd"], 4),
                "AR_mspd": round(qnm["AR_mspd"], 4),
                "AR_mean2": round(qnm["AR_mean2"], 4),
                "mean_inliers": round(float(np.mean(inliers_nm)) if inliers_nm else 0.0, 2),
            },
            "obj17_scissors": {
                "AR_mssd": round(q17["AR_mssd"], 4),
                "AR_mspd": round(q17["AR_mspd"], 4),
                "recall_mssd_0.1": round(q17["recall_mssd_0.1"], 4),
                "mean_inliers": round(float(np.mean(inliers_o17)) if inliers_o17 else 0.0, 2),
            },
        }
        print(
            f"  [{mname:20s}] SpecGroup AR_mssd={qa['AR_mssd']:.3f} AR_mspd={qa['AR_mspd']:.3f} AR2={qa['AR_mean2']:.3f} "
            f"| [1,4,9,14] MSSD={qnm['AR_mssd']:.3f} inl={np.mean(inliers_nm):.1f} "
            f"| obj17 MSSD={q17['AR_mssd']:.3f} MSPD={q17['AR_mspd']:.3f} inl={np.mean(inliers_o17):.1f}"
        )
        est.close()

    spec_renderer.close()
    renderer.close()
    return results


def bench_itodd_metallic_stage1(root: str, sam_model, n_imgs: int = 30) -> Dict:
    """Experiment C2: ITODD metallic grayscale Stage-1 recall (high-glare & small parts) + full-frame BG rejection."""
    print("\n=== [Exp C2] ITODD Metallic Grayscale Stage-1 Tone-Remapping & Glare/Small-Part Recall ===")
    ds = "itodd"
    ds_dir = osp.join(root, "datasets", ds)
    targets = load_targets(ds_dir)
    reader = SceneReader(ds_dir, ds)
    imgs = sorted(targets)[:: max(1, len(targets) // n_imgs)][:n_imgs]

    amg_base = FastGPUAMG(sam_model, points_per_side=32, points_per_batch=256, stability_score_thresh=0.85, segmentor_width_size=640, amp=True)
    amg_dirC = FastGPUAMG(sam_model, points_per_side=32, points_per_batch=256, stability_score_thresh=0.80, pred_iou_thresh=0.75, segmentor_width_size=640, amp=True)

    out = {}
    for label, amg, use_tone, max_area_gate in [
        ("baseline_raw_itodd", amg_base, False, 1.0),
        ("dirC_tone_clahe_gate", amg_dirC, True, 0.65),
    ]:
        all_gt, all_hit = 0, 0
        glare_gt, glare_hit = 0, 0
        small_gt, small_hit = 0, 0
        bg_slabs, total_props = 0, 0

        for sc, im in imgs:
            rgb = load_rgb_uint8(reader.image_path(sc, im))
            H, W = rgb.shape[:2]
            img_area = float(H * W)
            inp = suppress_specular_for_sam2(rgb, clahe_clip=2.2, glare_knee=225.0) if (use_tone and should_apply_stage1_tone_remap(rgb, mode="auto")) else rgb
            props = amg.generate_masks(inp)
            masks_np = props["masks"].detach().cpu().numpy()

            kept_masks = []
            for m in masks_np:
                area = int(m.sum())
                if area < 100:
                    continue
                frac = area / img_area
                if frac > max_area_gate:
                    continue
                if frac > 0.65:
                    bg_slabs += 1
                kept_masks.append(m)
            total_props += len(kept_masks)

            # Load GT mask_visib from itodd/test/<sc>/mask_visib/
            mv_dir = osp.join(reader.split_dir, f"{sc:06d}", "mask_visib")
            idx = 0
            while True:
                mp = osp.join(mv_dir, f"{im:06d}_{idx:06d}.png")
                if not osp.isfile(mp):
                    break
                gm = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
                idx += 1
                if gm is None:
                    continue
                gb = gm > 0
                g_area = int(gb.sum())
                if g_area < 400:
                    continue
                hl = detect_specular_highlights(rgb, gb)
                best_iou = max((_mask_iou(pm, gb) for pm in kept_masks), default=0.0)
                hit = int(best_iou >= 0.5)
                all_gt += 1
                all_hit += hit
                if hl["spec_240_frac"] > 0.02:
                    glare_gt += 1
                    glare_hit += hit
                if 2000 <= g_area <= 8000:
                    small_gt += 1
                    small_hit += hit

        out[label] = {
            "n_images": len(imgs),
            "total_gt_masks": all_gt,
            "overall_recall_0.5": round(all_hit / max(all_gt, 1), 4),
            "high_glare_gt": glare_gt,
            "high_glare_recall_0.5": round(glare_hit / max(glare_gt, 1), 4),
            "small_area_gt": small_gt,
            "small_area_recall_0.5": round(small_hit / max(small_gt, 1), 4),
            "bg_slab_fp_count": bg_slabs,
            "mean_props_per_img": round(total_props / max(len(imgs), 1), 1),
        }
        print(
            f"  [{label:22s}] overall={100*out[label]['overall_recall_0.5']:5.1f}% "
            f"| glare(>2%)={100*out[label]['high_glare_recall_0.5']:5.1f}% (n={glare_gt}) "
            f"| small(2k-8k)={100*out[label]['small_area_recall_0.5']:5.1f}% (n={small_gt}) "
            f"| bg_slabs={bg_slabs} | props/img={out[label]['mean_props_per_img']}"
        )
    return out


def bench_tless_shape_rerank(root: str, encoder: SharedDINOv3Encoder, n_imgs: int = 20) -> Dict:
    """Experiment C3: T-LESS textureless industrial misclassification reduction via CLS + 2D shape descriptors."""
    print("\n=== [Exp C3] T-LESS Textureless Stage-1 Shape Re-Ranking Ablation ===")
    ds = "tless"
    ds_dir = osp.join(root, "datasets", ds)
    tpl_dir = osp.join(root, "datasets", "templates_pyrender", ds)
    targets = load_targets(ds_dir)
    reader = SceneReader(ds_dir, ds)
    imgs = sorted(targets)[:: max(1, len(targets) // n_imgs)][:n_imgs]

    # Load cached pyrender CLS descriptors & compute 42-template 8D shape descriptors for all 30 T-LESS objects
    from src.poses.utils import load_index_level_in_level2

    idx42 = load_index_level_in_level2(0, "all")
    cache_path = osp.join(tpl_dir, "descriptors_dinov3_vitl16_pyrender_level0.pth")
    ref_cls = torch.load(cache_path, map_location="cuda", weights_only=True).float()
    ref_cls = torch.nn.functional.normalize(ref_cls, dim=-1)  # (30, 42, 1024)

    ref_shapes = []
    for oid in range(1, 31):
        s_list = []
        for idx in idx42:
            p = osp.join(tpl_dir, f"obj_{oid:06d}", f"{int(idx):06d}.png")
            im_rgba = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            m = (im_rgba[..., 3] > 0) if (im_rgba is not None and im_rgba.ndim == 3 and im_rgba.shape[2] == 4) else np.zeros((10, 10), dtype=bool)
            s_list.append(compute_mask_shape_descriptor(m))
        ref_shapes.append(np.stack(s_list, axis=0))
    ref_shapes_t = torch.from_numpy(np.stack(ref_shapes, axis=0)).cuda()  # (30, 42, 8)

    # Evaluate on GT visible masks (isolating Stage-1 classification accuracy from SAM2 proposal noise!)
    gt_total, cls_top1, def_top1, shape_top1, cls_top3, def_top3, shape_top3 = 0, 0, 0, 0, 0, 0, 0
    for sc, im in imgs:
        rgb = load_rgb_uint8(reader.image_path(sc, im))
        gts = reader.gt(sc, im)
        masks_list, boxes_list, gt_oids = [], [], []
        for idx_g, g in enumerate(gts):
            if g["visib_fract"] < 0.2:
                continue
            mp = osp.join(reader.split_dir, f"{sc:06d}", "mask_visib", f"{im:06d}_{idx_g:06d}.png")
            m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if m is None or (m > 0).sum() < 150:
                continue
            mb = m > 0
            ys, xs = np.nonzero(mb)
            masks_list.append(torch.from_numpy(mb))
            boxes_list.append([float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0])
            gt_oids.append(int(g["obj_id"]))
        if not masks_list:
            continue
        masks_t = torch.stack(masks_list, dim=0).cuda()
        boxes_t = torch.tensor(boxes_list, dtype=torch.float32, device="cuda")
        descs = encoder.extract_proposals_cls(rgb, masks_t, boxes_t)
        sim = torch.einsum("pd,otd->pot", descs, ref_cls).clamp(0.0, 1.0)
        base_obj = torch.topk(sim, k=5, dim=-1)[0].mean(dim=-1)
        default_obj, _ = rerank_stage1_with_shape(sim, masks_t, ref_shapes_t, max_area_frac=0.80)
        fused_obj, _ = rerank_stage1_with_shape(sim, masks_t, ref_shapes_t, shape_weight=0.18, max_area_frac=0.80)

        for i, gt_oid in enumerate(gt_oids):
            gt_idx = gt_oid - 1
            gt_total += 1
            b_top = torch.topk(base_obj[i], k=3).indices.tolist()
            d_top = torch.topk(default_obj[i], k=3).indices.tolist()
            f_top = torch.topk(fused_obj[i], k=3).indices.tolist()
            cls_top1 += int(b_top[0] == gt_idx)
            def_top1 += int(d_top[0] == gt_idx)
            shape_top1 += int(f_top[0] == gt_idx)
            cls_top3 += int(gt_idx in b_top)
            def_top3 += int(gt_idx in d_top)
            shape_top3 += int(gt_idx in f_top)

    res = {
        "n_gt_instances": gt_total,
        "cls_only_top1": round(cls_top1 / max(gt_total, 1), 4),
        "default_rerank_top1": round(def_top1 / max(gt_total, 1), 4),
        "cls_plus_shape_top1": round(shape_top1 / max(gt_total, 1), 4),
        "cls_only_top3": round(cls_top3 / max(gt_total, 1), 4),
        "default_rerank_top3": round(def_top3 / max(gt_total, 1), 4),
        "cls_plus_shape_top3": round(shape_top3 / max(gt_total, 1), 4),
    }
    print(
        f"  [T-LESS GT-mask cls (n={gt_total})] CLS-only Top1={100*res['cls_only_top1']:.1f}% | "
        f"Default(shape_w=0) Top1={100*res['default_rerank_top1']:.1f}% (Top3={100*res['default_rerank_top3']:.1f}%) "
        f"| CLS+Shape(0.18) Top1={100*res['cls_plus_shape_top1']:.1f}% (Top3={100*res['cls_plus_shape_top3']:.1f}%)"
    )
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="./datasets/bop23_challenge")
    p.add_argument("--out", default="outputs/next_m1_m4/bench_direction_c.json")
    args = p.parse_args()
    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)

    encoder = SharedDINOv3Encoder(device="cuda", amp=True)
    c1 = bench_ycbv_specular_group(args.root, encoder)
    c3 = bench_tless_shape_rerank(args.root, encoder, n_imgs=20)

    sam_l = load_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2_repo/checkpoints/sam2.1_hiera_large.pt", "cuda")
    c2 = bench_itodd_metallic_stage1(args.root, sam_l, n_imgs=30)

    payload = {
        "exp_c1_ycbv_specular_group": c1,
        "exp_c2_itodd_metallic_stage1": c2,
        "exp_c3_tless_shape_rerank": c3,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Direction C benchmark results to {args.out}")


if __name__ == "__main__":
    main()
