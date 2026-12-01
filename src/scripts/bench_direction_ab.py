"""
M1 GPU Benchmark Suite for Direction A (Real-Time Streaming & Batching) and Direction B
(Symmetry Quotient Diversity + Depth-Silhouette Decoupled Refinement, Pure-RGB & RGB-D).

Produces real quantitative tables saved to `outputs/next_m1_m4/bench_direction_ab.json`.

Usage:
    python -m src.scripts.bench_direction_ab [--out outputs/next_m1_m4/bench_direction_ab.json]
"""
import argparse
import json
import os
import os.path as osp
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from bop_toolkit_lib import inout, misc, pose_error

from src.dataloader.bop import load_rgb_uint8
from src.model.sam2 import CustomSam2AutomaticMaskGenerator, load_sam2
from src.next.batched_refiner import BatchedPoseConfig, BatchedPoseEstimator
from src.next.decoupled_refine import (
    DecoupledRefineConfig,
    DepthSilhouetteDecoupledRefiner,
    filter_stage1_detections,
)
from src.next.fast_sam2 import FastGPUAMG, SAM2StreamingTracker
from src.next.shared_features import SharedDINOv3Encoder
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
from src.pose.estimator import PoseConfig, PoseEstimator
from src.pose.render import ObjectRenderer
from src.pose.templates import TemplateBank
from src.utils.bop_meta import default_prediction_filename


def _load_depth_mm(reader: SceneReader, scene_id: int, im_id: int) -> np.ndarray:
    cams = reader._scene_json(scene_id, "scene_camera")
    dscale = float(cams[str(im_id)].get("depth_scale", 1.0))
    for ext in (".png", ".tif"):
        path = osp.join(reader.split_dir, f"{scene_id:06d}", "depth", f"{im_id:06d}{ext}")
        if osp.isfile(path):
            raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if raw is None:
                return None
            out = raw.astype(np.float32) * dscale
            out[~np.isfinite(out)] = 0.0
            return out
    return None


def _load_gt_masks(reader: SceneReader, scene_id: int, im_id: int) -> List[Dict]:
    gts = reader.gt(scene_id, im_id)
    if gts is None:
        return []
    out = []
    for idx, g in enumerate(gts):
        p = osp.join(reader.split_dir, f"{scene_id:06d}", "mask_visib", f"{im_id:06d}_{idx:06d}.png")
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        mb = m > 0
        if mb.sum() < 50 or g["visib_fract"] < 0.1:
            continue
        out.append({"obj_id": g["obj_id"], "mask": mb, "R": g["R"], "t": g["t"], "visib_fract": g["visib_fract"]})
    return out


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    return float(inter / union) if union > 0 else 0.0


def _best_mask_recall(prop_masks: np.ndarray, gt_list: List[Dict], iou_thr: float = 0.5) -> Tuple[int, int]:
    hit = 0
    for g in gt_list:
        gm = g["mask"]
        best = 0.0
        for pm in prop_masks:
            v = _mask_iou(pm, gm)
            if v > best:
                best = v
        if best >= iou_thr:
            hit += 1
    return hit, len(gt_list)


def bench_stage1_speed(root: str, encoder: SharedDINOv3Encoder, n_imgs: int = 12) -> Dict:
    """Experiment A1: Stage-1 latency & proposal recall across Baseline AMG vs FastGPUAMG (Large & Small)."""
    print("\n=== [Exp A1] Stage-1 GPU Acceleration Benchmark ===")
    sam_l = load_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2_repo/checkpoints/sam2.1_hiera_large.pt", "cuda")
    sam_s = load_sam2("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2_repo/checkpoints/sam2.1_hiera_small.pt", "cuda")

    base_amg = CustomSam2AutomaticMaskGenerator(
        sam=sam_l, points_per_side=32, points_per_batch=64,
        pred_iou_thresh=0.8, stability_score_thresh=0.85, box_nms_thresh=0.7,
        output_mode="binary_mask", segmentor_width_size=640,
    )
    fast_l32 = FastGPUAMG(sam_l, points_per_side=32, points_per_batch=256, stability_score_thresh=0.85, segmentor_width_size=640, amp=True)
    fast_l16 = FastGPUAMG(sam_l, points_per_side=16, points_per_batch=256, stability_score_thresh=0.85, segmentor_width_size=640, amp=True)
    fast_s16 = FastGPUAMG(sam_s, points_per_side=16, points_per_batch=256, stability_score_thresh=0.85, segmentor_width_size=640, amp=True)

    results = {}
    for ds in ("ycbv", "tless", "icbin"):
        ds_dir = osp.join(root, "datasets", ds)
        targets = load_targets(ds_dir)
        reader = SceneReader(ds_dir, ds)
        imgs = sorted(targets)[:: max(1, len(targets) // n_imgs)][:n_imgs]

        ds_res = {}
        configs = [
            ("baseline_amg32_fp32", base_amg, False, "cls_fp32"),
            ("fast_gpu_amg32_bf16", fast_l32, True, "cls_bf16"),
            ("fast_gpu_amg16_l_bf16", fast_l16, True, "cls_bf16"),
            ("fast_gpu_amg16_s_bf16", fast_s16, True, "cls_bf16"),
            ("fast_gpu_amg16_s_roi", fast_s16, True, "whole_roi"),
        ]
        for cname, seg, is_fast, desc_mode in configs:
            # Warmup 1 frame
            w_img = load_rgb_uint8(reader.image_path(*imgs[0]))
            _ = seg.generate_masks(w_img)
            torch.cuda.synchronize()

            t_seg, t_desc, n_props, hits, total_gt = [], [], [], 0, 0
            for sc, im in imgs:
                rgb = load_rgb_uint8(reader.image_path(sc, im))
                gts = _load_gt_masks(reader, sc, im)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = seg.generate_masks(rgb)
                torch.cuda.synchronize()
                t1 = time.perf_counter()

                masks, boxes = out["masks"], out["boxes"]
                if len(masks) > 0:
                    if desc_mode == "cls_fp32":
                        old_amp = encoder.amp
                        encoder.amp = False
                        _ = encoder.extract_proposals_cls(rgb, masks, boxes)
                        encoder.amp = old_amp
                    elif desc_mode == "cls_bf16":
                        _ = encoder.extract_proposals_cls(rgb, masks, boxes)
                    else:
                        _ = encoder.extract_whole_image_roi_descriptors(rgb, masks)
                torch.cuda.synchronize()
                t2 = time.perf_counter()

                t_seg.append((t1 - t0) * 1000.0)
                t_desc.append((t2 - t1) * 1000.0)
                n_props.append(len(masks))
                if gts:
                    h, tot = _best_mask_recall(masks.detach().cpu().numpy(), gts, 0.5)
                    hits += h
                    total_gt += tot

            rec = hits / max(total_gt, 1)
            seg_ms = float(np.mean(t_seg))
            desc_ms = float(np.mean(t_desc))
            tot_ms = seg_ms + desc_ms
            ds_res[cname] = {
                "seg_ms": round(seg_ms, 2),
                "desc_ms": round(desc_ms, 2),
                "total_ms": round(tot_ms, 2),
                "fps": round(1000.0 / max(tot_ms, 1e-3), 2),
                "mean_props": round(float(np.mean(n_props)), 1),
                "gt_mask_recall_0.5": round(rec, 4),
            }
            print(
                f"  [{ds:5s} | {cname:22s}] seg={seg_ms:6.1f}ms desc={desc_ms:5.1f}ms "
                f"total={tot_ms:6.1f}ms ({1000.0/tot_ms:5.2f} Hz) | props={np.mean(n_props):4.1f} | recall@0.5={100*rec:5.1f}%"
            )
        results[ds] = ds_res

    del base_amg, fast_l32, fast_l16, fast_s16
    return results, sam_l, sam_s


def bench_streaming_video(root: str, sam_l, sam_s, encoder: SharedDINOv3Encoder, n_frames: int = 25) -> Dict:
    """
    Experiment A2: Real YCB-V Continuous Video Streaming Tracking (Scene 000048).
    Tests BOTH:
      1. Multi-object scene tracking (M=5 objects simultaneously) with SAM2.1-L/S/Tiny + DINOv3-L/B
      2. Active grasp-target robotic visual servoing (M=1 target object) -> real closed-loop Hz!
    """
    print("\n=== [Exp A2] Real YCB-V Continuous Video Streaming Tracking (Scene 000048) ===")
    ds = "ycbv"
    ds_dir = osp.join(root, "datasets", ds)
    tpl_dir = osp.join(root, "datasets", "templates_pyrender", ds)
    cad = cad_dir(ds_dir, ds)
    models_info = load_models_info(ds_dir, ds)
    reader = SceneReader(ds_dir, ds)
    cams = reader._scene_json(48, "scene_camera")
    im_ids = sorted(int(k) for k in cams.keys())[:n_frames]

    sam_t = load_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2_repo/checkpoints/sam2.1_hiera_tiny.pt", "cuda")
    enc_b = SharedDINOv3Encoder(
        model_name="dinov3_vitb16",
        weights="./dinov3_repo/weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
        layers=(9,),
        device="cuda",
        amp=True,
    )

    renderer = ObjectRenderer(cad, ds)
    sym_mgr = SymmetryGroupManager(models_info=models_info)
    decoupled_rgbd = DepthSilhouetteDecoupledRefiner(DecoupledRefineConfig(sil_weight=0.30, use_rgbd=True, depth_weight=0.30))
    decoupled_rgb = DepthSilhouetteDecoupledRefiner(DecoupledRefineConfig(sil_weight=0.35, use_rgbd=False))

    bank_l448 = TemplateBank(ds, cad, tpl_dir, models_info, "auto42", encoder, renderer, crop_size=448, device="cuda")
    bank_b336 = TemplateBank(ds, cad, tpl_dir, models_info, "auto42", enc_b, renderer, crop_size=336, device="cuda")

    gts0 = _load_gt_masks(reader, 48, im_ids[0])
    obj_ids_all = sorted({g["obj_id"] for g in gts0})
    for oid in obj_ids_all:
        e1 = bank_l448.get(oid)
        bank_b336.get(oid)
        renderer.render(oid, e1["poses"][0].cpu().numpy(), e1["K"][0].cpu().numpy(), (448, 448))

    dets_all = load_detections(osp.join(root, "results", "seg_exps", default_prediction_filename(ds)))
    out = {}

    run_specs = [
        # (label, sam_m, enc_m, bank_m, crop_s, use_rgbd, single_target_oid)
        ("M5_sam2L_dinoL448_rgb",  sam_l, encoder, bank_l448, 448, False, None),
        ("M5_sam2S_dinoL448_rgbd", sam_s, encoder, bank_l448, 448, True,  None),
        ("M5_sam2T_dinoB336_rgbd", sam_t, enc_b,   bank_b336, 336, True,  None),
        ("M1_sam2T_dinoB336_rgb",  sam_t, enc_b,   bank_b336, 336, False, obj_ids_all[0]),
        ("M1_sam2T_dinoB336_rgbd", sam_t, enc_b,   bank_b336, 336, True,  obj_ids_all[0]),
    ]

    for label, sam_m, enc_m, bank_m, crop_s, use_rgbd, single_oid in run_specs:
        active_oids = [single_oid] if single_oid is not None else obj_ids_all
        tracker = SAM2StreamingTracker(sam_m, amp=True, max_non_cond_mem=3)
        cfg = BatchedPoseConfig(
            crop_size=crop_s, n_hyp=3, refine_iters=2, batch_refine=True, pnp_workers=6,
            stream_refine_iters=1, stream_min_fm=0.26, stream_min_inliers=6,
            use_symmetry_diversity=True, use_decoupled_refine=True, decoupled_use_rgbd=use_rgbd,
        )
        est = BatchedPoseEstimator(
            enc_m, bank_m, renderer, cfg, device="cuda",
            symmetry_manager=sym_mgr,
            decoupled_refiner=decoupled_rgbd if use_rgbd else decoupled_rgb,
        )
        quick = QuickEval(ds_dir, ds)

        rgb0 = load_rgb_uint8(reader.image_path(48, im_ids[0]))
        K0 = reader.K(48, im_ids[0])
        d0 = _load_depth_mm(reader, 48, im_ids[0]) if use_rgbd else None

        init_dets = []
        dets0_raw = dets_all.get((48, im_ids[0]), [])
        for tid, oid in enumerate(active_oids):
            cands = sorted([d for d in dets0_raw if int(d["category_id"]) == oid], key=lambda x: -float(x["score"]))
            if cands:
                init_dets.append({"track_id": tid, "obj_id": oid, "mask": det_mask(cands[0]), "score": float(cands[0]["score"])})

        init_masks_t = torch.stack([torch.from_numpy(d["mask"]) for d in init_dets], dim=0).cuda()
        tracker.init_tracks(rgb0, init_masks_t, [{"track_id": d["track_id"], "obj_id": d["obj_id"], "score": d["score"]} for d in init_dets])

        t0 = time.perf_counter()
        poses0 = est.estimate_image(rgb0, K0, init_dets, depth_mm=d0)
        torch.cuda.synchronize()
        kf_pose_ms = (time.perf_counter() - t0) * 1000.0

        prev_poses = {d["track_id"]: (p["R"], p["t"]) for d, p in zip(init_dets, poses0) if p is not None}
        quick.add_image(48, im_ids[0], K0, rgb0.shape[1], {oid: 1 for oid in active_oids}, [p for p in poses0 if p is not None], reader.gt(48, im_ids[0]))

        track_seg_ms, track_pose_ms, track_tot_ms = [], [], []
        pure_track_tot_ms = []  # frames where 100% objects stayed in warm streaming path
        mask_ious, z_errs, rot_errs = [], [], []
        n_tracked, n_fallback_reinit = 0, 0

        for im_id in im_ids[1:]:
            rgb = load_rgb_uint8(reader.image_path(48, im_id))
            K = reader.K(48, im_id)
            depth = _load_depth_mm(reader, 48, im_id) if use_rgbd else None
            gts_m = _load_gt_masks(reader, 48, im_id)
            gt_by_oid = {g["obj_id"]: g for g in gts_m}

            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            tr = tracker.track_frame(rgb)
            torch.cuda.synchronize()
            ts1 = time.perf_counter()

            cur_dets = []
            for idx_m, meta in enumerate(tracker.track_meta):
                m_np = tr["masks"][idx_m].detach().cpu().numpy().astype(bool)
                if m_np.sum() < 50:
                    continue
                cur_dets.append({"track_id": meta["track_id"], "obj_id": meta["obj_id"], "mask": m_np, "score": meta["score"]})
                if meta["obj_id"] in gt_by_oid:
                    mask_ious.append(_mask_iou(m_np, gt_by_oid[meta["obj_id"]]["mask"]))

            poses = est.estimate_streaming_frame(rgb, K, cur_dets, prev_poses, depth_mm=depth)
            torch.cuda.synchronize()
            ts2 = time.perf_counter()

            seg_ms = (ts1 - ts0) * 1000.0
            pose_ms = (ts2 - ts1) * 1000.0
            tot_ms = (ts2 - ts0) * 1000.0
            track_seg_ms.append(seg_ms)
            track_pose_ms.append(pose_ms)
            track_tot_ms.append(tot_ms)

            valid_ests = []
            all_warm = True
            for d, p in zip(cur_dets, poses):
                if p is None:
                    all_warm = False
                    continue
                prev_poses[d["track_id"]] = (p["R"], p["t"])
                valid_ests.append(p)
                if p.get("tracked", False):
                    n_tracked += 1
                else:
                    n_fallback_reinit += 1
                    all_warm = False
                if p["obj_id"] in gt_by_oid:
                    g = gt_by_oid[p["obj_id"]]
                    rot_errs.append(sym_mgr.sym_rot_err_deg(p["obj_id"], p["R"], g["R"]))
                    z_errs.append(abs(float((p["t"][2] - g["t"][2]) / g["t"][2])) * 100.0)
            if all_warm and valid_ests:
                pure_track_tot_ms.append(tot_ms)

            quick.add_image(48, im_id, K, rgb.shape[1], {oid: 1 for oid in active_oids}, valid_ests, reader.gt(48, im_id))

        qsum = quick.summary()
        mean_seg = float(np.mean(track_seg_ms))
        mean_pose = float(np.mean(track_pose_ms))
        mean_tot = float(np.mean(track_tot_ms))
        pure_tot = float(np.mean(pure_track_tot_ms)) if pure_track_tot_ms else mean_tot
        out[label] = {
            "n_frames": len(im_ids),
            "n_objects": len(active_oids),
            "keyframe_pose_ms": round(kf_pose_ms, 1),
            "track_sam2_ms": round(mean_seg, 2),
            "track_pose_ms": round(mean_pose, 2),
            "track_total_ms": round(mean_tot, 2),
            "track_fps": round(1000.0 / max(mean_tot, 1e-3), 2),
            "pure_warm_total_ms": round(pure_tot, 2),
            "pure_warm_fps": round(1000.0 / max(pure_tot, 1e-3), 2),
            "mean_mask_iou": round(float(np.mean(mask_ious)) if mask_ious else 0.0, 4),
            "tracked_ratio": round(n_tracked / max(n_tracked + n_fallback_reinit, 1), 4),
            "AR_mssd": round(qsum["AR_mssd"], 4),
            "AR_mspd": round(qsum["AR_mspd"], 4),
            "AR_mean2": round(qsum["AR_mean2"], 4),
            "recall_mssd_0.1": round(qsum["recall_mssd_0.1"], 4),
            "sym_rot_lt15": round(float(np.mean(np.array(rot_errs) < 15.0)) if rot_errs else 0.0, 4),
            "z_err_abs_med_pct": round(float(np.median(z_errs)) if z_errs else 0.0, 2),
        }
        print(
            f"  [{label:22s}] sam2={mean_seg:5.1f}ms pose={mean_pose:5.1f}ms "
            f"tot={mean_tot:5.1f}ms ({1000.0/mean_tot:5.1f} Hz | warm={1000.0/pure_tot:5.1f} Hz, keep={100*out[label]['tracked_ratio']:4.0f}%) "
            f"| mIoU={np.mean(mask_ious):.3f} | AR_mssd={qsum['AR_mssd']:.3f} AR_mspd={qsum['AR_mspd']:.3f} @0.1={qsum['recall_mssd_0.1']:.3f} | |Z|={np.median(z_errs):.2f}%"
        )
        est.close()

    del sam_t, enc_b
    renderer.close()
    return out


def bench_stage2_ab_bop(root: str, encoder: SharedDINOv3Encoder) -> Dict:
    """
    Experiment A3 + B1: Head-to-head BOP Stage-2 benchmark comparing:
    - Baseline Free6D (coarse & unbatched refine)
    - Dir-A (Batched multi-hyp refine + threaded PnP)
    - Dir-A+B (RGB Decoupled + Symmetry Diversity)
    - Dir-A+B (RGB-D Decoupled + Symmetry Diversity)
    Plus dedicated evaluation of YCB-V Symmetric Group (incl. obj 16) and T-LESS obj 8 filter!
    """
    print("\n=== [Exp A3 & B1] Stage-2 Batched Speedup + Direction B Symmetry & Depth-Silhouette Decoupling ===")
    dataset_specs = [
        ("ycbv", 22, 40),    # 40 images + 20 obj16 images across all 12 scenes (~250 instances)
        ("tless", 28, 35),   # 35 images across 20 scenes (~220 instances, 27/30 SYM)
        ("icbin", 7, 20),    # 20 images (~240 instances, heavy bin-picking clutter)
    ]
    YCBV_SYM_IDS = {13, 16, 19, 20, 21}  # exact BOP discrete/continuous symmetric YCB-V objects

    all_results = {}
    for ds, stride, max_im in dataset_specs:
        ds_dir = osp.join(root, "datasets", ds)
        tpl_dir = osp.join(root, "datasets", "templates_pyrender", ds)
        cad = cad_dir(ds_dir, ds)
        models_info = load_models_info(ds_dir, ds)
        targets = load_targets(ds_dir)
        dets_all = load_detections(osp.join(root, "results", "seg_exps", default_prediction_filename(ds)))
        reader = SceneReader(ds_dir, ds)
        images = sorted(targets)[::stride][:max_im]
        # For ycbv, also make sure we include extra obj 16 images if sparse
        if ds == "ycbv":
            obj16_imgs = [im for im in sorted(targets) if 16 in targets[im]][::3][:25]
            images = sorted(set(images) | set(obj16_imgs))

        renderer = ObjectRenderer(cad, ds)
        bank = TemplateBank(ds, cad, tpl_dir, models_info, "auto42", encoder, renderer, crop_size=448, device="cuda")
        sym_mgr = SymmetryGroupManager(models_info=models_info)

        obj_ids = sorted({oid for im in images for oid in targets[im]})
        for oid in obj_ids:
            entry = bank.get(oid)
            renderer.render(oid, entry["poses"][0].cpu().numpy(), entry["K"][0].cpu().numpy(), (448, 448))

        # Preload images & dets for exact identical input across all methods
        preloaded = []
        for sc, im in images:
            rgb = load_rgb_uint8(reader.image_path(sc, im))
            K = reader.K(sc, im)
            d_mm = _load_depth_mm(reader, sc, im)
            gts = reader.gt(sc, im)
            t_img = targets[(sc, im)]
            d_img = dets_all.get((sc, im), [])
            dets = []
            for oid, cnt in t_img.items():
                cands = sorted([d for d in d_img if int(d["category_id"]) == oid], key=lambda x: -float(x["score"]))
                for d in cands[:cnt]:
                    dets.append({"obj_id": oid, "mask": det_mask(d), "score": float(d["score"])})
            preloaded.append((sc, im, rgb, K, d_mm, t_img, dets, gts))

        dec_rgb_noz = DepthSilhouetteDecoupledRefiner(
            DecoupledRefineConfig(rgb_sil_weight=0.0, rgb_edge_weight=0.0, use_rgbd=False, enable_rgb_z_lock=False)
        )
        dec_rgb_z = DepthSilhouetteDecoupledRefiner(
            DecoupledRefineConfig(rgb_sil_weight=0.0, rgb_edge_weight=0.0, use_rgbd=False, enable_rgb_z_lock=True)
        )
        dec_rgbd = DepthSilhouetteDecoupledRefiner(
            DecoupledRefineConfig(sil_weight=0.30, edge_weight=0.15, use_rgbd=True, depth_weight=0.30, enable_rgb_z_lock=False)
        )

        modes = [
            ("baseline_coarse", "orig", PoseConfig(n_hyp=1, refine_iters=0), False, False, None),
            ("baseline_refine", "orig", PoseConfig(n_hyp=3, refine_iters=2), False, False, None),
            ("dirA_batched_refine", "batched", BatchedPoseConfig(n_hyp=3, refine_iters=2, batch_refine=True, pnp_workers=6), False, False, None),
            ("dirAB_rgb_decoupled", "batched", BatchedPoseConfig(n_hyp=3, refine_iters=2, batch_refine=True, pnp_workers=6, use_symmetry_diversity=False, use_decoupled_refine=True, decoupled_use_rgbd=False), False, False, dec_rgb_noz),
            ("dirAB_rgb_decoupled_zlock", "batched", BatchedPoseConfig(n_hyp=3, refine_iters=2, batch_refine=True, pnp_workers=6, use_symmetry_diversity=False, use_decoupled_refine=True, decoupled_use_rgbd=False), False, False, dec_rgb_z),
            ("dirAB_rgbd_decoupled", "batched", BatchedPoseConfig(n_hyp=3, refine_iters=2, batch_refine=True, pnp_workers=6, use_symmetry_diversity=True, use_decoupled_refine=True, decoupled_use_rgbd=True), True, False, dec_rgbd),
        ]
        if ds == "tless":
            modes.append(
                ("dirAB_rgb_plus_maskgate", "batched", BatchedPoseConfig(n_hyp=3, refine_iters=2, batch_refine=True, pnp_workers=6, use_symmetry_diversity=False, use_decoupled_refine=True, decoupled_use_rgbd=False), False, True, dec_rgb_noz)
            )

        ds_out = {}
        for mname, kind, cfg, pass_depth, use_gate, dec_ref in modes:
            if kind == "orig":
                est = PoseEstimator(encoder, bank, renderer, cfg, device="cuda")
            else:
                est = BatchedPoseEstimator(
                    encoder, bank, renderer, cfg, device="cuda",
                    symmetry_manager=sym_mgr,
                    decoupled_refiner=dec_ref,
                )
            quick = QuickEval(ds_dir, ds)
            quick_sym = QuickEval(ds_dir, ds) if ds == "ycbv" else None
            quick_o16 = QuickEval(ds_dir, ds) if ds == "ycbv" else None

            times_ms = []
            sym_z_signed, sym_z_abs, sym_rot_all = [], [], []
            o16_z_signed, o16_rot = [], []
            n_est_total = 0

            for sc, im, rgb, K, d_mm, t_img, dets, gts in preloaded:
                cur_dets = (
                    filter_stage1_detections(
                        dets, rgb.shape[:2], min_score=0.0, max_area_frac=0.65, min_area_px=120, min_compactness=0.02
                    )
                    if use_gate
                    else dets
                )
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if kind == "orig":
                    res = est.estimate_image(rgb, K, cur_dets)
                else:
                    res = est.estimate_image(rgb, K, cur_dets, depth_mm=d_mm if pass_depth else None)
                torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)

                valid_r = [r for r in res if r is not None]
                n_est_total += len(valid_r)
                quick.add_image(sc, im, K, rgb.shape[1], t_img, valid_r, gts)

                if ds == "ycbv":
                    sym_t = {k: v for k, v in t_img.items() if k in YCBV_SYM_IDS}
                    if sym_t:
                        quick_sym.add_image(sc, im, K, rgb.shape[1], sym_t, [r for r in valid_r if r["obj_id"] in YCBV_SYM_IDS], gts)
                    if 16 in t_img:
                        quick_o16.add_image(sc, im, K, rgb.shape[1], {16: t_img[16]}, [r for r in valid_r if r["obj_id"] == 16], gts)

                    # Match to nearest GT for signed Z & symmetry rot stats
                    for r in valid_r:
                        oid = r["obj_id"]
                        gt_same = [g for g in gts if g["obj_id"] == oid]
                        if not gt_same:
                            continue
                        g = min(gt_same, key=lambda x: np.linalg.norm(x["t"] - r["t"]))
                        srot = sym_mgr.sym_rot_err_deg(oid, r["R"], g["R"])
                        zrel = float((r["t"][2] - g["t"][2]) / g["t"][2]) * 100.0
                        if oid in YCBV_SYM_IDS:
                            sym_rot_all.append(srot)
                            sym_z_signed.append(zrel)
                            sym_z_abs.append(abs(zrel))
                        if oid == 16:
                            o16_rot.append(srot)
                            o16_z_signed.append(zrel)

            qsum = quick.summary()
            pose_ms = float(np.mean(times_ms))
            timers_ms = {k: round(v * 1000.0 / max(len(preloaded), 1), 1) for k, v in est.timers.items()}
            entry_out = {
                "n_images": len(preloaded),
                "n_estimates": n_est_total,
                "pose_ms": round(pose_ms, 1),
                "timers_ms": timers_ms,
                "AR_mssd": round(qsum["AR_mssd"], 4),
                "AR_mspd": round(qsum["AR_mspd"], 4),
                "AR_mean2": round(qsum["AR_mean2"], 4),
                "recall_mssd_0.1": round(qsum["recall_mssd_0.1"], 4),
            }
            if ds == "ycbv":
                qsym = quick_sym.summary()
                qo16 = quick_o16.summary()
                entry_out["ycbv_sym"] = {
                    "AR_mssd": round(qsym["AR_mssd"], 4),
                    "AR_mspd": round(qsym["AR_mspd"], 4),
                    "recall_mssd_0.1": round(qsym["recall_mssd_0.1"], 4),
                    "sym_rot_lt15": round(float(np.mean(np.array(sym_rot_all) < 15.0)) if sym_rot_all else 0.0, 4),
                    "z_signed_med_pct": round(float(np.median(sym_z_signed)) if sym_z_signed else 0.0, 2),
                    "z_abs_med_pct": round(float(np.median(sym_z_abs)) if sym_z_abs else 0.0, 2),
                    "depth_dom_frac": round(
                        float(np.mean((np.array(sym_rot_all) < 15.0) & (np.array(sym_z_abs) >= 5.0))) if sym_rot_all else 0.0, 4
                    ),
                }
                entry_out["ycbv_obj16"] = {
                    "n": len(o16_rot),
                    "AR_mssd": round(qo16["AR_mssd"], 4),
                    "recall_mssd_0.1": round(qo16["recall_mssd_0.1"], 4),
                    "z_signed_med_pct": round(float(np.median(o16_z_signed)) if o16_z_signed else 0.0, 2),
                    "sym_rot_lt15": round(float(np.mean(np.array(o16_rot) < 15.0)) if o16_rot else 0.0, 4),
                }
            ds_out[mname] = entry_out
            extra = ""
            if ds == "ycbv":
                s = entry_out["ycbv_sym"]
                o16 = entry_out["ycbv_obj16"]
                extra = f" | SYM MSSD={s['AR_mssd']:.3f} @0.1={s['recall_mssd_0.1']:.3f} Z={s['z_signed_med_pct']:+.2f}% DEPTH={100*s['depth_dom_frac']:.1f}% | obj16 MSSD={o16['AR_mssd']:.3f} Z={o16['z_signed_med_pct']:+.2f}%"
            print(
                f"  [{ds:5s} | {mname:24s}] pose={pose_ms:6.1f}ms (ref={timers_ms.get('refine',0.0):5.1f} pnp={timers_ms.get('pnp',0.0):4.1f}) "
                f"| AR_mssd={qsum['AR_mssd']:.3f} AR_mspd={qsum['AR_mspd']:.3f} AR2={qsum['AR_mean2']:.3f} @0.1={qsum['recall_mssd_0.1']:.3f}{extra}"
            )
            if hasattr(est, "close"):
                est.close()
        renderer.close()
        all_results[ds] = ds_out
    return all_results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="./datasets/bop23_challenge")
    p.add_argument("--out", default="outputs/next_m1_m4/bench_direction_ab.json")
    args = p.parse_args()

    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    encoder = SharedDINOv3Encoder(device="cuda", amp=True)

    s1_res, sam_l, sam_s = bench_stage1_speed(args.root, encoder, n_imgs=12)
    stream_res = bench_streaming_video(args.root, sam_l, sam_s, encoder, n_frames=25)
    del sam_l, sam_s
    torch.cuda.empty_cache()

    s2_res = bench_stage2_ab_bop(args.root, encoder)

    payload = {
        "exp_a1_stage1_speed": s1_res,
        "exp_a2_streaming_ycbv48": stream_res,
        "exp_a3_b1_stage2_bop": s2_res,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Direction A+B benchmark results to {args.out}")


if __name__ == "__main__":
    main()
