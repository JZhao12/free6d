"""
M1/M2 GPU Benchmark Suite for Direction D:
1. Exp D1: Training-Free Pose Uncertainty Calibration (AUROC / Spearman correlation with MSSD error).
2. Exp D2: Real Multi-View Active NBV Pose-Graph Fusion on T-LESS & YCB-V using real camera extrinsics
   (`cam_R_w2c / cam_t_w2c`, mathematically equivalent to Eye-in-Hand robot FK!).
3. Exp D3: Unified Custom 6D Pipeline on Procedural Complex Objects (Trapezoidal Pipe, 3D-Printed Flange,
   L-Bracket, Specular Coupling, <29mm Precision Block) + Tolerance-Warped (+2.5mm FDM) CAD Robustness!

Usage:
    python -m src.scripts.bench_direction_d [--out outputs/next_m1_m4/bench_direction_d.json]
"""
import argparse
import json
import math
import os
import os.path as osp
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from bop_toolkit_lib import inout, misc, pose_error
from scipy.stats import spearmanr

from src.dataloader.bop import load_rgb_uint8
from src.model.sam2 import load_sam2
from src.next.batched_refiner import BatchedPoseConfig, BatchedPoseEstimator
from src.next.custom_6d import CustomObjectSpec, UnifiedCustom6DPipeline
from src.next.decoupled_refine import DecoupledRefineConfig, DepthSilhouetteDecoupledRefiner
from src.next.multiview_fusion import (
    MultiViewPoseGraphFuser,
    ViewObservation,
    invert_se3,
    relative_camera_transform,
)
from src.next.shared_features import SharedDINOv3Encoder
from src.next.symmetry import SymmetryGroupManager
from src.next.uncertainty import TrainingFreePoseUncertainty
from src.pose.bop_io import (
    SceneReader,
    cad_dir,
    det_mask,
    load_detections,
    load_models_info,
    load_targets,
)
from src.pose.estimator import _np64, _pose_matrix
from src.pose.geometry import (
    backproject_to_model,
    box_to_square_crop,
    crop_intrinsics,
    crop_resize,
    mask_to_box,
    normalize_rgb,
    patch_centers,
    patch_pool_mask,
    patch_pool_xyz,
)
from src.pose.matching import mutual_nn
from src.pose.render import ObjectRenderer
from src.pose.templates import TemplateBank
from src.robot.interfaces import SyntheticTabletopCamera
from src.robot.transforms import make_se3
from src.utils.bop_meta import default_prediction_filename


def _compute_auroc(scores: np.ndarray, binary_labels: np.ndarray) -> float:
    """Pure numpy/scipy AUROC: `binary_labels == 1` means failure (higher uncertainty expected)."""
    pos = scores[binary_labels == 1]
    neg = scores[binary_labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


@torch.no_grad()
def _extract_corresp_in_full_image(
    rgb: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    obj_id: int,
    R_init: np.ndarray,
    t_init: np.ndarray,
    encoder: SharedDINOv3Encoder,
    renderer,
    crop_size: int = 448,
    crop_pad: float = 1.1,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract mutual-NN 2D-3D correspondences (in FULL image pixels & model mm) around a view pose."""
    box = mask_to_box(mask)
    if box is None:
        return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0,))
    crop = box_to_square_crop(box, crop_pad)
    left, top, side = crop
    S = crop_size
    K_c = crop_intrinsics(K, left, top, side, S)

    rgb_r, depth_r = renderer.render(obj_id, _pose_matrix(R_init, t_init), K_c, (S, S))
    depth_t = torch.from_numpy(depth_r).to(device)
    r_mask = depth_t > 0
    if int(r_mask.sum()) < 64:
        return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0,))

    img_t = normalize_rgb(torch.from_numpy(np.ascontiguousarray(rgb)).to(device))
    m_t = torch.from_numpy(np.ascontiguousarray(mask)).to(device)
    m_c = crop_resize(m_t[None].float(), left, top, side, S)[0] > 0.5
    q_img = crop_resize(img_t, left, top, side, S) * m_c
    r_img = normalize_rgb(torch.from_numpy(rgb_r).to(device)) * r_mask

    feats = encoder.extract(torch.stack([q_img, r_img], dim=0))
    Fq, Fr = feats[0], feats[1]
    q_valid = patch_pool_mask(m_c) >= 0.4
    xyz_map, _ = backproject_to_model(depth_t, K_c, R_init, t_init)
    r_xyz, r_cover = patch_pool_xyz(xyz_map, r_mask)
    r_valid = r_cover >= 0.5
    if not bool(q_valid.any()) or not bool(r_valid.any()):
        return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0,))

    centers = patch_centers(S, device)
    sim = Fq[q_valid] @ Fr[r_valid].T
    dist = torch.cdist(centers[q_valid], centers[r_valid])
    sim = sim.masked_fill(dist > 0.35 * S, float("-inf"))
    ia, ib = mutual_nn(sim)
    if len(ia) < 4:
        return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0,))

    pts3d = _np64(r_xyz[r_valid][ib])
    pts2d_crop = _np64(centers[q_valid][ia])
    weights = _np64(sim[ia, ib].clamp(0.1, 1.0))
    # Map crop pixels -> full image pixels using exact geometry.py convention
    s = side / float(S)
    pts2d_full = np.stack(
        [left + (pts2d_crop[:, 0] + 0.5) * s - 0.5, top + (pts2d_crop[:, 1] + 0.5) * s - 0.5],
        axis=-1,
    )
    return pts3d, pts2d_full, weights


def bench_uncertainty_and_multiview_bop(root: str, encoder: SharedDINOv3Encoder, ds: str = "tless") -> Dict:
    """
    Exp D1 (Uncertainty Calibration) + Exp D2 (Real Multi-View Active NBV Fusion) on BOP `tless` / `ycbv`.
    Uses real BOP `cam_R_w2c / cam_t_w2c` camera extrinsics to select NBV partner views 20-50 deg away!
    """
    print(f"\n=== [Exp D1 & D2] Uncertainty Calibration & Real Multi-View NBV Fusion ({ds}) ===")
    ds_dir = osp.join(root, "datasets", ds)
    tpl_dir = osp.join(root, "datasets", "templates_pyrender", ds)
    cad = cad_dir(ds_dir, ds)
    eval_dir = osp.join(ds_dir, "models_eval")
    models_info = load_models_info(ds_dir, ds)
    eval_info = {int(k): v for k, v in json.load(open(osp.join(eval_dir, "models_info.json"))).items()}
    targets = load_targets(ds_dir)
    dets_all = load_detections(osp.join(root, "results", "seg_exps", default_prediction_filename(ds)))
    reader = SceneReader(ds_dir, ds)

    # Pick 5 diverse scenes (for tless: scenes 1..5; for ycbv: scenes 48..52)
    all_scenes = sorted({sc for sc, _ in targets})[:5]
    renderer = ObjectRenderer(cad, ds)
    bank = TemplateBank(ds, cad, tpl_dir, models_info, "auto42", encoder, renderer, crop_size=448, device="cuda")
    sym_mgr = SymmetryGroupManager(models_info=models_info)
    dec_rgb = DepthSilhouetteDecoupledRefiner(DecoupledRefineConfig(sil_weight=0.35, use_rgbd=False))
    uq_eval = TrainingFreePoseUncertainty(nbv_threshold=0.42, symmetry_manager=sym_mgr)
    fuser = MultiViewPoseGraphFuser()

    cfg = BatchedPoseConfig(
        n_hyp=3, refine_iters=2, batch_refine=True, pnp_workers=6,
        use_symmetry_diversity=True, use_decoupled_refine=True,
    )
    est = BatchedPoseEstimator(encoder, bank, renderer, cfg, device="cuda", symmetry_manager=sym_mgr, decoupled_refiner=dec_rgb)

    # Load eval meshes & symmetries for exact MSSD
    eval_pts, eval_syms = {}, {}

    def _get_eval(oid):
        if oid not in eval_pts:
            eval_pts[oid] = inout.load_ply(osp.join(eval_dir, f"obj_{oid:06d}.ply"))["pts"]
            eval_syms[oid] = misc.get_symmetry_transformations(eval_info[oid], 0.01)
        return eval_pts[oid], eval_syms[oid], float(eval_info[oid]["diameter"])

    def _cam_w2c(sc, im):
        c = reader._scene_json(sc, "scene_camera")[str(im)]
        R = np.asarray(c["cam_R_w2c"], dtype=np.float64).reshape(3, 3)
        t = np.asarray(c["cam_t_w2c"], dtype=np.float64).reshape(3)
        return make_se3(R, t)

    # Per-scene single-view estimation on sampled frames (10 frames/scene -> 50 views)
    u_vals, mssd_vals, fail_flags = [], [], []
    sv_mssd_list, mv2_mssd_list, mv3_mssd_list = [], [], []
    sv_trans_list, mv2_trans_list, mv3_trans_list = [], [], []
    sv_rot_list, mv2_rot_list, mv3_rot_list = [], [], []
    uncertain_sv_fail, uncertain_mv_recovered = 0, 0

    for sc in all_scenes:
        sc_imgs = sorted([im for s, im in targets if s == sc])
        sample_ims = sc_imgs[:: max(1, len(sc_imgs) // 10)][:10]
        # Onboard objects in this scene
        sc_oids = sorted({oid for im in sample_ims for oid in targets[(sc, im)]})
        for oid in sc_oids:
            entry = bank.get(oid)
            renderer.render(oid, entry["poses"][0].cpu().numpy(), entry["K"][0].cpu().numpy(), (448, 448))

        # Run single-view estimation for all sampled frames in this scene
        frame_cache = {}
        for im in sample_ims:
            rgb = load_rgb_uint8(reader.image_path(sc, im))
            K = reader.K(sc, im)
            T_w2c = _cam_w2c(sc, im)
            gts = reader.gt(sc, im)
            t_img = targets[(sc, im)]
            d_img = dets_all.get((sc, im), [])
            dets = []
            for oid, cnt in t_img.items():
                # Keep uniquely identifiable single-instance objects for clean cross-view object association
                if cnt != 1:
                    continue
                cands = sorted([d for d in d_img if int(d["category_id"]) == oid], key=lambda x: -float(x["score"]))
                if cands:
                    dets.append({"obj_id": oid, "mask": det_mask(cands[0]), "score": float(cands[0]["score"])})
            res = est.estimate_image(rgb, K, dets, return_diagnostics=True)
            per_oid = {}
            for d, r in zip(dets, res):
                if r is None:
                    continue
                u_rep = uq_eval.evaluate(r)
                per_oid[r["obj_id"]] = {"det": d, "res": r, "u": u_rep}
            frame_cache[im] = {"rgb": rgb, "K": K, "T_w2c": T_w2c, "gts": gts, "per_oid": per_oid}

        # Evaluate Exp D1 (uncertainty calibration) and Exp D2 (Active NBV 2-view & 3-view fusion)
        for im0 in sample_ims:
            fc0 = frame_cache[im0]
            cam0_pos = invert_se3(fc0["T_w2c"])[:3, 3]  # world coords (mm)
            for oid, item0 in fc0["per_oid"].items():
                gt0_list = [g for g in fc0["gts"] if g["obj_id"] == oid and g["visib_fract"] >= 0.1]
                if len(gt0_list) != 1:
                    continue
                gt0 = gt0_list[0]
                pts, syms, dia = _get_eval(oid)
                r0 = item0["res"]
                u0 = item0["u"]
                e_sv = float(pose_error.mssd(r0["R"], r0["t"].reshape(3, 1), gt0["R"], gt0["t"].reshape(3, 1), pts, syms) / dia)
                rot_sv = sym_mgr.sym_rot_err_deg(oid, r0["R"], gt0["R"])
                tr_sv = float(np.linalg.norm(r0["t"] - gt0["t"]))

                u_vals.append(u0.total_u)
                mssd_vals.append(e_sv)
                fail_flags.append(int(e_sv >= 0.15))

                # Find NBV partner views in the same scene with 18-55 deg camera baseline around target!
                obj_world = invert_se3(fc0["T_w2c"])[:3, :3] @ gt0["t"] + cam0_pos
                v0 = cam0_pos - obj_world
                v0 /= max(np.linalg.norm(v0), 1e-6)

                partners = []
                for imk in sample_ims:
                    if imk == im0 or oid not in frame_cache[imk]["per_oid"]:
                        continue
                    camk_pos = invert_se3(frame_cache[imk]["T_w2c"])[:3, 3]
                    vk = camk_pos - obj_world
                    vk /= max(np.linalg.norm(vk), 1e-6)
                    ang = math.degrees(math.acos(np.clip(float(np.dot(v0, vk)), -1.0, 1.0)))
                    if 15.0 <= ang <= 65.0:
                        # Prefer views near optimal 32-deg parallax (matching ActiveNBVPlanner tilt!)
                        partners.append((abs(ang - 32.0), imk))
                partners.sort(key=lambda x: x[0])
                if not partners:
                    continue

                # Step A: First select the symmetry-consistent multi-view consensus seed in cam0
                # (prevents mixing incompatible symmetry clones G_a vs G_b across partner views!)
                raw_views = [
                    ViewObservation(
                        K=fc0["K"], T_camk_from_cam0=np.eye(4), pose_R=r0["R"], pose_t=r0["t"],
                        mask=item0["det"]["mask"], confidence=max(0.15, 1.0 - u0.total_u),
                    )
                ]
                partner_meta = [(fc0, item0, np.eye(4))]
                for _, imk in partners[:2]:
                    fck = frame_cache[imk]
                    itk = fck["per_oid"][oid]
                    rk = itk["res"]
                    uk = itk["u"]
                    T_rel = relative_camera_transform(fc0["T_w2c"], fck["T_w2c"])
                    raw_views.append(
                        ViewObservation(
                            K=fck["K"], T_camk_from_cam0=T_rel, pose_R=rk["R"], pose_t=rk["t"],
                            mask=itk["det"]["mask"], confidence=max(0.15, 1.0 - uk.total_u),
                        )
                    )
                    partner_meta.append((fck, itk, T_rel))

                def _fuse_consistent(k_views: int):
                    # 1. Pick consensus seed pose in cam0 via multi-view silhouette IoU
                    seed_out = fuser.fuse(raw_views[:k_views], renderer=renderer, obj_id=oid)
                    T_seed0 = _pose_matrix(seed_out["R"], seed_out["t"])
                    # 2. Re-extract every view's 2D-3D correspondences in the SAME canonical symmetry frame!
                    cons_views = []
                    for vi in range(k_views):
                        fci, iti, T_rel_i = partner_meta[vi]
                        T_i = T_rel_i @ T_seed0
                        p3_i, p2_i, w_i = _extract_corresp_in_full_image(
                            fci["rgb"], iti["det"]["mask"], fci["K"], oid, T_i[:3, :3], T_i[:3, 3], encoder, renderer
                        )
                        cons_views.append(
                            ViewObservation(
                                K=fci["K"], T_camk_from_cam0=T_rel_i,
                                pose_R=T_i[:3, :3], pose_t=T_i[:3, 3],
                                pts3d=p3_i, pts2d=p2_i, weights=w_i,
                                mask=iti["det"]["mask"], confidence=raw_views[vi].confidence,
                            )
                        )
                    return fuser.fuse(cons_views, extra_seed_poses_cam0=[(seed_out["R"], seed_out["t"])], renderer=renderer, obj_id=oid)

                fused2 = _fuse_consistent(2)
                e_mv2 = float(pose_error.mssd(fused2["R"], fused2["t"].reshape(3, 1), gt0["R"], gt0["t"].reshape(3, 1), pts, syms) / dia)
                rot_mv2 = sym_mgr.sym_rot_err_deg(oid, fused2["R"], gt0["R"])
                tr_mv2 = float(np.linalg.norm(fused2["t"] - gt0["t"]))

                if len(raw_views) >= 3:
                    fused3 = _fuse_consistent(3)
                    e_mv3 = float(pose_error.mssd(fused3["R"], fused3["t"].reshape(3, 1), gt0["R"], gt0["t"].reshape(3, 1), pts, syms) / dia)
                    rot_mv3 = sym_mgr.sym_rot_err_deg(oid, fused3["R"], gt0["R"])
                    tr_mv3 = float(np.linalg.norm(fused3["t"] - gt0["t"]))
                else:
                    e_mv3, rot_mv3, tr_mv3 = e_mv2, rot_mv2, tr_mv2

                sv_mssd_list.append(e_sv)
                mv2_mssd_list.append(e_mv2)
                mv3_mssd_list.append(e_mv3)
                sv_trans_list.append(tr_sv)
                mv2_trans_list.append(tr_mv2)
                mv3_trans_list.append(tr_mv3)
                sv_rot_list.append(rot_sv)
                mv2_rot_list.append(rot_mv2)
                mv3_rot_list.append(rot_mv3)

                if u0.needs_nbv and e_sv >= 0.15:
                    uncertain_sv_fail += 1
                    if e_mv3 < 0.15:
                        uncertain_mv_recovered += 1

    est.close()
    renderer.close()

    def _ar_mssd(arr):
        a = np.asarray(arr, dtype=np.float64)
        if len(a) == 0:
            return 0.0
        return float(np.mean([(a < th).mean() for th in np.arange(1, 11) * 0.05]))

    u_arr = np.asarray(u_vals)
    m_arr = np.asarray(mssd_vals)
    f_arr = np.asarray(fail_flags)
    auroc = _compute_auroc(u_arr, f_arr)
    rho = float(spearmanr(u_arr, m_arr).statistic) if len(u_arr) > 3 else 0.0

    res = {
        "dataset": ds,
        "uncertainty_calibration": {
            "n_instances": int(len(u_arr)),
            "auroc_failure_mssd0.15": round(auroc, 4),
            "spearman_u_vs_mssd": round(rho, 4),
            "confident_mssd_lt0.15": round(float((m_arr[u_arr < 0.42] < 0.15).mean()) if (u_arr < 0.42).any() else 0.0, 4),
            "uncertain_mssd_lt0.15": round(float((m_arr[u_arr >= 0.42] < 0.15).mean()) if (u_arr >= 0.42).any() else 0.0, 4),
            "nbv_trigger_rate": round(float((u_arr >= 0.42).mean()) if len(u_arr) else 0.0, 4),
        },
        "multiview_nbv_fusion": {
            "n_eval_pairs": int(len(sv_mssd_list)),
            "single_view": {
                "AR_mssd": round(_ar_mssd(sv_mssd_list), 4),
                "recall_mssd_0.1": round(float((np.asarray(sv_mssd_list) < 0.1).mean()) if sv_mssd_list else 0.0, 4),
                "sym_rot_lt15": round(float((np.asarray(sv_rot_list) < 15.0).mean()) if sv_rot_list else 0.0, 4),
                "trans_err_med_mm": round(float(np.median(sv_trans_list)) if sv_trans_list else 0.0, 2),
            },
            "nbv_2view": {
                "AR_mssd": round(_ar_mssd(mv2_mssd_list), 4),
                "recall_mssd_0.1": round(float((np.asarray(mv2_mssd_list) < 0.1).mean()) if mv2_mssd_list else 0.0, 4),
                "sym_rot_lt15": round(float((np.asarray(mv2_rot_list) < 15.0).mean()) if mv2_rot_list else 0.0, 4),
                "trans_err_med_mm": round(float(np.median(mv2_trans_list)) if mv2_trans_list else 0.0, 2),
            },
            "nbv_3view": {
                "AR_mssd": round(_ar_mssd(mv3_mssd_list), 4),
                "recall_mssd_0.1": round(float((np.asarray(mv3_mssd_list) < 0.1).mean()) if mv3_mssd_list else 0.0, 4),
                "sym_rot_lt15": round(float((np.asarray(mv3_rot_list) < 15.0).mean()) if mv3_rot_list else 0.0, 4),
                "trans_err_med_mm": round(float(np.median(mv3_trans_list)) if mv3_trans_list else 0.0, 2),
            },
            "uncertain_failures_seen": uncertain_sv_fail,
            "uncertain_failures_recovered_by_nbv": uncertain_mv_recovered,
            "recovery_rate": round(uncertain_mv_recovered / max(uncertain_sv_fail, 1), 4),
        },
    }
    uc = res["uncertainty_calibration"]
    mv = res["multiview_nbv_fusion"]
    print(
        f"  [Uncertainty ({ds})] AUROC={uc['auroc_failure_mssd0.15']:.3f} rho={uc['spearman_u_vs_mssd']:+.3f} "
        f"| Confident ok={100*uc['confident_mssd_lt0.15']:.1f}% vs Uncertain ok={100*uc['uncertain_mssd_lt0.15']:.1f}%"
    )
    print(
        f"  [Multi-View ({ds}, n={mv['n_eval_pairs']})] 1-View AR={mv['single_view']['AR_mssd']:.3f} (t_med={mv['single_view']['trans_err_med_mm']:.1f}mm) "
        f"-> 2-View AR={mv['nbv_2view']['AR_mssd']:.3f} (t_med={mv['nbv_2view']['trans_err_med_mm']:.1f}mm) "
        f"-> 3-View AR={mv['nbv_3view']['AR_mssd']:.3f} (t_med={mv['nbv_3view']['trans_err_med_mm']:.1f}mm) "
        f"| Failure recovery={uncertain_mv_recovered}/{uncertain_sv_fail} ({100*mv['recovery_rate']:.1f}%)"
    )
    return res


def bench_custom_complex_and_tolerant(sam_model, encoder: SharedDINOv3Encoder, asset_dir: str = "assets/complex_objects") -> Dict:
    """
    Exp D3: Unified Custom 6D Pipeline on ALL 5 procedural complex CAD objects
    (trapezoidal_pipe, flange_3dprint, l_bracket_3dprint, specular_coupling, <29mm small_precision_block)
    PLUS tolerance-warped (+2.5mm FDM) physical object tested against nominal CAD!
    """
    print("\n=== [Exp D3] Custom Complex CAD Suite + <29mm Precision Part + Tolerant (+2.5mm) CAD ===")
    with open(osp.join(asset_dir, "manifest.json")) as f:
        manifest = json.load(f)

    specs = [
        CustomObjectSpec(
            obj_id=o["obj_id"], name=o["name"], mesh_path=o["ply_path"],
            unit="mm", metallic=bool(o["metallic"]),
        )
        for o in manifest["objects"]
    ]

    t0 = time.perf_counter()
    pipe = UnifiedCustom6DPipeline(
        specs=specs, sam_model=sam_model, encoder=encoder,
        pose_cfg=BatchedPoseConfig(
            n_hyp=3, refine_iters=2, batch_refine=True, pnp_workers=6,
            use_symmetry_diversity=True, use_decoupled_refine=True, decoupled_use_rgbd=True,
            use_specular_weights=True, adaptive_thin_cover=True,
        ),
        decoupled_cfg=DecoupledRefineConfig(sil_weight=0.30, use_rgbd=True, depth_weight=0.30),
        points_per_side=16, conf_thresh=0.35, use_specular_preprocess=True, device="cuda",
    )
    onboard_s = time.perf_counter() - t0
    print(f"  Onboarded 5 custom CAD objects (with auto-symmetry + specular banks) in {onboard_s:.1f}s")

    results = {"onboard_5obj_s": round(onboard_s, 2), "objects": {}}

    # Test each object across 4 diverse tabletop poses (using nominal CAD AND tolerant CAD for obj 3)
    test_cases = [(o["obj_id"], o["name"], o["ply_path"], o["metallic"]) for o in manifest["objects"]]
    tol_var = manifest["tolerant_variant"]
    test_cases.append((3, "l_bracket_tolerant_2.5mm", tol_var["ply_path"], False))

    cam_views = [
        SyntheticTabletopCamera._look_at(np.array([0.45, -0.18, 0.36]), np.array([0.45, 0.0, 0.04])),
        SyntheticTabletopCamera._look_at(np.array([0.58, 0.14, 0.34]), np.array([0.45, 0.0, 0.04])),
        SyntheticTabletopCamera._look_at(np.array([0.33, 0.16, 0.32]), np.array([0.45, 0.0, 0.04])),
    ]

    for oid, label, mesh_path, is_metal in test_cases:
        # Place object resting on tabletop z = half height
        ext_z_m = manifest["objects"][oid - 1]["extents_mm"][2] / 1000.0
        R_obj = cv2.Rodrigues(np.array([0.0, 0.0, 0.55]))[0]
        T_obj = make_se3(R_obj, np.array([0.45, 0.0, max(0.012, 0.5 * ext_z_m)]))
        sim_cam = SyntheticTabletopCamera(
            {oid: {"mesh_path": mesh_path, "unit": "mm", "metallic": is_metal, "T_base_obj_m": T_obj}},
            hw=(480, 640), depth_noise_mm=0.8,
        )
        if is_metal:
            sim_cam.set_spotlight(np.array([0.55, -0.25, 0.45]), T_obj[:3, 3], intensity=7.5)

        rot_errs, trans_errs, z_errs, det_ok, times_ms = [], [], [], 0, []
        # For small_precision_block (oid=5, dia 23mm), position camera closer (24 cm) as in desktop inspection
        views_use = (
            [SyntheticTabletopCamera._look_at(np.array([0.45, -0.09, 0.20]), T_obj[:3, 3]),
             SyntheticTabletopCamera._look_at(np.array([0.52, 0.08, 0.19]), T_obj[:3, 3])]
            if oid == 5
            else cam_views
        )

        for T_cam in views_use:
            fr = sim_cam.capture(T_cam)
            out = pipe.detect_and_estimate(fr.rgb, fr.K, depth_mm=fr.depth_mm, use_streaming=False)
            times_ms.append(out["timings"]["end_to_end"] * 1000.0)
            gt = fr.gt_objects[0]
            matched = [p for p in out["poses"] if p is not None and int(p["obj_id"]) == oid]
            if matched:
                det_ok += 1
                p = matched[0]
                rot_errs.append(pipe.symmetry.sym_rot_err_deg(oid, p["R"], gt["R"]))
                trans_errs.append(float(np.linalg.norm(p["t"] - gt["t"])))
                z_errs.append(abs(float(p["t"][2] - gt["t"][2])))
        sim_cam.close()

        results["objects"][label] = {
            "obj_id": oid,
            "n_views": len(views_use),
            "detected_views": det_ok,
            "sym_rot_med_deg": round(float(np.median(rot_errs)) if rot_errs else 180.0, 2),
            "trans_err_med_mm": round(float(np.median(trans_errs)) if trans_errs else 999.0, 2),
            "z_err_med_mm": round(float(np.median(z_errs)) if z_errs else 999.0, 2),
            "mean_e2e_ms": round(float(np.mean(times_ms)), 1),
        }
        r = results["objects"][label]
        print(
            f"  [{label:26s}] det={r['detected_views']}/{r['n_views']} "
            f"| sym_rot={r['sym_rot_med_deg']:5.2f}deg | trans={r['trans_err_med_mm']:5.2f}mm | z={r['z_err_med_mm']:4.2f}mm | {r['mean_e2e_ms']:.0f}ms"
        )

    pipe.close()
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="./datasets/bop23_challenge")
    p.add_argument("--out", default="outputs/next_m1_m4/bench_direction_d.json")
    args = p.parse_args()
    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)

    encoder = SharedDINOv3Encoder(device="cuda", amp=True)
    d12_tless = bench_uncertainty_and_multiview_bop(args.root, encoder, ds="tless")
    d12_ycbv = bench_uncertainty_and_multiview_bop(args.root, encoder, ds="ycbv")

    sam_s = load_sam2("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2_repo/checkpoints/sam2.1_hiera_small.pt", "cuda")
    d3_custom = bench_custom_complex_and_tolerant(sam_s, encoder)

    payload = {
        "exp_d1_d2_tless": d12_tless,
        "exp_d1_d2_ycbv": d12_ycbv,
        "exp_d3_custom_complex_and_tolerant": d3_custom,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Direction D benchmark results to {args.out}")


if __name__ == "__main__":
    main()
