"""Pure-CPU unit tests for `src/scripts/build_master_bop23_results.py`."""
import json
import os
import os.path as osp
import tempfile
import unittest

from src.scripts.aggregate_m2_2_5gt import (
    DATASETS_5GT,
    METHOD_SPECS as M22_METHOD_SPECS,
    aggregate_m2_2,
)
from src.scripts.aggregate_m2_3 import (
    ABLATION_METHODS,
    DIRDMV_METHODS,
    HB_ITODD_DATASETS,
    HB_ITODD_METHODS,
    aggregate_m2_3,
)
from src.scripts.build_master_bop23_results import (
    DATASETS_7DS,
    LITERATURE_TABLE_B_PURE_RGB,
    LITERATURE_TABLE_C_RGBD,
    build_master_results,
    main as build_master_main,
    render_master_markdown,
)
from src.utils.bop_meta import split_dashed


def _write_json(path: str, obj) -> None:
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _populate_synthetic_master_workspace(tmp: str) -> dict:
    bop_root = osp.join(tmp, "bop23_challenge")
    next_bop23_dir = osp.join(tmp, "outputs", "next_bop23")
    m1_m4_dir = osp.join(tmp, "outputs", "next_m1_m4")
    website_dir = osp.join(tmp, "docs", "bop_website_scores")

    ds_targets = {
        "lmo": [{"scene_id": 2, "im_id": 1, "obj_id": 1, "inst_count": 2}],
        "tless": [{"scene_id": 1, "im_id": 1, "obj_id": 1, "inst_count": 3}],
        "tudl": [{"scene_id": 1, "im_id": 1, "obj_id": 1, "inst_count": 1}],
        "icbin": [{"scene_id": 1, "im_id": 1, "obj_id": 1, "inst_count": 4}],
        "itodd": [{"scene_id": 1, "im_id": 1, "obj_id": 2, "inst_count": 4}],
        "hb": [{"scene_id": 3, "im_id": 0, "obj_id": 1, "inst_count": 2}],
        "ycbv": [{"scene_id": 48, "im_id": 1, "obj_id": 1, "inst_count": 2}],
    }
    for ds, items in ds_targets.items():
        _write_json(osp.join(bop_root, "datasets", ds, "test_targets_bop19.json"), items)

    # 1. 5-GT & ycbv/tless pose methods
    pose_params = {
        "free6d": (0.42, 0.45, 0.41, 1.4, 0.6, None),
        "free6drefine": (0.49, None, None, None, 1.8, None),
        "dirabatched": (0.50, None, None, 0.85, 0.9, None),
        "dirabrgb": (0.51, 0.50, 0.46, 0.85, 0.95, None),
        "streamsymrgb": (0.52, 0.49, 0.45, 0.90, 1.0, None),
        "streamsymrgbd": (0.64, None, None, 0.90, 1.2, None),
        "dirdmvrgb": (0.56, None, None, 0.90, 1.4, (2, 4)),
        "dirdmvrgbd": (0.67, None, None, 0.90, 1.6, (1, 4)),
    }
    all_specs = {**M22_METHOD_SPECS, **ABLATION_METHODS, **DIRDMV_METHODS}

    for ds in DATASETS_5GT:
        items = ds_targets[ds]
        n_imgs = len({(it["scene_id"], it["im_id"]) for it in items})
        n_targets = len(items)
        n_inst = sum(it["inst_count"] for it in items)
        sp = split_dashed(ds)

        for idx, (method, spec) in enumerate(all_specs.items()):
            if method in ("dirabatched", "dirabrgb", "dirdmvrgb", "dirdmvrgbd") and ds not in ("tless", "ycbv"):
                continue
            ar, segm_ap, bbox_ap, s1_t, pose_t, mv_tuple = pose_params[method]
            stem = f"{method}_{ds}-{sp}"
            eff_s1 = 1.4 if s1_t is None else s1_t
            tot_t = eff_s1 + pose_t

            bop19_obj = {
                "bop19_average_recall": ar,
                "bop19_average_recall_vsd": ar - 0.04,
                "bop19_average_recall_mssd": ar,
                "bop19_average_recall_mspd": ar + 0.04,
                "bop19_average_time_per_image": tot_t,
            }
            _write_json(osp.join(bop_root, "results", "bop_eval_pose", stem, "scores_bop19.json"), bop19_obj)
            if method in ("free6d", "free6drefine"):
                _write_json(osp.join(website_dir, f"{stem}_scores_bop19.json"), bop19_obj)

            records = []
            if mv_tuple is not None:
                fused_n, tot_n = mv_tuple
                records = [{"n_matches": 40, "n_inliers": 20, "mv_fused": i < fused_n} for i in range(tot_n)]

            stats_obj = {
                "args": {"dataset": ds, "image_stride": 1, "max_images": 0},
                "counts": {
                    "images": n_imgs,
                    "targets": n_targets,
                    "instances": n_inst,
                    "estimates": n_inst,
                    "fallbacks": 0,
                },
                "onboarding_time": 5.0 + idx,
                "mean_n_matches": 45.0,
                "mean_n_inliers": 25.0,
                "mean_pose_time_per_image": pose_t,
                "mean_total_time_per_image": tot_t,
                "timers": {"extract": 0.2, "match": 0.1, "pnp": 0.2},
                "estimate_records": records,
            }
            if s1_t is not None:
                stats_obj["mean_stage1_time_per_image"] = s1_t
            _write_json(osp.join(bop_root, "results", "pose_exps", f"{stem}_stats.json"), stats_obj)

            if not method.startswith("free6d"):
                _write_json(
                    osp.join(next_bop23_dir, f"{method}_{ds}_diag.json"),
                    {
                        "method": method,
                        "dataset": ds,
                        "stage1_recall_at_05": 0.88,
                        "bg_slab_fp_count": 0,
                        "bg_slab_raw_count": 3,
                        "high_glare_gt_count": 1,
                        "high_glare_recall_at_05": 0.85,
                        "estimates_over_instances": 1.0,
                    },
                )

            if spec["stage1_source_method"] == method:
                segm_obj = {
                    "AP": segm_ap,
                    "AP50": segm_ap + 0.2,
                    "AP75": segm_ap + 0.05,
                    "AR100": segm_ap + 0.1,
                    "average_time_per_image": eff_s1,
                }
                bbox_obj = {
                    "AP": bbox_ap,
                    "AP50": bbox_ap + 0.2,
                    "AP75": bbox_ap + 0.05,
                    "AR100": bbox_ap + 0.1,
                    "average_time_per_image": eff_s1,
                }
                _write_json(osp.join(bop_root, "results", "bop_eval", stem, "scores_bop22_coco_segm.json"), segm_obj)
                _write_json(osp.join(bop_root, "results", "bop_eval", stem, "scores_bop22_coco_bbox.json"), bbox_obj)
                if method == "free6d":
                    _write_json(osp.join(website_dir, f"{stem}_scores_bop22_coco_segm.json"), segm_obj)

    # 2. HB & ITODD diagnostics + free6d website scores
    hb_itodd_params = {
        "free6d": (0.80, 100, 0.70, None, 0.5, 0.30, 0.35),
        "free6drefine": (None, None, None, None, 1.5, 0.36, None),
        "streamsymrgb": (0.86, 0, 0.78, 0.9, 1.0, None, None),
        "streamsymrgbd": (0.87, 0, 0.79, 0.9, 1.2, None, None),
    }
    for ds in HB_ITODD_DATASETS:
        items = ds_targets[ds]
        n_imgs = len({(it["scene_id"], it["im_id"]) for it in items})
        n_targets = len(items)
        n_inst = sum(it["inst_count"] for it in items)
        sp = split_dashed(ds)
        for method, (rec, bg_fp, glare_rec, s1_t, pose_t, web_ar, web_segm_ap) in hb_itodd_params.items():
            stem = f"{method}_{ds}-{sp}"
            eff_s1 = 1.3 if s1_t is None else s1_t
            tot_t = eff_s1 + pose_t
            stats_obj = {
                "args": {"dataset": ds, "image_stride": 1, "max_images": 0},
                "counts": {
                    "images": n_imgs,
                    "targets": n_targets,
                    "instances": n_inst,
                    "estimates": n_inst,
                    "fallbacks": 1 if method == "free6d" else 0,
                },
                "onboarding_time": 10.0,
                "mean_n_matches": 40.0,
                "mean_n_inliers": 20.0,
                "mean_pose_time_per_image": pose_t,
                "mean_total_time_per_image": tot_t,
                "timers": {"extract": 0.2, "match": 0.1, "pnp": 0.2},
            }
            if s1_t is not None:
                stats_obj["mean_stage1_time_per_image"] = s1_t
            _write_json(osp.join(bop_root, "results", "pose_exps", f"{stem}_stats.json"), stats_obj)

            if HB_ITODD_METHODS[method]["stage1_source_method"] == method:
                _write_json(
                    osp.join(next_bop23_dir, f"{method}_{ds}_diag.json"),
                    {
                        "method": method,
                        "dataset": ds,
                        "stage1_recall_at_05": rec,
                        "bg_slab_fp_count": bg_fp,
                        "bg_slab_raw_count": 120,
                        "high_glare_gt_count": 10,
                        "high_glare_recall_at_05": glare_rec,
                        "estimates_over_instances": 1.0,
                    },
                )
            if web_ar is not None:
                _write_json(
                    osp.join(website_dir, f"{stem}_scores_bop19.json"),
                    {
                        "bop19_average_recall": web_ar,
                        "bop19_average_recall_vsd": web_ar - 0.04,
                        "bop19_average_recall_mssd": web_ar,
                        "bop19_average_recall_mspd": web_ar + 0.04,
                        "bop19_average_time_per_image": tot_t + (0.05 if ds == "itodd" else 0.0),
                        "_source": "synthetic BOP website",
                    },
                )
            if web_segm_ap is not None:
                _write_json(
                    osp.join(website_dir, f"{stem}_scores_bop22_coco_segm.json"),
                    {
                        "AP": web_segm_ap,
                        "AP50": web_segm_ap + 0.1,
                        "AP75": web_segm_ap + 0.05,
                        "AR100": web_segm_ap + 0.1,
                        "average_time_per_image": eff_s1,
                        "_source": "synthetic BOP website",
                    },
                )

    # 3. Write M2.2, M2.3, M2.1 JSONs
    m22 = aggregate_m2_2(bop_root, next_bop23_dir, allow_incomplete=False)
    m23 = aggregate_m2_3(bop_root, next_bop23_dir, allow_incomplete=False)
    _write_json(osp.join(next_bop23_dir, "m2_2_5gt_dual_track.json"), m22)
    _write_json(osp.join(next_bop23_dir, "m2_3_diag_dirdmv_ablations.json"), m23)
    _write_json(
        osp.join(next_bop23_dir, "m2_1_dirabrgb_vs_dirabcrgb_cmp.json"),
        {
            "tag": "cmp",
            "notes": {
                "quick_eval_denominator": "subset",
                "bop_toolkit_denominator": "full",
            },
            "datasets": {
                "tless": {
                    "expected_image_stride": 4,
                    "dirabrgb": {"counts": {"images": 250}},
                    "delta_dirabcrgb_minus_dirabrgb": {
                        "timings_s": {"total_per_img": 0.05},
                        "quick_eval": {"AR_mean2": -0.005},
                        "bop_toolkit": {"pose_AR": -0.001},
                        "diag": {
                            "stage1_recall_at_05": 0.004,
                            "high_glare_recall_at_05": 0.02,
                            "bg_slab_fp_count": -50,
                        },
                    },
                }
            },
        },
    )

    # 4. Write M1-M4 JSONs
    _write_json(
        osp.join(m1_m4_dir, "bench_direction_ab.json"),
        {
            "exp_a1_stage1_speed": {
                "ycbv": {
                    "baseline_amg32_fp32": {
                        "seg_ms": 1600.0,
                        "desc_ms": 300.0,
                        "total_ms": 1900.0,
                        "fps": 0.53,
                        "mean_props": 38.0,
                        "gt_mask_recall_0.5": 1.0,
                    }
                }
            },
            "exp_a2_streaming_ycbv48": {
                "M5_sam2L_dinoL448_rgb": {
                    "n_frames": 25,
                    "n_objects": 5,
                    "keyframe_pose_ms": 1100.0,
                    "track_sam2_ms": 115.0,
                    "track_pose_ms": 350.0,
                    "track_total_ms": 465.0,
                    "track_fps": 2.15,
                    "pure_warm_total_ms": 310.0,
                    "pure_warm_fps": 3.23,
                    "mean_mask_iou": 0.83,
                    "tracked_ratio": 0.85,
                    "AR_mssd": 0.33,
                    "AR_mspd": 0.61,
                    "AR_mean2": 0.47,
                    "recall_mssd_0.1": 0.09,
                    "sym_rot_lt15": 0.68,
                    "z_err_abs_med_pct": 4.9,
                }
            },
            "exp_a3_b1_stage2_bop": {
                "ycbv": {
                    "baseline_coarse": {
                        "n_images": 63,
                        "n_estimates": 316,
                        "pose_ms": 477.7,
                        "AR_mssd": 0.45,
                        "AR_mspd": 0.65,
                        "AR_mean2": 0.55,
                        "recall_mssd_0.1": 0.12,
                    }
                }
            },
        },
    )
    _write_json(
        osp.join(m1_m4_dir, "bench_direction_c.json"),
        {
            "exp_c1_ycbv_specular_group": {
                "onboard_3rig_s": 10.89,
                "n_images": 74,
                "modes": {
                    "dirC_selective_gated": {
                        "AR_mean2": 0.59,
                        "non_metallic_1_4_9_14": {"AR_mean2": 0.65},
                        "obj17_scissors": {"AR_mssd": 0.23, "AR_mspd": 0.41},
                    }
                },
            },
            "exp_c2_itodd_metallic_stage1": {
                "baseline_raw_itodd": {"n_images": 30, "total_gt_masks": 132, "bg_slab_fp_count": 17},
                "dirC_tone_clahe_gate": {
                    "bg_slab_fp_count": 0,
                    "overall_recall_0.5": 0.71,
                    "high_glare_recall_0.5": 0.60,
                },
            },
            "exp_c3_tless_shape_rerank": {
                "n_gt_instances": 137,
                "cls_only_top1": 0.73,
                "default_rerank_top1": 0.73,
                "cls_plus_shape_top1": 0.71,
            },
        },
    )
    _write_json(
        osp.join(m1_m4_dir, "bench_direction_d.json"),
        {
            "exp_d1_d2_tless": {
                "dataset": "tless",
                "uncertainty_calibration": {
                    "n_instances": 175,
                    "auroc_failure_mssd0.15": 0.83,
                    "spearman_u_vs_mssd": 0.62,
                },
                "multiview_nbv_fusion": {
                    "single_view": {"AR_mssd": 0.60},
                    "nbv_2view": {"AR_mssd": 0.78},
                    "nbv_3view": {"AR_mssd": 0.84},
                    "uncertain_failures_seen": 31,
                    "uncertain_failures_recovered_by_nbv": 10,
                    "recovery_rate": 0.32,
                },
            },
            "exp_d1_d2_ycbv": {
                "dataset": "ycbv",
                "uncertainty_calibration": {
                    "n_instances": 213,
                    "auroc_failure_mssd0.15": 0.72,
                    "spearman_u_vs_mssd": 0.55,
                },
                "multiview_nbv_fusion": {
                    "single_view": {"AR_mssd": 0.52},
                    "nbv_2view": {"AR_mssd": 0.71},
                    "nbv_3view": {"AR_mssd": 0.76},
                    "uncertain_failures_seen": 20,
                    "uncertain_failures_recovered_by_nbv": 7,
                    "recovery_rate": 0.35,
                },
            },
            "exp_d3_custom_complex_and_tolerant": {
                "onboard_5obj_s": 6.54,
                "objects": {
                    "trapezoidal_pipe": {
                        "n_views": 3,
                        "detected_views": 3,
                        "sym_rot_med_deg": 0.4,
                        "trans_err_med_mm": 1.47,
                        "z_err_med_mm": 1.0,
                        "mean_e2e_ms": 780.7,
                    }
                },
            },
        },
    )
    _write_json(
        osp.join(m1_m4_dir, "closed_loop_sim_results.json"),
        {
            "video1_ycbv_split_screen": {
                "video_path": "outputs/next_m1_m4/videos/demo_1_ycbv_streamsym_vs_baseline.mp4",
                "n_frames": 35,
                "baseline_mean_ms": 2453.7,
                "baseline_fps": 0.41,
                "streamsym_track_mean_ms": 201.4,
                "streamsym_track_fps": 4.97,
                "speedup_x": 12.2,
            },
            "closed_loop_complex_scenarios": {
                "scenario1_dirA_dynamic_push": {
                    "object": "trapezoidal_pipe",
                    "open_loop_success_rate": 0.0,
                    "open_loop_pos_err_mm": 45.6,
                    "closed_loop_success_rate": 0.5,
                    "closed_loop_pos_err_mm": 10.2,
                    "closed_loop_mean_perc_ms": 198.9,
                },
                "scenario2_dirB_symmetry_flange": {
                    "object": "flange_3dprint",
                    "precision_z_le_6mm_rate": 0.1667,
                    "mean_wrist_rot_no_sym_deg": 85.6,
                    "mean_wrist_rot_with_sym_deg": 25.9,
                    "wrist_rot_reduction_deg": 59.7,
                },
                "scenario3_dirC_specular_sweep": {
                    "object": "specular_coupling",
                    "n_light_angles": 10,
                    "detected_rate": 1.0,
                    "sym_rot_med_deg": 3.3,
                    "trans_err_med_mm": 0.45,
                },
                "scenario4_dirD_active_nbv_tolerant": {
                    "object": "l_bracket_3dprint_tolerant_2.5mm",
                    "success": True,
                    "pos_err_mm": 1.33,
                    "z_err_mm": 0.41,
                    "rot_err_deg": 5.0,
                    "mean_perc_ms": 544.6,
                },
            },
        },
    )

    return {
        "bop_root": bop_root,
        "next_bop23_dir": next_bop23_dir,
        "m1_m4_dir": m1_m4_dir,
        "website_dir": website_dir,
        "out_json": osp.join(next_bop23_dir, "master_bop23_results.json"),
        "out_md": osp.join(next_bop23_dir, "master_bop23_results.md"),
    }


class TestMasterBop23Synthetic(unittest.TestCase):
    def test_end_to_end_generation_and_zero_drift_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = _populate_synthetic_master_workspace(tmp)
            build_master_main([
                "--bop_root", paths["bop_root"],
                "--next_bop23_dir", paths["next_bop23_dir"],
                "--m1_m4_dir", paths["m1_m4_dir"],
                "--website_dir", paths["website_dir"],
                "--out_json", paths["out_json"],
                "--out_md", paths["out_md"],
            ])
            self.assertTrue(osp.isfile(paths["out_json"]))
            self.assertTrue(osp.isfile(paths["out_md"]))

            with open(paths["out_json"], "r", encoding="utf-8") as f:
                report = json.load(f)
            with open(paths["out_md"], "r", encoding="utf-8") as f:
                md_text = f.read()

            # Byte-identical deterministic rendering
            self.assertEqual(render_master_markdown(report), md_text)

            # --check-only passes
            build_master_main([
                "--bop_root", paths["bop_root"],
                "--next_bop23_dir", paths["next_bop23_dir"],
                "--m1_m4_dir", paths["m1_m4_dir"],
                "--website_dir", paths["website_dir"],
                "--out_json", paths["out_json"],
                "--out_md", paths["out_md"],
                "--check-only",
            ])

            # Mutating Markdown by 1 char causes --check-only to fail
            with open(paths["out_md"], "w", encoding="utf-8") as f:
                f.write(md_text + "\n")
            with self.assertRaises(ValueError):
                build_master_main([
                    "--bop_root", paths["bop_root"],
                    "--next_bop23_dir", paths["next_bop23_dir"],
                    "--m1_m4_dir", paths["m1_m4_dir"],
                    "--website_dir", paths["website_dir"],
                    "--out_json", paths["out_json"],
                    "--out_md", paths["out_md"],
                    "--check-only",
                ])

    def test_strict_no_conflation_invariants(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = _populate_synthetic_master_workspace(tmp)
            report = build_master_results(
                bop_root=paths["bop_root"],
                next_bop23_dir=paths["next_bop23_dir"],
                m1_m4_dir=paths["m1_m4_dir"],
                website_dir=paths["website_dir"],
            )
            # Table A: RGB vs RGB-D ref; streamsymrgb has null hb/itodd/7ds
            ta = report["table_a_2d_segm"]
            self.assertTrue(all(r["track"] == "rgb" for r in ta["rgb_rows"]))
            self.assertTrue(all(r["track"] == "rgbd" for r in ta["rgbd_reference_rows"]))
            ss_a = [r for r in ta["rgb_rows"] if r["method_id"] == "streamsymrgb"][0]
            self.assertIsNone(ss_a["datasets_pct"]["hb"])
            self.assertIsNone(ss_a["datasets_pct"]["itodd"])
            self.assertIsNone(ss_a["mean_7ds_bop_pct"])

            # Table B: Pure-RGB single-view vs multiview
            tb = report["table_b_pure_rgb_pose"]
            self.assertTrue(all(r["track"] == "rgb" and not r["is_multiview"] for r in tb["single_view_rows"]))
            self.assertTrue(tb["multiview_section"]["is_multiview"])
            ss_b = [r for r in tb["single_view_rows"] if r["method_id"] == "streamsymrgb"][0]
            self.assertIsNone(ss_b["datasets_pct"]["hb"])
            self.assertIsNone(ss_b["datasets_pct"]["itodd"])
            self.assertIsNone(ss_b["mean_7ds_bop_pct"])

            # Table C: RGB-D single-view vs multiview
            tc = report["table_c_rgbd_pose"]
            self.assertTrue(all(r["track"] == "rgbd" and not r["is_multiview"] for r in tc["single_view_rows"]))
            self.assertTrue(tc["multiview_section"]["is_multiview"])
            ss_c = [r for r in tc["single_view_rows"] if r["method_id"] == "streamsymrgbd"][0]
            self.assertIsNone(ss_c["datasets_pct"]["hb"])
            self.assertIsNone(ss_c["datasets_pct"]["itodd"])
            self.assertIsNone(ss_c["mean_7ds_bop_pct"])

            # 7-ds latency & FPS populated for all 4 methods
            lat = report["ours_7ds_latency_and_fps"]["methods"]
            for m in ("free6d", "free6drefine", "streamsymrgb", "streamsymrgbd"):
                self.assertEqual(lat[m]["mean_7ds"]["n_datasets"], 7)
                self.assertIsNotNone(lat[m]["mean_7ds"]["fps_from_mean_total_time"])

            # M2.1 subset tagged explicitly
            self.assertTrue(report["m2_1_controlled_comparison"]["is_strided_subset"])

    def test_rejects_website_m22_and_m23_drift_and_external_leakage(self):
        # 1. Website drift
        with tempfile.TemporaryDirectory() as tmp:
            paths = _populate_synthetic_master_workspace(tmp)
            web_p = osp.join(paths["website_dir"], "free6d_lmo-test_scores_bop19.json")
            with open(web_p, "r", encoding="utf-8") as f:
                wb = json.load(f)
            wb["bop19_average_recall"] += 0.001
            _write_json(web_p, wb)
            with self.assertRaises(ValueError):
                build_master_results(
                    bop_root=paths["bop_root"],
                    next_bop23_dir=paths["next_bop23_dir"],
                    m1_m4_dir=paths["m1_m4_dir"],
                    website_dir=paths["website_dir"],
                )

        # 2. M2.2 disk drift
        with tempfile.TemporaryDirectory() as tmp:
            paths = _populate_synthetic_master_workspace(tmp)
            m22_p = osp.join(paths["next_bop23_dir"], "m2_2_5gt_dual_track.json")
            with open(m22_p, "r", encoding="utf-8") as f:
                m22 = json.load(f)
            m22["results"]["streamsymrgb"]["ycbv"]["bop19"]["AR"] += 0.001
            _write_json(m22_p, m22)
            with self.assertRaises(ValueError):
                build_master_results(
                    bop_root=paths["bop_root"],
                    next_bop23_dir=paths["next_bop23_dir"],
                    m1_m4_dir=paths["m1_m4_dir"],
                    website_dir=paths["website_dir"],
                )

        # 3. M2.3 disk drift
        with tempfile.TemporaryDirectory() as tmp:
            paths = _populate_synthetic_master_workspace(tmp)
            m23_p = osp.join(paths["next_bop23_dir"], "m2_3_diag_dirdmv_ablations.json")
            with open(m23_p, "r", encoding="utf-8") as f:
                m23 = json.load(f)
            m23["ablations_ycbv_tless"]["results"]["streamsymrgb"]["ycbv"]["bop19"]["AR"] += 0.001
            _write_json(m23_p, m23)
            with self.assertRaises(ValueError):
                build_master_results(
                    bop_root=paths["bop_root"],
                    next_bop23_dir=paths["next_bop23_dir"],
                    m1_m4_dir=paths["m1_m4_dir"],
                    website_dir=paths["website_dir"],
                )

        # 4. External sequence leakage (Pose-Pipeline / test_all)
        for bad_tok in ("Pose-Pipeline", "test_" + "all"):
            with tempfile.TemporaryDirectory() as tmp:
                paths = _populate_synthetic_master_workspace(tmp)
                cl_p = osp.join(paths["m1_m4_dir"], "closed_loop_sim_results.json")
                with open(cl_p, "r", encoding="utf-8") as f:
                    cl = json.load(f)
                cl["video1_ycbv_split_screen"]["video_path"] = f"/tmp/{bad_tok}/demo.mp4"
                _write_json(cl_p, cl)
                with self.assertRaises(ValueError):
                    build_master_results(
                        bop_root=paths["bop_root"],
                        next_bop23_dir=paths["next_bop23_dir"],
                        m1_m4_dir=paths["m1_m4_dir"],
                        website_dir=paths["website_dir"],
                    )

    def test_baselines_md_crosscheck_pass_and_reject(self):
        full_md = (
            "# Verified BOP'23 Baselines\n\n"
            "## Table A: 2D Unseen Object Instance Segmentation\n"
            "| Method | Modality | Templates | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V | 5-ds Mean | 7-ds Mean | Time (s/img) | Source |\n"
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n"
            "| CNOS (SAM + DINOv2) | RGB | Pyrender | 33.3 | 38.3 | 35.8 | 27.2 | 14.8 | 45.9 | 57.6 | 38.4 | 36.1 | 1.71 (V100) | ICCVW'23 T1/T4 |\n"
            "| CNOS (SAM + DINOv2) | RGB | BlenderProc | 39.6 | 39.7 | 39.1 | 28.4 | 28.2 | 48.0 | 59.5 | 41.3 | 40.4 | -- | ICCVW'23 T1 |\n"
            "| CNOS (FastSAM + DINOv2) | RGB | BlenderProc | 39.7 | 37.4 | 48.0 | 27.0 | 25.4 | 51.1 | 59.9 | 42.4 | 41.2 | 0.34 (V100) | ICCVW'23 T1/T4 |\n"
            "| SAM-6D ISM (FastSAM, sem only) | RGB | Pyrender | 39.5 | 37.6 | 48.7 | 25.7 | 25.3 | 51.2 | 60.2 | 42.3 | 41.2 | 0.45 (3090) | CVPR'24 T1/T6 |\n"
            "| SAM-6D ISM (SAM, sem only) | RGB | Pyrender | 43.4 | 39.1 | 48.2 | 33.3 | 28.8 | 55.1 | 60.3 | 44.9 | 44.0 | 2.80 (3090) | CVPR'24 T1/T6 |\n"
            "| SAM-6D ISM (SAM, Full) | RGB-D | Pyrender | 46.0 | 45.1 | 56.9 | 35.7 | 33.2 | 59.3 | 60.5 | 48.8 | 48.1 | 2.80 (3090) | CVPR'24 T1/T6 |\n"
            "| Free6D (SAM 2.1 + DINOv3) | RGB | Pyrender | 45.0 | 45.0 | 45.0 | 45.0 | 35.0 | 35.0 | 45.0 | **45.0** | **42.1** | 1.37 / 1.40 | BOP #1830 |\n\n"
            "## Table B: Pure-RGB Track\n"
            "| Method | Detections | Refinement | Training-free? | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V | 5-ds Mean | 7-ds Mean | Time (s/img) | Source |\n"
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n"
            "| ZS6D (ICRA'24) | SAM/Custom | -- | Yes | 21.0 | 29.8 | -- | -- | -- | -- | 32.4 | -- | -- | -- | arXiv:2309.11986 |\n"
            "| MegaPose (CoRL'22, coarse) | CNOS | -- | No | 22.9 | 17.7 | 25.8 | 15.2 | 10.8 | 25.1 | 28.1 | 21.9 | 20.8 | -- | Pos3R'25 T1 |\n"
            "| GenFlow (CVPR'24, coarse) | CNOS | -- | No | 25.0 | 21.5 | 30.0 | 16.8 | 15.4 | 28.3 | 27.7 | 24.2 | 23.5 | -- | Pos3R'25 T1 |\n"
            "| GigaPose (CVPR'24, coarse) | CNOS | -- | No | 29.9 | 27.3 | 30.2 | 23.1 | 18.8 | 34.8 | 29.0 | 27.9 | 27.6 | 0.384 (pose) | CVPR'24 T1 / Pos3R T1 |\n"
            "| FoundPose (ECCV'24, coarse) | CNOS | -- | Yes | 39.6 | 33.8 | 46.7 | 23.9 | 20.4 | 50.8 | 45.2 | 37.8 | 37.2 | 1.70 | Pos3R'25 T1 |\n"
            "| FoundPose + FM (1-hyp) | CNOS | Featuremetric | Yes | 39.5 | 39.6 | 56.7 | 28.3 | 26.2 | 58.5 | 49.7 | 42.8 | 42.6 | -- | FoundPose arXiv T1 |\n"
            "| Pos3R (CVPR'25, 40 tpl) | CNOS (FastSAM) | -- | Yes | 32.3 | 31.5 | 47.3 | 33.1 | 25.1 | 53.7 | 53.9 | 39.6 | 39.5* | 1.40 | CVPR'25 T1 |\n"
            "| **Free6D (coarse, #1830)** | Free6D (Pyrender) | -- | Yes | 42.0 | 42.0 | 42.0 | 42.0 | 30.0 | 30.0 | 42.0 | **42.0** | **38.6** | 1.95 / 2.00 | BOP #1830 |\n"
            "| **Free6D (refined, #1831)** | Free6D (Pyrender) | Free6D (TF) | Yes | **49.0** | **49.0** | **49.0** | **49.0** | **36.0** | **36.0** | **49.0** | **49.0** | **45.3** | 3.09 / 3.20 | BOP #1831 |\n"
            "| MegaPose (5-hyp) | CNOS | MegaPose | No | 56.0 | 50.7 | 68.4 | 41.4 | 33.8 | 70.4 | 62.1 | 55.7 | 54.7 | 47.4 | Pos3R'25 T1 |\n"
            "| GenFlow (CVPR'24) | CNOS | GenFlow | No | 56.3 | 52.3 | 68.4 | 45.3 | 39.5 | 73.9 | 63.3 | 57.1 | 57.0* | 20.9 | Pos3R'25 T1 |\n"
            "| FoundPose + MegaPose (5-hyp) | CNOS | MegaPose | No | 58.6 | 54.9 | 65.7 | 44.4 | 36.1 | 70.3 | 67.3 | 58.2 | 56.8 | 11.2 | Pos3R'25 T1 |\n"
            "| Pos3R + MegaPose (5-hyp) | CNOS (FastSAM) | MegaPose | No | 56.5 | 57.5 | 66.8 | 46.0 | 37.5 | 70.1 | 66.4 | 58.6 | 57.3 | 8.0 | CVPR'25 T1 |\n"
            "| GigaPose + MegaPose (5-hyp) | CNOS | MegaPose | No | 59.9 | 57.0 | 64.5 | 46.7 | 39.7 | 72.2 | 66.3 | 58.9 | 57.9* | 7.3 | Pos3R'25 T1 |\n"
            "| FoundPose + FM + MegaPose (5-hyp) | CNOS | FM + MegaPose | No | 61.0 | 57.0 | 69.3 | 47.9 | 40.7 | 72.3 | 69.0 | 60.8 | 59.6 | 20.5 | FoundPose arXiv T1 |\n"
            "| GigaPose + GenFlow (5-hyp) | CNOS | GenFlow | No | 63.1 | 58.2 | 66.4 | 49.8 | 45.3 | 75.6 | 65.2 | 60.5 | 60.5 | 10.64 | GigaPose CVPR'24 T1 |\n\n"
            "## Table C: RGB-D Track\n"
            "| Method | Detections | Refinement / Depth Use | Training-free? | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V | 5-ds Mean | 7-ds Mean | Time (s/img) | Source |\n"
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n"
            "| MegaPose-RGBD (BOP'23 #3) | CNOS | MegaPose + Depth | No | 62.6 | 48.7 | 85.1 | 46.7 | 46.8 | 73.0 | 76.4 | 63.9 | 62.8 | ~34 | SAM-6D T2 / BOP'23 |\n"
            "| SAM-6D (BOP'23 #5) | CNOS | PEM (no refine) | No | 63.5 | 43.0 | 80.2 | 51.8 | 48.4 | 69.1 | 79.2 | 63.5 | 62.2* | 3.87 | BOP'23 T3 |\n"
            "| SAM-6D (FastSAM, CVPR'24) | SAM-6D ISM (FastSAM) | PEM (no refine) | No | 66.7 | 48.5 | 82.9 | 51.0 | 57.2 | 73.6 | 83.4 | 66.5 | 66.2 | 1.43 (3090) | CVPR'24 T2/T6 |\n"
            "| GenFlow-MultiHypo16 (CVPR'24) | CNOS (FastSAM) | GenFlow + Depth | No | 62.9 | 51.7 | 85.8 | 53.3 | 55.9 | 78.2 | 82.5 | 67.2 | 67.2 | ~20–35 | CVPR'24 T1 |\n"
            "| GenFlow-MultiHypo16 (BOP'23 #1) | CNOS (FastSAM) | GenFlow + Depth | No | 63.5 | 52.1 | 86.2 | 53.4 | 55.4 | 77.9 | 83.3 | 67.7 | 67.4 | 34.58 | BOP'23 T3 |\n"
            "| SAM-6D (SAM, CVPR'24) | SAM-6D ISM (SAM) | PEM (no refine) | No | 69.9 | 51.5 | 90.4 | 58.8 | 60.2 | 77.6 | 84.5 | 71.0 | 70.4 | 4.37 (3090) | CVPR'24 T2/T6 |\n"
            "| FoundationPose (CVPR'24) | CNOS | Render-and-compare (RGB-D) | No | 73.3 | 61.7 | 90.6 | 52.8 | 60.9 | 80.9 | 88.2 | 73.3 | 72.6 | ~1.3/obj (+det) | CVPR'24 / NVIDIA |\n"
            "| FreeZe (ECCV'24, no refine) | CNOS | None (GeDi+DINOv2) | **Yes** | 67.6 | 50.0 | 88.1 | 48.7 | 52.0 | 76.1 | 77.4 | 66.4 | 65.7 | -- | ECCV'24 T1 |\n"
            "| FreeZe (ECCV'24, +SAR/ICP) | CNOS | ICP + SAR | **Yes** | 69.0 | 52.0 | 93.6 | 49.9 | 56.1 | 79.0 | 85.3 | 70.0 | 69.3 | 2.72 | ECCV'24 T1 |\n"
            "| FreeZe (ECCV'24, +SAR/ICP) | SAM-6D | ICP + SAR | **Yes** | 71.6 | 53.1 | 94.9 | 54.5 | 58.6 | 79.6 | 84.0 | 71.6 | 70.9 | 4.79 | ECCV'24 T1 |\n"
            "| FreeZeV2 (arXiv'25) | CNOS | ICP + SAR | **Yes** | 63.8 | 68.2 | 94.6 | 58.7 | 51.5 | 82.2 | 78.8 | 72.8 | 71.1 | 1.50 | arXiv:2506.09784 T2 |\n"
            "| FreeZeV2 (arXiv'25, ensemble) | Multi-det Ensemble | ICP + SAR | **Yes** | -- | -- | -- | -- | -- | -- | -- | -- | 80.1 | 4.40 | arXiv:2506.09784 T2 |\n"
            "| FreeZeV2.1 (BOP'24 Accurate) | Multi-det Ensemble | ICP + SAR ($M=2N$) | **Yes** | 77.7 | 79.9 | 97.5 | 71.1 | 75.4 | 89.5 | 91.8 | 83.6 | 83.3 | 21.71 | BOP'24 Leaderboard |\n"
            "| ZeroPose (TCSVT'25 / BOP'23) | SAM+ImageBind | Multi-Hypo Refinement | Mixed/TF | -- | -- | -- | -- | -- | -- | -- | -- | 53.8 | 3.82 (det) | BOP'23 T3/T6 |\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            paths = _populate_synthetic_master_workspace(tmp)
            md_ok = osp.join(tmp, "BASELINES_LITERATURE.md")
            with open(md_ok, "w", encoding="utf-8") as f:
                f.write(full_md)
            rep = build_master_results(
                bop_root=paths["bop_root"],
                next_bop23_dir=paths["next_bop23_dir"],
                m1_m4_dir=paths["m1_m4_dir"],
                website_dir=paths["website_dir"],
                baselines_md=md_ok,
            )
            self.assertTrue(rep["integrity"]["baselines_md_cross_checked"])

            freeze_sam6d_line = (
                "| FreeZe (ECCV'24, +SAR/ICP) | SAM-6D | ICP + SAR | **Yes** | 71.6 | 53.1 | 94.9 | 54.5 | 58.6 | 79.6 | 84.0 | 71.6 | 70.9 | 4.79 | ECCV'24 T1 |"
            )
            bad_variants = [
                # Cell mismatch on duplicate FreeZe (SAM-6D) row
                full_md.replace(freeze_sam6d_line, freeze_sam6d_line.replace("| 71.6 | 53.1 |", "| 99.9 | 53.1 |")),
                # Time mismatch
                full_md.replace("| 39.5* | 1.40 | CVPR'25 T1 |", "| 39.5* | 9.99 | CVPR'25 T1 |"),
                # Training-free mismatch
                full_md.replace("| Pos3R (CVPR'25, 40 tpl) | CNOS (FastSAM) | -- | Yes |", "| Pos3R (CVPR'25, 40 tpl) | CNOS (FastSAM) | -- | No |"),
                # Modality mismatch in Table A
                full_md.replace("| SAM-6D ISM (SAM, Full) | RGB-D | Pyrender |", "| SAM-6D ISM (SAM, Full) | RGB | Pyrender |"),
                # Footnote '*' missing
                full_md.replace("| 39.6 | 39.5* | 1.40 |", "| 39.6 | 39.5 | 1.40 |"),
                # Truncated Table C row count (remove one duplicate-key FreeZe row)
                full_md.replace(freeze_sam6d_line + "\n", ""),
            ]
            for idx, bad_text in enumerate(bad_variants):
                md_bad = osp.join(tmp, f"BASELINES_BAD_{idx}.md")
                with open(md_bad, "w", encoding="utf-8") as f:
                    f.write(bad_text)
                with self.assertRaises(ValueError, msg=f"bad_variant[{idx}] should raise ValueError"):
                    build_master_results(
                        bop_root=paths["bop_root"],
                        next_bop23_dir=paths["next_bop23_dir"],
                        m1_m4_dir=paths["m1_m4_dir"],
                        website_dir=paths["website_dir"],
                        baselines_md=md_bad,
                    )

    def test_rejects_rogue_shared_stage1_coco_with_intermediates_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = _populate_synthetic_master_workspace(tmp)
            # Remove M2.2/M2.3 cached intermediates to prove defense holds even when require_m2_intermediates=False
            os.remove(osp.join(paths["next_bop23_dir"], "m2_2_5gt_dual_track.json"))
            os.remove(osp.join(paths["next_bop23_dir"], "m2_3_diag_dirdmv_ablations.json"))
            rogue_segm = osp.join(
                paths["bop_root"], "results", "bop_eval", "streamsymrgbd_lmo-test", "scores_bop22_coco_segm.json"
            )
            _write_json(
                rogue_segm,
                {"AP": 0.99, "AP50": 0.99, "AP75": 0.99, "AR100": 0.99, "average_time_per_image": 0.1},
            )
            with self.assertRaises(ValueError) as ctx:
                build_master_results(
                    bop_root=paths["bop_root"],
                    next_bop23_dir=paths["next_bop23_dir"],
                    m1_m4_dir=paths["m1_m4_dir"],
                    website_dir=paths["website_dir"],
                    require_m2_intermediates=False,
                )
            self.assertIn("Shared Stage-1 method streamsymrgbd/lmo", str(ctx.exception))

    def test_literature_mean_computation_and_star_footnotes(self):
        by_name_b = {r["method"]: r for r in LITERATURE_TABLE_B_PURE_RGB}
        pos3r = by_name_b["Pos3R (CVPR'25, 40 tpl)"]
        self.assertEqual(pos3r["mean_5ds_gt_pct"], 39.6)
        self.assertEqual(pos3r["mean_7ds_bop_pct"], 39.6)
        self.assertEqual(pos3r["mean_7ds_reported_pct"], 39.5)
        self.assertEqual(pos3r["mean_7ds_footnote"], "*")

        giga_mega = by_name_b["GigaPose + MegaPose (5-hyp)"]
        self.assertEqual(giga_mega["mean_5ds_gt_pct"], 58.9)
        self.assertEqual(giga_mega["mean_7ds_bop_pct"], 58.0)
        self.assertEqual(giga_mega["mean_7ds_reported_pct"], 57.9)
        self.assertEqual(giga_mega["mean_7ds_footnote"], "*")

        genflow = by_name_b["GenFlow (CVPR'24)"]
        self.assertEqual(genflow["mean_7ds_reported_pct"], 57.0)
        self.assertEqual(genflow["mean_7ds_footnote"], "*")

        zs6d = by_name_b["ZS6D (ICRA'24)"]
        self.assertIsNone(zs6d["mean_5ds_gt_pct"])
        self.assertIsNone(zs6d["mean_7ds_bop_pct"])

        by_name_c = {r["method"]: r for r in LITERATURE_TABLE_C_RGBD}
        sam6d_bop23 = by_name_c["SAM-6D (BOP'23 #5)"]
        self.assertEqual(sam6d_bop23["mean_7ds_reported_pct"], 62.2)
        self.assertEqual(sam6d_bop23["mean_7ds_footnote"], "*")

        freeze_ens = by_name_c["FreeZeV2 (arXiv'25, ensemble)"]
        self.assertIsNone(freeze_ens["mean_5ds_gt_pct"])
        self.assertIsNone(freeze_ens["mean_7ds_bop_pct"])
        self.assertEqual(freeze_ens["mean_7ds_reported_pct"], 80.1)

        zeropose = by_name_c["ZeroPose (TCSVT'25 / BOP'23)"]
        self.assertIsNone(zeropose["mean_5ds_gt_pct"])
        self.assertIsNone(zeropose["mean_7ds_bop_pct"])
        self.assertEqual(zeropose["mean_7ds_reported_pct"], 53.8)


class TestMasterBop23OnDiskArtifacts(unittest.TestCase):
    JSON_PATH = "./outputs/next_bop23/master_bop23_results.json"
    MD_PATH = "./outputs/next_bop23/master_bop23_results.md"

    def test_on_disk_master_artifacts_parity_and_invariants(self):
        if not osp.isfile(self.JSON_PATH) or not osp.isfile(self.MD_PATH):
            self.skipTest("master_bop23_results.{json,md} not present on disk")

        with open(self.JSON_PATH, "r", encoding="utf-8") as f:
            raw_json_text = f.read()
            on_disk_json = json.loads(raw_json_text)
        with open(self.MD_PATH, "r", encoding="utf-8") as f:
            on_disk_md = f.read()

        # Zero drift between JSON and Markdown
        self.assertEqual(render_master_markdown(on_disk_json), on_disk_md)

        # Forbidden external-sequence tokens completely absent
        for tok in ("Pose-Pipeline", "test_" + "all"):
            self.assertNotIn(tok, raw_json_text)
            self.assertNotIn(tok, on_disk_md)

        # Integrity diffs == 0.0
        integ = on_disk_json["integrity"]
        self.assertTrue(on_disk_json["complete"])
        self.assertTrue(integ["external_continuous_demo_excluded"])
        self.assertEqual(integ["bop_website_vs_m2_2_max_abs_diff"], 0.0)
        self.assertEqual(integ["raw_vs_m2_2_disk_max_abs_diff"], 0.0)
        self.assertEqual(integ["raw_vs_m2_3_disk_max_abs_diff"], 0.0)
        self.assertEqual(integ["m2_2_vs_m2_3_overlap_max_abs_diff"], 0.0)
        self.assertEqual(tuple(integ["datasets_7ds"]), DATASETS_7DS)
        self.assertEqual(tuple(integ["datasets_5gt"]), DATASETS_5GT)

        # Key empirical metrics
        means_5 = on_disk_json["ours_5gt_detailed"]["means_5gt"]
        self.assertAlmostEqual(means_5["streamsymrgb"]["bop19"]["AR"], 0.502625, places=6)
        self.assertAlmostEqual(means_5["streamsymrgbd"]["bop19"]["AR"], 0.631713, places=6)

        f7 = on_disk_json["free6d_7ds_official_baseline"]["methods"]
        self.assertAlmostEqual(f7["free6d"]["mean_7ds"]["coco"]["segm_AP"], 0.459571, places=6)
        self.assertAlmostEqual(f7["free6d"]["mean_7ds"]["bop19"]["AR"], 0.445714, places=6)
        self.assertAlmostEqual(f7["free6drefine"]["mean_7ds"]["bop19"]["AR"], 0.500000, places=6)

        diag_means = on_disk_json["hb_itodd_diagnostics"]["means_2ds"]
        self.assertEqual(diag_means["free6d"]["diagnostics"]["total_bg_slab_fp_count"], 443)
        self.assertEqual(diag_means["streamsymrgb"]["diagnostics"]["total_bg_slab_fp_count"], 0)
        self.assertEqual(diag_means["streamsymrgbd"]["diagnostics"]["total_bg_slab_fp_count"], 0)

        # New BibTeX entries included
        bibs = on_disk_json["references_and_bibtex"]["new_bibtex_entries"]
        self.assertIn("caraffa2025freezev2", bibs)
        self.assertIn("chen2025zeropose", bibs)


if __name__ == "__main__":
    unittest.main()
