"""Pure-CPU unit tests for `src/scripts/aggregate_m2_3.py` using synthetic temp dirs."""
import json
import os
import os.path as osp
import tempfile
import unittest

from src.scripts.aggregate_m2_3 import (
    ABLATION_CHAIN,
    ABLATION_DATASETS,
    ABLATION_METHODS,
    DIRDMV_DATASETS,
    DIRDMV_METHODS,
    HB_ITODD_DATASETS,
    HB_ITODD_METHODS,
    _compute_pose_method_mean,
    aggregate_m2_3,
    main as agg_m2_3_main,
)
from src.utils.bop_meta import split_dashed


def _write_json(path: str, obj) -> None:
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def _populate_synthetic_m2_3_workspace(
    root: str,
    out_diag: str,
    omit_pair=None,
) -> None:
    """Create a complete synthetic M2.3 dataset/results tree covering all 3 sections."""
    ds_targets = {
        "hb": [
            {"scene_id": 3, "im_id": 0, "obj_id": 1, "inst_count": 2},
            {"scene_id": 3, "im_id": 1, "obj_id": 4, "inst_count": 1},
        ],
        "itodd": [
            {"scene_id": 1, "im_id": 1, "obj_id": 2, "inst_count": 4},
        ],
        "ycbv": [
            {"scene_id": 48, "im_id": 1, "obj_id": 1, "inst_count": 1},
            {"scene_id": 48, "im_id": 2, "obj_id": 2, "inst_count": 2},
        ],
        "tless": [
            {"scene_id": 1, "im_id": 1, "obj_id": 1, "inst_count": 3},
        ],
    }

    for ds, items in ds_targets.items():
        _write_json(osp.join(root, "datasets", ds, "test_targets_bop19.json"), items)

    # 1. HB & ITODD diagnostics
    hb_itodd_params = {
        "free6d": (0.80, 100, 0.70, 1.4, 0.5, 0.85),
        "free6drefine": (None, None, None, None, 1.5, 0.85),
        "streamsymrgb": (0.86, 0, 0.78, 0.9, 1.0, 0.92),
        "streamsymrgbd": (0.87, 0, 0.79, 0.9, 1.2, 0.94),
    }
    for ds in HB_ITODD_DATASETS:
        items = ds_targets[ds]
        n_imgs = len({(it["scene_id"], it["im_id"]) for it in items})
        n_targets = len(items)
        n_inst = sum(it["inst_count"] for it in items)
        sp = split_dashed(ds)
        for idx, method in enumerate(HB_ITODD_METHODS):
            if omit_pair == ("hb_itodd", method, ds):
                continue
            rec, bg_fp, glare_rec, s1_t, pose_t, cov = hb_itodd_params[method]
            stem = f"{method}_{ds}-{sp}"
            tot_t = (1.4 if s1_t is None else s1_t) + pose_t
            n_est = max(1, int(round(n_inst * cov)))
            stats_obj = {
                "args": {"dataset": ds, "image_stride": 1, "max_images": 0},
                "counts": {
                    "images": n_imgs,
                    "targets": n_targets,
                    "instances": n_inst,
                    "estimates": n_est,
                    "fallbacks": 1 if method == "free6d" else 0,
                },
                "onboarding_time": 10.0 + idx,
                "mean_n_matches": 40.0 + idx,
                "mean_n_inliers": 20.0 + idx,
                "mean_pose_time_per_image": pose_t,
                "mean_total_time_per_image": tot_t,
                "timers": {"extract": 0.2, "match": 0.1, "pnp": 0.2},
            }
            if s1_t is not None:
                stats_obj["mean_stage1_time_per_image"] = s1_t
            _write_json(osp.join(root, "results", "pose_exps", f"{stem}_stats.json"), stats_obj)

            if HB_ITODD_METHODS[method]["stage1_source_method"] == method:
                _write_json(
                    osp.join(out_diag, f"{method}_{ds}_diag.json"),
                    {
                        "method": method,
                        "dataset": ds,
                        "stage1_recall_at_05": rec,
                        "bg_slab_fp_count": bg_fp,
                        "bg_slab_raw_count": 120,
                        "high_glare_gt_count": 10,
                        "high_glare_recall_at_05": glare_rec,
                        "estimates_over_instances": round(n_est / n_inst, 4),
                    },
                )

    # 2 & 3. ycbv & tless for dirdmv and ablations
    pose_methods = {
        "free6d": (0.40, 0.45, 0.41, 1.4, 0.6, False, None),
        "free6drefine": (0.46, None, None, None, 1.8, False, None),
        "dirabatched": (0.48, None, None, 0.85, 0.8, True, None),
        "dirabrgb": (0.50, 0.51, 0.47, 0.85, 0.9, True, None),
        "streamsymrgb": (0.53, 0.54, 0.50, 0.90, 1.0, True, None),
        "streamsymrgbd": (0.62, None, None, 0.90, 1.2, True, None),
        "dirdmvrgb": (0.57, None, None, 0.90, 1.4, True, (2, 4)),
        "dirdmvrgbd": (0.65, None, None, 0.90, 1.6, True, (1, 4)),
    }
    all_specs = {**ABLATION_METHODS, **DIRDMV_METHODS}
    for ds in ("ycbv", "tless"):
        items = ds_targets[ds]
        n_imgs = len({(it["scene_id"], it["im_id"]) for it in items})
        n_targets = len(items)
        n_inst = sum(it["inst_count"] for it in items)
        sp = split_dashed(ds)
        for idx, (method, (ar, segm_ap, bbox_ap, s1_t, pose_t, has_diag, mv_tuple)) in enumerate(pose_methods.items()):
            if omit_pair in (("dirdmv", method, ds), ("ablations", method, ds)):
                continue
            stem = f"{method}_{ds}-{sp}"
            tot_t = (1.4 if s1_t is None else s1_t) + pose_t
            _write_json(
                osp.join(root, "results", "bop_eval_pose", stem, "scores_bop19.json"),
                {
                    "bop19_average_recall": ar,
                    "bop19_average_recall_vsd": ar - 0.04,
                    "bop19_average_recall_mssd": ar,
                    "bop19_average_recall_mspd": ar + 0.04,
                    "bop19_average_time_per_image": tot_t,
                },
            )
            records = []
            if mv_tuple is not None:
                fused_n, tot_n = mv_tuple
                for r_i in range(tot_n):
                    records.append({"n_matches": 40, "n_inliers": 20, "mv_fused": r_i < fused_n})
            stats_obj = {
                "args": {"dataset": ds, "image_stride": 1, "max_images": 0},
                "counts": {
                    "images": n_imgs,
                    "targets": n_targets,
                    "instances": n_inst,
                    "estimates": n_inst,
                    "fallbacks": 0,
                },
                "onboarding_time": 6.0 + idx,
                "mean_n_matches": 45.0,
                "mean_n_inliers": 25.0,
                "mean_pose_time_per_image": pose_t,
                "mean_total_time_per_image": tot_t,
                "timers": {"extract": 0.2, "match": 0.1, "pnp": 0.2},
                "estimate_records": records,
            }
            if s1_t is not None:
                stats_obj["mean_stage1_time_per_image"] = s1_t
            _write_json(osp.join(root, "results", "pose_exps", f"{stem}_stats.json"), stats_obj)

            if has_diag:
                _write_json(
                    osp.join(out_diag, f"{method}_{ds}_diag.json"),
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

            if all_specs[method]["stage1_source_method"] == method:
                _write_json(
                    osp.join(root, "results", "bop_eval", stem, "scores_bop22_coco_segm.json"),
                    {
                        "AP": segm_ap,
                        "AP50": segm_ap + 0.1,
                        "AP75": segm_ap + 0.05,
                        "AR100": segm_ap + 0.15,
                        "average_time_per_image": s1_t or 1.4,
                    },
                )
                _write_json(
                    osp.join(root, "results", "bop_eval", stem, "scores_bop22_coco_bbox.json"),
                    {
                        "AP": bbox_ap,
                        "AP50": bbox_ap + 0.1,
                        "AP75": bbox_ap + 0.05,
                        "AR100": bbox_ap + 0.15,
                        "average_time_per_image": s1_t or 1.4,
                    },
                )


class TestAggregateM23(unittest.TestCase):
    def test_strict_full_m2_3_aggregation_all_three_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = osp.join(tmp, "bop23_challenge")
            out_diag = osp.join(tmp, "outputs", "next_bop23")
            out_json = osp.join(out_diag, "m2_3_diag_dirdmv_ablations.json")
            _populate_synthetic_m2_3_workspace(root, out_diag)

            agg_m2_3_main(["--root", root, "--out_diag_dir", out_diag, "--out_json", out_json])
            self.assertTrue(osp.isfile(out_json))
            with open(out_json, "r", encoding="utf-8") as f:
                report = json.load(f)

            self.assertEqual(report["milestone"], "M2.3")
            self.assertTrue(report["complete"])
            self.assertEqual(report["missing_entries"], [])

            # Section 1: hb_itodd_diagnostics
            sec1 = report["hb_itodd_diagnostics"]
            self.assertEqual(tuple(sec1["datasets_order"]), HB_ITODD_DATASETS)
            self.assertEqual(sec1["dataset_denominators"]["hb"]["instances"], 3)
            self.assertEqual(sec1["dataset_denominators"]["itodd"]["instances"], 4)
            f6dr_hb = sec1["results"]["free6drefine"]["hb"]["diagnostics"]
            self.assertEqual(f6dr_hb["stage1_shared_from"], "free6d")
            self.assertIsNone(f6dr_hb["stage1_recall_at_05"])
            self.assertAlmostEqual(f6dr_hb["effective_stage1_recall_at_05"], 0.80, places=6)
            cmp_rgb_f6d = sec1["comparisons"]["streamsymrgb_minus_free6d"]["mean_2ds"]
            self.assertAlmostEqual(cmp_rgb_f6d["effective_stage1_recall_at_05"], 0.06, places=6)
            self.assertAlmostEqual(cmp_rgb_f6d["bg_slab_fp_reduction_pct"], 100.0, places=6)
            self.assertAlmostEqual(cmp_rgb_f6d["effective_high_glare_recall_at_05"], 0.08, places=6)

            # Section 2: dirdmv_multiview
            sec2 = report["dirdmv_multiview"]
            self.assertTrue(sec2["is_multiview"])
            self.assertEqual(tuple(sec2["datasets_order"]), DIRDMV_DATASETS)
            mv_ycbv = sec2["results"]["dirdmvrgb"]["ycbv"]
            self.assertTrue(mv_ycbv["is_multiview"])
            self.assertEqual(mv_ycbv["stats"]["mv_fused_count"], 2)
            self.assertAlmostEqual(mv_ycbv["stats"]["mv_fused_rate"], 0.5, places=6)
            self.assertEqual(mv_ycbv["coco"]["shared_from"], "streamsymrgb")
            self.assertIsNone(mv_ycbv["coco"]["segm"])
            self.assertIsNone(mv_ycbv["coco"]["bbox"])
            self.assertAlmostEqual(sec2["means_2ds"]["dirdmvrgb"]["stats"]["mean_mv_fused_rate"], 0.5, places=6)
            self.assertAlmostEqual(
                sec2["comparisons"]["dirdmvrgb_minus_streamsymrgb"]["mean_2ds"]["bop19"]["AR"],
                0.04,
                places=6,
            )

            # Section 3: ablations_ycbv_tless
            sec3 = report["ablations_ycbv_tless"]
            self.assertEqual(tuple(sec3["datasets_order"]), ABLATION_DATASETS)
            self.assertEqual(tuple(sec3["ablation_chain"]), ABLATION_CHAIN)
            self.assertEqual(sec3["results"]["dirabatched"]["tless"]["coco"]["shared_from"], "dirabrgb")
            self.assertIsNone(sec3["results"]["dirabatched"]["tless"]["coco"]["segm"])
            self.assertAlmostEqual(
                sec3["means_2ds"]["dirabatched"]["coco"]["effective_segm_AP"], 0.51, places=6
            )
            self.assertAlmostEqual(
                sec3["comparisons"]["dirabrgb_minus_dirabatched"]["mean_2ds"]["bop19"]["AR"],
                0.02,
                places=6,
            )
            self.assertAlmostEqual(
                sec3["comparisons"]["streamsymrgb_minus_dirabrgb"]["mean_2ds"]["bop19"]["AR"],
                0.03,
                places=6,
            )
            self.assertAlmostEqual(
                sec3["comparisons"]["streamsymrgbd_minus_streamsymrgb"]["mean_2ds"]["bop19"]["AR"],
                0.09,
                places=6,
            )

    def test_shared_stage1_forces_coco_null_even_if_stale_files_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = osp.join(tmp, "bop23_challenge")
            out_diag = osp.join(tmp, "outputs", "next_bop23")
            _populate_synthetic_m2_3_workspace(root, out_diag)

            # Inject stale COCO files under shared Stage-1 methods (dirabatched, dirdmvrgb)
            for method, ds in (("dirabatched", "tless"), ("dirdmvrgb", "ycbv")):
                stem = f"{method}_{ds}-{split_dashed(ds)}"
                for ann in ("segm", "bbox"):
                    _write_json(
                        osp.join(root, "results", "bop_eval", stem, f"scores_bop22_coco_{ann}.json"),
                        {"AP": 0.99, "AP50": 0.99, "AP75": 0.99, "AR100": 0.99, "average_time_per_image": 0.1},
                    )

            report = aggregate_m2_3(root, out_diag)
            db_tless = report["ablations_ycbv_tless"]["results"]["dirabatched"]["tless"]
            self.assertEqual(db_tless["coco"]["shared_from"], "dirabrgb")
            self.assertIsNone(db_tless["coco"]["segm"])
            self.assertIsNone(db_tless["coco"]["bbox"])
            mv_ycbv = report["dirdmv_multiview"]["results"]["dirdmvrgb"]["ycbv"]
            self.assertEqual(mv_ycbv["coco"]["shared_from"], "streamsymrgb")
            self.assertIsNone(mv_ycbv["coco"]["segm"])
            self.assertIsNone(mv_ycbv["coco"]["bbox"])

    def test_mean_fps_ignores_none_entries(self):
        mock_results = {
            "streamsymrgb": {
                "ycbv": {
                    "bop19": {"AR": 0.5, "AR_VSD": 0.4, "AR_MSSD": 0.5, "AR_MSPD": 0.6},
                    "coco": {
                        "shared_from": None,
                        "segm": {"AP": 0.5},
                        "bbox": {"AP": 0.45},
                    },
                    "stats": {
                        "images": 1,
                        "targets": 1,
                        "instances": 1,
                        "estimates": 1,
                        "fallbacks": 0,
                        "estimate_coverage": 1.0,
                        "mean_stage1_time_per_image_s": 0.5,
                        "mean_pose_time_per_image_s": 0.5,
                        "mean_total_time_per_image_s": 1.0,
                        "fps_total": 1.0,
                        "mv_fused_count": None,
                        "mv_fused_rate": None,
                    },
                },
                "tless": {
                    "bop19": {"AR": 0.5, "AR_VSD": 0.4, "AR_MSSD": 0.5, "AR_MSPD": 0.6},
                    "coco": {
                        "shared_from": None,
                        "segm": {"AP": 0.5},
                        "bbox": {"AP": 0.45},
                    },
                    "stats": {
                        "images": 1,
                        "targets": 1,
                        "instances": 1,
                        "estimates": 1,
                        "fallbacks": 0,
                        "estimate_coverage": 1.0,
                        "mean_stage1_time_per_image_s": 0.0,
                        "mean_pose_time_per_image_s": 0.0,
                        "mean_total_time_per_image_s": 0.0,
                        "fps_total": None,
                        "mv_fused_count": None,
                        "mv_fused_rate": None,
                    },
                },
            }
        }
        mean = _compute_pose_method_mean(
            "streamsymrgb",
            mock_results["streamsymrgb"],
            mock_results,
            DIRDMV_DATASETS,
            DIRDMV_METHODS,
        )
        # Valid FPS count is 1 (not 2), so mean_per_dataset_fps must be 1.0, not 0.5!
        self.assertAlmostEqual(mean["stats"]["mean_per_dataset_fps"], 1.0, places=6)

    def test_rejects_partial_coverage_and_allow_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = osp.join(tmp, "bop23_challenge")
            out_diag = osp.join(tmp, "outputs", "next_bop23")
            _populate_synthetic_m2_3_workspace(root, out_diag)

            stats_path = osp.join(root, "results", "pose_exps", "streamsymrgb_hb-test-primesense_stats.json")
            with open(stats_path, "r", encoding="utf-8") as f:
                st = json.load(f)

            bad_stride = json.loads(json.dumps(st))
            bad_stride["args"]["image_stride"] = 3
            _write_json(stats_path, bad_stride)
            with self.assertRaisesRegex(ValueError, "image_stride"):
                aggregate_m2_3(root, out_diag)

            bad_max = json.loads(json.dumps(st))
            bad_max["args"]["max_images"] = 10
            _write_json(stats_path, bad_max)
            with self.assertRaisesRegex(ValueError, "max_images"):
                aggregate_m2_3(root, out_diag)

            bad_cnt = json.loads(json.dumps(st))
            bad_cnt["counts"]["instances"] = 999
            _write_json(stats_path, bad_cnt)
            with self.assertRaisesRegex(ValueError, "counts.instances"):
                aggregate_m2_3(root, out_diag)

        with tempfile.TemporaryDirectory() as tmp:
            root = osp.join(tmp, "bop23_challenge")
            out_diag = osp.join(tmp, "outputs", "next_bop23")
            _populate_synthetic_m2_3_workspace(root, out_diag, omit_pair=("dirdmv", "dirdmvrgbd", "tless"))

            with self.assertRaises(FileNotFoundError):
                aggregate_m2_3(root, out_diag, allow_incomplete=False)

            report = aggregate_m2_3(root, out_diag, allow_incomplete=True)
            self.assertFalse(report["complete"])
            self.assertIn("dirdmv:dirdmvrgbd/tless", report["missing_entries"])
            self.assertIsNone(report["dirdmv_multiview"]["results"]["dirdmvrgbd"]["tless"])
            self.assertFalse(report["dirdmv_multiview"]["means_2ds"]["dirdmvrgbd"]["complete"])


if __name__ == "__main__":
    unittest.main()
