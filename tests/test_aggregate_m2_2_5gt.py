"""Pure-CPU unit tests for `src/scripts/aggregate_m2_2_5gt.py` using synthetic temp dirs."""
import json
import os
import os.path as osp
import tempfile
import unittest

from src.scripts.aggregate_m2_2_5gt import (
    DATASETS_5GT,
    METHOD_SPECS,
    aggregate_m2_2,
    main as agg_main,
)
from src.utils.bop_meta import split_dashed


def _write_json(path: str, obj) -> None:
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def _populate_synthetic_workspace(
    root: str,
    out_diag: str,
    omit_pair=None,
) -> None:
    """Create a complete synthetic 5-GT x 4-method dataset/results tree."""
    ds_targets = {
        "lmo": [
            {"scene_id": 2, "im_id": 1, "obj_id": 1, "inst_count": 2},
            {"scene_id": 2, "im_id": 2, "obj_id": 5, "inst_count": 1},
        ],
        "tless": [
            {"scene_id": 1, "im_id": 1, "obj_id": 1, "inst_count": 3},
        ],
        "tudl": [
            {"scene_id": 1, "im_id": 1, "obj_id": 1, "inst_count": 1},
            {"scene_id": 2, "im_id": 1, "obj_id": 2, "inst_count": 1},
        ],
        "icbin": [
            {"scene_id": 1, "im_id": 1, "obj_id": 1, "inst_count": 4},
        ],
        "ycbv": [
            {"scene_id": 48, "im_id": 1, "obj_id": 1, "inst_count": 1},
            {"scene_id": 48, "im_id": 2, "obj_id": 2, "inst_count": 2},
        ],
    }

    for ds, items in ds_targets.items():
        _write_json(osp.join(root, "datasets", ds, "test_targets_bop19.json"), items)
        n_imgs = len({(it["scene_id"], it["im_id"]) for it in items})
        n_targets = len(items)
        n_inst = sum(it["inst_count"] for it in items)
        sp = split_dashed(ds)

        for idx, method in enumerate(METHOD_SPECS):
            if omit_pair == (method, ds):
                continue
            stem = f"{method}_{ds}-{sp}"
            ar_base = 0.40 + 0.05 * idx

            # BOP19 pose scores
            _write_json(
                osp.join(root, "results", "bop_eval_pose", stem, "scores_bop19.json"),
                {
                    "bop19_average_recall": ar_base,
                    "bop19_average_recall_vsd": ar_base - 0.05,
                    "bop19_average_recall_mssd": ar_base,
                    "bop19_average_recall_mspd": ar_base + 0.05,
                    "bop19_average_time_per_image": 1.0 + 0.2 * idx,
                },
            )

            # Stats JSON (free6d* omits mean_stage1_time_per_image; streamsym* includes it)
            s1_t = 1.4 if method.startswith("free6d") else 0.9
            pose_t = 0.5 + 0.1 * idx
            tot_t = s1_t + pose_t
            stats_obj = {
                "args": {
                    "dataset": ds,
                    "image_stride": 1,
                    "max_images": 0,
                },
                "counts": {
                    "images": n_imgs,
                    "targets": n_targets,
                    "instances": n_inst,
                    "estimates": n_inst,
                    "fallbacks": 0,
                },
                "onboarding_time": 5.0 + idx,
                "mean_n_matches": 50.0 + idx,
                "mean_n_inliers": 25.0 + idx,
                "mean_pose_time_per_image": pose_t,
                "mean_total_time_per_image": tot_t,
                "timers": {"extract": 0.2, "match": 0.1, "pnp": 0.2},
            }
            if method.startswith("streamsym"):
                stats_obj["mean_stage1_time_per_image"] = s1_t
                _write_json(
                    osp.join(out_diag, f"{method}_{ds}_diag.json"),
                    {
                        "method": method,
                        "dataset": ds,
                        "stage1_recall_at_05": 0.85,
                        "bg_slab_fp_count": 0,
                        "bg_slab_raw_count": 2,
                        "high_glare_gt_count": 1,
                        "high_glare_recall_at_05": 0.8,
                        "estimates_over_instances": 1.0,
                    },
                )
            _write_json(
                osp.join(root, "results", "pose_exps", f"{stem}_stats.json"),
                stats_obj,
            )

            # COCO scores ONLY for Stage-1 owners (free6d, streamsymrgb)
            if METHOD_SPECS[method]["stage1_source_method"] == method:
                segm_ap = 0.45 if method == "free6d" else 0.52
                bbox_ap = 0.41 if method == "free6d" else 0.48
                _write_json(
                    osp.join(root, "results", "bop_eval", stem, "scores_bop22_coco_segm.json"),
                    {
                        "AP": segm_ap,
                        "AP50": segm_ap + 0.2,
                        "AP75": segm_ap + 0.05,
                        "AR100": segm_ap + 0.1,
                        "average_time_per_image": s1_t,
                    },
                )
                _write_json(
                    osp.join(root, "results", "bop_eval", stem, "scores_bop22_coco_bbox.json"),
                    {
                        "AP": bbox_ap,
                        "AP50": bbox_ap + 0.2,
                        "AP75": bbox_ap + 0.05,
                        "AR100": bbox_ap + 0.1,
                        "average_time_per_image": s1_t,
                    },
                )


class TestAggregateM225GT(unittest.TestCase):
    def test_strict_aggregation_and_schema_differences(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = osp.join(tmp, "bop23_challenge")
            out_diag = osp.join(tmp, "outputs", "next_bop23")
            out_json = osp.join(out_diag, "m2_2_5gt_dual_track.json")
            _populate_synthetic_workspace(root, out_diag)

            agg_main(["--root", root, "--out_diag_dir", out_diag, "--out_json", out_json])
            self.assertTrue(osp.isfile(out_json))
            with open(out_json, "r", encoding="utf-8") as f:
                report = json.load(f)

            self.assertTrue(report["complete"])
            self.assertEqual(report["missing_entries"], [])
            self.assertEqual(tuple(report["datasets_order"]), DATASETS_5GT)

            # Denominators match synthetic test_targets_bop19.json
            self.assertEqual(report["dataset_denominators"]["lmo"], {"split": "test", "images": 2, "targets": 2, "instances": 3})
            self.assertEqual(report["dataset_denominators"]["tless"]["split"], "test-primesense")

            # free6d derives Stage-1 time as total - pose (1.9 - 0.5 = 1.4)
            f6d_lmo = report["results"]["free6d"]["lmo"]
            self.assertAlmostEqual(f6d_lmo["stats"]["mean_stage1_time_per_image_s"], 1.4, places=6)
            self.assertIsNone(f6d_lmo["coco"]["shared_from"])
            self.assertAlmostEqual(f6d_lmo["coco"]["segm"]["AP"], 0.45, places=6)
            self.assertIsNone(f6d_lmo["diag"])

            # free6drefine and streamsymrgbd keep coco.segm/bbox=null on disk + shared_from
            f6dr_ycbv = report["results"]["free6drefine"]["ycbv"]
            self.assertEqual(f6dr_ycbv["coco"]["shared_from"], "free6d")
            self.assertIsNone(f6dr_ycbv["coco"]["segm"])
            self.assertIsNone(f6dr_ycbv["coco"]["bbox"])

            ss_rgbd_tless = report["results"]["streamsymrgbd"]["tless"]
            self.assertEqual(ss_rgbd_tless["coco"]["shared_from"], "streamsymrgb")
            self.assertIsNone(ss_rgbd_tless["coco"]["segm"])
            self.assertIsNone(ss_rgbd_tless["coco"]["bbox"])
            self.assertIsNotNone(ss_rgbd_tless["diag"])

            # 5-GT means & effective COCO inheritance
            mean_rgbd = report["means_5gt"]["streamsymrgbd"]
            self.assertEqual(mean_rgbd["n_datasets"], 5)
            self.assertTrue(mean_rgbd["complete"])
            self.assertAlmostEqual(mean_rgbd["bop19"]["AR"], 0.55, places=6)
            self.assertIsNone(mean_rgbd["coco"]["segm_AP"])
            self.assertAlmostEqual(mean_rgbd["coco"]["effective_segm_AP"], 0.52, places=6)
            self.assertAlmostEqual(mean_rgbd["coco"]["effective_bbox_AP"], 0.48, places=6)
            self.assertEqual(mean_rgbd["stats"]["total_images"], 8)
            self.assertEqual(mean_rgbd["stats"]["total_targets"], 8)
            self.assertEqual(mean_rgbd["stats"]["total_instances"], 15)

            # Comparisons
            cmp_rgb_vs_f6d = report["comparisons"]["streamsymrgb_minus_free6d"]["mean_5gt"]
            self.assertAlmostEqual(cmp_rgb_vs_f6d["bop19"]["AR"], 0.10, places=6)
            self.assertAlmostEqual(cmp_rgb_vs_f6d["coco"]["effective_segm_AP"], 0.07, places=6)
            cmp_rgbd_vs_rgb = report["comparisons"]["streamsymrgbd_minus_streamsymrgb"]["mean_5gt"]
            self.assertAlmostEqual(cmp_rgbd_vs_rgb["coco"]["effective_segm_AP"], 0.0, places=6)

    def test_rejects_partial_coverage_stride_and_max_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = osp.join(tmp, "bop23_challenge")
            out_diag = osp.join(tmp, "outputs", "next_bop23")
            _populate_synthetic_workspace(root, out_diag)

            stats_path = osp.join(root, "results", "pose_exps", "streamsymrgb_lmo-test_stats.json")
            with open(stats_path, "r", encoding="utf-8") as f:
                st = json.load(f)

            # 1. image_stride != 1
            st_bad_stride = json.loads(json.dumps(st))
            st_bad_stride["args"]["image_stride"] = 4
            _write_json(stats_path, st_bad_stride)
            with self.assertRaisesRegex(ValueError, "image_stride"):
                aggregate_m2_2(root, out_diag)

            # 2. max_images != 0
            st_bad_max = json.loads(json.dumps(st))
            st_bad_max["args"]["max_images"] = 5
            _write_json(stats_path, st_bad_max)
            with self.assertRaisesRegex(ValueError, "max_images"):
                aggregate_m2_2(root, out_diag)

            # 3. counts mismatch
            st_bad_cnt = json.loads(json.dumps(st))
            st_bad_cnt["counts"]["images"] = 1
            _write_json(stats_path, st_bad_cnt)
            with self.assertRaisesRegex(ValueError, "counts.images"):
                aggregate_m2_2(root, out_diag)

    def test_allow_incomplete_handles_missing_runs_without_fabrication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = osp.join(tmp, "bop23_challenge")
            out_diag = osp.join(tmp, "outputs", "next_bop23")
            _populate_synthetic_workspace(root, out_diag, omit_pair=("streamsymrgbd", "tless"))

            with self.assertRaises(FileNotFoundError):
                aggregate_m2_2(root, out_diag, allow_incomplete=False)

            report = aggregate_m2_2(root, out_diag, allow_incomplete=True)
            self.assertFalse(report["complete"])
            self.assertEqual(report["missing_entries"], ["streamsymrgbd/tless"])
            self.assertIsNone(report["results"]["streamsymrgbd"]["tless"])
            self.assertEqual(report["means_5gt"]["streamsymrgbd"]["n_datasets"], 4)
            self.assertFalse(report["means_5gt"]["streamsymrgbd"]["complete"])
            self.assertIsNone(report["comparisons"]["streamsymrgbd_minus_streamsymrgb"]["per_dataset"]["tless"])
            self.assertIsNone(report["comparisons"]["streamsymrgbd_minus_streamsymrgb"]["mean_5gt"])


if __name__ == "__main__":
    unittest.main()
