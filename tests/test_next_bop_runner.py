"""Pure-CPU unit tests for Feature F7 (`run_next_bop.py`), selective Dir-C gating, and SymmetryGroupManager guards."""
import json
import math
import os
import os.path as osp
import stat
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch
from bop_toolkit_lib import inout

from src.next.decoupled_refine import DecoupledRefineConfig, DepthSilhouetteDecoupledRefiner
from src.next.gl_context import reset_shared_offscreen_renderer
from src.next.specular_matching import rerank_stage1_with_shape
from src.next.specular_render import (
    analyze_template_material,
    should_apply_stage1_tone_remap,
    should_trigger_query_specular,
)
from src.next.symmetry import SymmetryGroupManager
from src.pose.bop_io import QuickEval, SceneReader, save_bop_csv
from src.scripts.run_next_bop import (
    build_arg_parser,
    build_stage1_coco_entry,
    compute_mask_visib_diagnostics,
    init_quick_eval,
    load_depth_mm,
    resolve_and_validate_args,
)


class TestNextBopRunnerCLI(unittest.TestCase):
    def _parse(self, argv):
        return build_arg_parser().parse_args(argv)

    def test_valid_defaults_rgb_and_rgbd(self):
        a_rgb = self._parse(["--dataset", "ycbv", "--track", "rgb"])
        mode, method, full = resolve_and_validate_args(a_rgb)
        self.assertEqual((mode, method, full), ("dirabcrgb", "streamsymrgb", "streamsymrgb"))

        a_rgbd = self._parse(["--dataset", "tless", "--track", "rgbd", "--max_images", "5", "--tag", "smoke"])
        mode, method, full = resolve_and_validate_args(a_rgbd)
        self.assertEqual((mode, method, full), ("dirabcrgbd", "streamsymrgbd", "streamsymrgbdsmoke"))

    def test_rejects_invalid_method_tag_and_subset_without_tag(self):
        with self.assertRaises(ValueError):
            resolve_and_validate_args(self._parse(["--dataset", "ycbv", "--method", "bad_name"]))
        with self.assertRaises(ValueError):
            resolve_and_validate_args(self._parse(["--dataset", "ycbv", "--method", "bad-name"]))
        with self.assertRaises(ValueError):
            resolve_and_validate_args(self._parse(["--dataset", "ycbv", "--tag", "bad_tag"]))
        with self.assertRaises(ValueError):
            resolve_and_validate_args(self._parse(["--dataset", "ycbv", "--max_images", "5"]))
        with self.assertRaises(ValueError):
            resolve_and_validate_args(self._parse(["--dataset", "ycbv", "--image_stride", "2"]))

    def test_rejects_incompatible_track_and_mode(self):
        with self.assertRaises(ValueError):
            resolve_and_validate_args(self._parse(["--dataset", "ycbv", "--track", "rgb", "--mode", "dirabcrgbd"]))
        with self.assertRaises(ValueError):
            resolve_and_validate_args(self._parse(["--dataset", "ycbv", "--track", "rgbd", "--mode", "dirabrgb"]))
        with self.assertRaises(ValueError):
            resolve_and_validate_args(self._parse(["--dataset", "ycbv", "--track", "rgbd", "--mode", "dirabatched"]))


class TestNextBopIOAndSchemas(unittest.TestCase):
    def test_load_depth_mm_png_and_tif_with_depth_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. YCB-V style uint16 PNG with depth_scale=0.1
            ds_y = osp.join(tmp, "ycbv")
            sc_dir_y = osp.join(ds_y, "test", "000048")
            os.makedirs(osp.join(sc_dir_y, "depth"), exist_ok=True)
            with open(osp.join(sc_dir_y, "scene_camera.json"), "w") as f:
                json.dump({"1": {"cam_K": np.eye(3).reshape(-1).tolist(), "depth_scale": 0.1}}, f)
            d_u16 = np.full((32, 32), 5500, dtype=np.uint16)
            cv2.imwrite(osp.join(sc_dir_y, "depth", "000001.png"), d_u16)
            reader_y = SceneReader(ds_y, "ycbv")
            loaded_y = load_depth_mm(reader_y, "ycbv", 48, 1)
            self.assertEqual(loaded_y.dtype, np.float32)
            self.assertAlmostEqual(float(loaded_y[10, 10]), 550.0, places=3)

            # 2. ITODD style float32 TIF with NaN sanitization
            ds_i = osp.join(tmp, "itodd")
            sc_dir_i = osp.join(ds_i, "test", "000001")
            os.makedirs(osp.join(sc_dir_i, "depth"), exist_ok=True)
            with open(osp.join(sc_dir_i, "scene_camera.json"), "w") as f:
                json.dump({"7": {"cam_K": np.eye(3).reshape(-1).tolist(), "depth_scale": 1.0}}, f)
            d_f32 = np.full((32, 32), 742.5, dtype=np.float32)
            d_f32[0, 0] = np.nan
            cv2.imwrite(osp.join(sc_dir_i, "depth", "000007.tif"), d_f32)
            reader_i = SceneReader(ds_i, "itodd")
            loaded_i = load_depth_mm(reader_i, "itodd", 1, 7)
            self.assertEqual(loaded_i.dtype, np.float32)
            self.assertAlmostEqual(float(loaded_i[10, 10]), 742.5, places=3)
            self.assertEqual(float(loaded_i[0, 0]), 0.0)

    def test_coco_json_and_bop19_csv_toolkit_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            m1 = np.zeros((40, 60), dtype=bool)
            m1[10:30, 15:45] = True
            m2 = np.zeros((40, 60), dtype=bool)
            m2[5:15, 5:20] = True
            coco_rows = [
                build_stage1_coco_entry(2, 10, 1, np.array([15, 10, 45, 30]), 0.85, m1, 0.123),
                build_stage1_coco_entry(2, 10, 12, np.array([5, 5, 20, 15]), 0.72, m2, 0.123),
            ]
            seg_path = osp.join(tmp, "streamsymrgb_lmo-test.json")
            with open(seg_path, "w") as f:
                json.dump(coco_rows, f)
            ok_segm, msg_segm = inout.check_coco_results(seg_path, ann_type="segm")
            ok_bbox, msg_bbox = inout.check_coco_results(seg_path, ann_type="bbox")
            self.assertTrue(ok_segm, msg_segm)
            self.assertTrue(ok_bbox, msg_bbox)
            self.assertEqual([r["category_id"] for r in coco_rows], [1, 12])

            csv_path = osp.join(tmp, "streamsymrgb_lmo-test.csv")
            save_bop_csv(
                csv_path,
                [
                    {
                        "scene_id": 2, "im_id": 10, "obj_id": 1, "score": 0.85,
                        "R": np.eye(3), "t": np.array([10.0, -5.0, 600.0]), "time": 0.456,
                    },
                    {
                        "scene_id": 2, "im_id": 10, "obj_id": 12, "score": 0.72,
                        "R": np.eye(3), "t": np.array([-20.0, 15.0, 720.0]), "time": 0.456,
                    },
                ],
            )
            ok_bop, msg_bop = inout.check_bop_results(csv_path, version="bop19")
            self.assertTrue(ok_bop, msg_bop)
            _, method, ds, split, split_type, _ = inout.parse_result_filename(osp.basename(csv_path))
            self.assertEqual((method, ds, split, split_type), ("streamsymrgb", "lmo", "test", None))

    def test_mask_visib_diagnostics_computes_recall_and_glare(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = osp.join(tmp, "itodd")
            sc_dir = osp.join(ds_dir, "test", "000001")
            os.makedirs(osp.join(sc_dir, "gray"), exist_ok=True)
            os.makedirs(osp.join(sc_dir, "mask_visib"), exist_ok=True)

            # Synthetic 128x128 grayscale image with glare inside mask 0, normal inside mask 1
            img = np.full((128, 128), 80, dtype=np.uint8)
            img[16:56, 16:56] = 250  # bright glare hotspot -> spec_240_frac > 0.02
            cv2.imwrite(osp.join(sc_dir, "gray", "000001.tif"), img)

            m0 = np.zeros((128, 128), dtype=np.uint8)
            m0[16:56, 16:56] = 255  # 1600 px >= 400
            m1 = np.zeros((128, 128), dtype=np.uint8)
            m1[72:112, 72:112] = 255  # 1600 px >= 400
            cv2.imwrite(osp.join(sc_dir, "mask_visib", "000001_000000.png"), m0)
            cv2.imwrite(osp.join(sc_dir, "mask_visib", "000001_000001.png"), m1)

            reader = SceneReader(ds_dir, "itodd")
            pred_m0 = m0 > 0
            diag = compute_mask_visib_diagnostics(
                reader=reader,
                dataset="itodd",
                images=[(1, 1)],
                kept_masks_by_img={(1, 1): [pred_m0]},
                bg_slab_raw_count=2,
                bg_slab_fp_count=0,
                total_estimates=2,
                total_instances=2,
                stage1_times=[0.1],
                pose_times=[0.2],
                total_times=[0.3],
                full_method="streamsymrgb",
                track="rgb",
                mode="dirabcrgb",
            )
            self.assertIsNotNone(diag)
            self.assertEqual(diag["total_gt_visib_masks"], 2)
            self.assertAlmostEqual(diag["stage1_recall_at_05"], 0.5, places=4)
            self.assertEqual(diag["high_glare_gt_count"], 1)
            self.assertAlmostEqual(diag["high_glare_recall_at_05"], 1.0, places=4)
            self.assertEqual(diag["bg_slab_raw_count"], 2)
            self.assertEqual(diag["bg_slab_fp_count"], 0)
            self.assertAlmostEqual(diag["estimates_over_instances"], 1.0, places=4)


class TestGatingAndSymmetryGuards(unittest.TestCase):
    def test_selective_dir_c_material_and_query_gates(self):
        # Colorful textured soup-can style template: high saturation, thick blob -> NOT specular candidate
        rgba_can = np.zeros((128, 128, 4), dtype=np.uint8)
        rgba_can[24:104, 34:94, 0] = 220
        rgba_can[24:104, 34:94, 1] = 40
        rgba_can[24:104, 34:94, 2] = 30
        rgba_can[24:104, 34:94, 3] = 255
        prof_can = analyze_template_material([rgba_can])
        self.assertFalse(prof_can["is_specular_candidate"])

        # Slender metallic scissors style template: thin_frac < 0.18 -> IS specular candidate
        rgba_thin = np.zeros((128, 128, 4), dtype=np.uint8)
        rgba_thin[60:68, 10:118, :3] = 175
        rgba_thin[60:68, 10:118, 3] = 255
        prof_thin = analyze_template_material([rgba_thin])
        self.assertTrue(prof_thin["is_specular_candidate"])
        self.assertLess(prof_thin["thin_frac"], 0.18)

        # Matte achromatic block: achromatic candidate, triggers ONLY when query has glare
        rgba_matte = np.zeros((128, 128, 4), dtype=np.uint8)
        rgba_matte[32:96, 32:96, :3] = 130
        rgba_matte[32:96, 32:96, 3] = 255
        prof_matte = analyze_template_material([rgba_matte])
        self.assertTrue(prof_matte["is_specular_candidate"])

        clean_rgb = np.full((64, 64, 3), 110, dtype=np.uint8)
        glare_rgb = clean_rgb.copy()
        glare_rgb[20:36, 20:36] = 252
        m_full = np.ones((64, 64), dtype=bool)
        self.assertFalse(should_trigger_query_specular(glare_rgb, m_full, prof_can))
        self.assertTrue(should_trigger_query_specular(clean_rgb, m_full, prof_thin))
        self.assertFalse(should_trigger_query_specular(clean_rgb, m_full, prof_matte))
        self.assertTrue(should_trigger_query_specular(glare_rgb, m_full, prof_matte))

        # Stage-1 auto tone remap triggers on grayscale and high-glare RGB, skips clean RGB
        gray_rgb = np.full((64, 64, 3), 90, dtype=np.uint8)
        color_clean = np.zeros((64, 64, 3), dtype=np.uint8)
        color_clean[..., 0] = 180
        color_clean[..., 1] = 60
        self.assertTrue(should_apply_stage1_tone_remap(gray_rgb, mode="auto"))
        self.assertFalse(should_apply_stage1_tone_remap(color_clean, mode="auto"))
        self.assertTrue(should_apply_stage1_tone_remap(glare_rgb, mode="auto"))

    def test_rerank_stage1_default_shape_weight_is_zero(self):
        masks = torch.zeros((2, 64, 64), dtype=torch.bool)
        masks[0, 16:48, 16:48] = True
        masks[1, :, :] = True
        cls_scores = torch.tensor(
            [
                [[0.8, 0.8, 0.8], [0.5, 0.5, 0.5]],
                [[0.9, 0.9, 0.9], [0.4, 0.4, 0.4]],
            ],
            dtype=torch.float32,
        )
        # Adversarial opposite shape descriptor must NOT alter CLS scores when shape_weight defaults to 0.0
        bad_shapes = torch.zeros((2, 3, 8), dtype=torch.float32)
        fused, valid = rerank_stage1_with_shape(cls_scores, masks, bad_shapes, max_area_frac=0.65)
        self.assertTrue(bool(valid[0]))
        self.assertFalse(bool(valid[1]))
        self.assertAlmostEqual(float(fused[0, 0]), 0.8, places=5)
        self.assertAlmostEqual(float(fused[0, 1]), 0.5, places=5)
        self.assertAlmostEqual(float(fused[1].max()), 0.0, places=5)

    def test_symmetry_manager_keep_top_raw_and_min_inlier_ratio_guards(self):
        R_z180 = np.diag([-1.0, -1.0, 1.0, 1.0])
        mgr = SymmetryGroupManager(
            models_info={1: {"symmetries_discrete": [R_z180.reshape(-1).tolist()]}},
            pair_cluster_deg=18.0,
            hyp_cluster_deg=25.0,
        )
        # Top-2 pairs are very close (<5 deg apart); keep_top_raw=2 must keep both unconditionally!
        poses = torch.eye(4).unsqueeze(0).repeat(4, 1, 1)
        # Template 1 is 3 deg rotated from Template 0; Template 2 is 45 deg rotated
        th3 = np.radians(3.0)
        poses[1, 0, 0], poses[1, 0, 1] = math.cos(th3), -math.sin(th3)
        poses[1, 1, 0], poses[1, 1, 1] = math.sin(th3), math.cos(th3)
        th45 = np.radians(45.0)
        poses[2, 0, 0], poses[2, 0, 1] = math.cos(th45), -math.sin(th45)
        poses[2, 1, 0], poses[2, 1, 1] = math.sin(th45), math.cos(th45)
        scores = torch.tensor([[10.0, 9.8, 7.0, 2.0]])
        pairs = mgr.select_diverse_pairs(1, scores, poses, topk=3, keep_top_raw=2)
        self.assertEqual(pairs[:2], [(0, 0), (0, 1)])
        self.assertEqual(pairs[2], (0, 2))

        # Weak outlier (8 inliers < 0.5 * 30) must NOT displace strong close mode (25 inliers)
        hyps = [
            {"R": np.eye(3), "t": np.array([0, 0, 500.0]), "n_inliers": 30, "sim": 50.0},
            {"R": R_z180[:3, :3], "t": np.array([0, 0, 500.0]), "n_inliers": 25, "sim": 45.0},
            {"R": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64), "t": np.array([0, 0, 500.0]), "n_inliers": 8, "sim": 15.0},
        ]
        sel = mgr.select_diverse_hypotheses(1, hyps, n_hyp=2, min_inlier_ratio=0.5)
        self.assertEqual([h["n_inliers"] for h in sel], [30, 25])

    def test_reset_shared_offscreen_renderer_safe(self):
        reset_shared_offscreen_renderer(delete=False)


class TestM1AdvisoryFixes(unittest.TestCase):
    def test_init_quick_eval_handles_missing_models_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Missing models_eval directory -> returns None cleanly (no FileNotFoundError)
            self.assertIsNone(init_quick_eval(tmp, "ycbv", no_quick_eval=False))
            # 2. Empty models_eval directory without models_info.json -> returns None cleanly
            os.makedirs(osp.join(tmp, "models_eval"), exist_ok=True)
            self.assertIsNone(init_quick_eval(tmp, "ycbv", no_quick_eval=False))
            # 3. Valid models_eval/models_info.json -> returns QuickEval when enabled, None when disabled
            with open(osp.join(tmp, "models_eval", "models_info.json"), "w") as f:
                json.dump({"1": {"diameter": 100.0}}, f)
            self.assertIsNone(init_quick_eval(tmp, "ycbv", no_quick_eval=True))
            qe = init_quick_eval(tmp, "ycbv", no_quick_eval=False)
            self.assertIsInstance(qe, QuickEval)

    def test_symmetry_zero_and_negative_budget_guards(self):
        mgr = SymmetryGroupManager(models_info={1: {}})
        poses = torch.eye(4).unsqueeze(0).repeat(3, 1, 1)
        scores = torch.tensor([[5.0, 3.0, 1.0]])
        self.assertEqual(mgr.select_diverse_pairs(1, scores, poses, topk=0), [])
        self.assertEqual(mgr.select_diverse_pairs(1, scores, poses, topk=-2), [])

        hyps = [
            {"R": np.eye(3), "t": np.array([0.0, 0.0, 500.0]), "n_inliers": 20, "sim": 10.0},
            {"R": np.eye(3), "t": np.array([0.0, 0.0, 520.0]), "n_inliers": 10, "sim": 8.0},
        ]
        self.assertEqual(mgr.select_diverse_hypotheses(1, hyps, n_hyp=0), [])
        self.assertEqual(mgr.select_diverse_hypotheses(1, hyps, n_hyp=-1), [])

    def test_decoupled_score_hypothesis_filters_non_finite_and_none_depth(self):
        refiner = DepthSilhouetteDecoupledRefiner(
            DecoupledRefineConfig(
                sil_weight=0.30,
                edge_weight=0.0,
                depth_weight=0.30,
                use_rgbd=True,
                rgbd_min_valid_px=16,
                rgbd_depth_tol_mm=20.0,
            )
        )
        q_mask = torch.zeros((32, 32), dtype=torch.bool)
        r_mask = torch.zeros((32, 32), dtype=torch.bool)
        q_mask[4:28, 4:28] = True
        r_mask[4:28, 4:28] = True

        q_depth = torch.full((32, 32), 500.0, dtype=torch.float32)
        r_depth = torch.full((32, 32), 500.0, dtype=torch.float32)
        # Inject +inf and NaN into overlapping pixels (> 10.0 would be True for +inf without isfinite)
        q_depth[4:8, 4:8] = float("inf")
        r_depth[8:12, 8:12] = float("nan")
        r_depth[4:8, 4:8] = float("inf")

        score = refiner.score_hypothesis(0.8, q_mask, r_mask, q_depth_mm=q_depth, r_depth_mm=r_depth)
        self.assertTrue(math.isfinite(score))
        # Exact agreement on all finite overlapping pixels -> fm*0.4 + sil(1.0)*0.3 + depth(1.0)*0.3 = 0.92
        self.assertAlmostEqual(score, 0.4 * 0.8 + 0.3 * 1.0 + 0.3 * 1.0, places=5)

        # r_depth_mm=None fallback must not crash and must return RGB+sil score
        score_no_r = refiner.score_hypothesis(0.8, q_mask, r_mask, q_depth_mm=q_depth, r_depth_mm=None)
        self.assertTrue(math.isfinite(score_no_r))
        self.assertAlmostEqual(score_no_r, 0.7 * 0.8 + 0.3 * 1.0, places=5)

    def test_run_next_bop_dataset_sh_skips_stale_coco_on_external_detections(self):
        repo_root = osp.abspath(osp.join(osp.dirname(__file__), ".."))
        script_path = osp.join(repo_root, "src", "scripts", "run_next_bop_dataset.sh")
        with tempfile.TemporaryDirectory() as tmp:
            root_dir = osp.join(tmp, "bop_root")
            sc_dir = osp.join(root_dir, "datasets", "ycbv", "test", "000048")
            os.makedirs(sc_dir, exist_ok=True)
            with open(osp.join(sc_dir, "scene_gt.json"), "w") as f:
                json.dump({}, f)

            seg_dir = osp.join(root_dir, "results", "seg_exps")
            pose_dir = osp.join(root_dir, "results", "pose_exps")
            os.makedirs(seg_dir, exist_ok=True)
            os.makedirs(pose_dir, exist_ok=True)

            # Stale/invalid COCO file at $SEG_JSON that would fail inout.check_coco_results
            stale_seg = osp.join(seg_dir, "streamsymrgbtestdet_ycbv-test.json")
            with open(stale_seg, "w") as f:
                json.dump([{"stale_bad_schema": True}], f)

            pose_csv = osp.join(pose_dir, "streamsymrgbtestdet_ycbv-test.csv")
            save_bop_csv(
                pose_csv,
                [
                    {
                        "scene_id": 48,
                        "im_id": 1,
                        "obj_id": 1,
                        "score": 0.9,
                        "R": np.eye(3),
                        "t": np.array([0.0, 0.0, 500.0]),
                        "time": 0.1,
                    }
                ],
            )

            # Wrapper executable acting as $PYTHON to intercept run_next_bop and bop_toolkit scripts
            wrapper = osp.join(tmp, "fake_python.py")
            coco_marker = osp.join(tmp, "coco_eval_called")
            with open(wrapper, "w") as f:
                f.write(
                    f"#!{sys.executable}\n"
                    "import os, sys\n"
                    "args = sys.argv[1:]\n"
                    "if len(args) >= 2 and args[0] == '-m' and args[1] == 'src.scripts.run_next_bop':\n"
                    "    sys.exit(0)\n"
                    "if args and ('eval_bop22_coco.py' in args[0] or 'calc_gt_coco.py' in args[0]):\n"
                    f"    open({coco_marker!r}, 'w').write('called')\n"
                    "    sys.exit(99)\n"
                    "if args and 'eval_bop19_pose.py' in args[0]:\n"
                    "    sys.exit(0)\n"
                    f"os.execv({sys.executable!r}, [{sys.executable!r}] + args)\n"
                )
            os.chmod(wrapper, os.stat(wrapper).st_mode | stat.S_IXUSR)

            base_env = os.environ.copy()
            base_env.update(
                {
                    "PYTHON": wrapper,
                    "ROOT_DIR": root_dir,
                    "OUT_DIAG_DIR": osp.join(tmp, "diag"),
                    "TRACK": "rgb",
                    "MODE": "dirabcrgb",
                    "METHOD": "streamsymrgb",
                    "TAG": "testdet",
                    "GPU_LOCK": osp.join(tmp, "gpu.lock"),
                    "EVAL_COCO": "1",
                }
            )

            # 1. With `--detections <path>`, stale $SEG_JSON check and eval_bop_coco.sh must be skipped
            res1 = subprocess.run(
                ["bash", script_path, "ycbv", "--detections", "/tmp/ext.json"],
                cwd=repo_root,
                env=base_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res1.returncode, 0, res1.stderr + res1.stdout)
            self.assertIn("Skipping stale COCO check", res1.stdout)
            self.assertFalse(osp.exists(coco_marker))

            # 2. With `--detections=<path>`, also skipped
            res2 = subprocess.run(
                ["bash", script_path, "ycbv", "--detections=/tmp/ext.json"],
                cwd=repo_root,
                env=base_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res2.returncode, 0, res2.stderr + res2.stdout)
            self.assertIn("Skipping stale COCO check", res2.stdout)
            self.assertFalse(osp.exists(coco_marker))

            # 3. Without `--detections`, stale/invalid $SEG_JSON IS checked and fails as expected
            res3 = subprocess.run(
                ["bash", script_path, "ycbv"],
                cwd=repo_root,
                env=base_env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res3.returncode, 0)
            self.assertIn("COCO check", res3.stderr + res3.stdout)


if __name__ == "__main__":
    unittest.main()
