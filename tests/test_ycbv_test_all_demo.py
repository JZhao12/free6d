"""Pure-CPU unit tests for `src.scripts.render_ycbv_test_all_demo` (no GPU or test_all disk dependency)."""
import collections
import os
import os.path as osp
import unittest

import numpy as np

from src.scripts.render_ycbv_test_all_demo import (
    FRAME_H,
    FRAME_W,
    build_arg_parser,
    build_transition_card,
    compose_demo_frame,
    compute_label_free_metrics,
    compute_pose_jitter,
    parse_clips_spec,
    select_top1_per_object,
)


class TestYcbvDemoHelpers(unittest.TestCase):
    def test_parse_clips_spec_valid_and_invalid(self):
        self.assertEqual(
            parse_clips_spec("000048:1601:250,000059:151:250"),
            [(48, 1601, 250), (59, 151, 250)],
        )
        with self.assertRaises(ValueError):
            parse_clips_spec("")
        with self.assertRaises(ValueError):
            parse_clips_spec("000048:1601")
        with self.assertRaises(ValueError):
            parse_clips_spec("000048:0:10")
        with self.assertRaises(ValueError):
            parse_clips_spec("abc:1:10")

    def test_cli_defaults_and_track_choices(self):
        args = build_arg_parser().parse_args([])
        self.assertEqual(args.stride, 1)
        self.assertEqual(args.fps, 25.0)
        self.assertEqual(args.crf, 23)
        self.assertEqual(args.track, "rgbd")
        self.assertAlmostEqual(args.stage1_min_score, 0.50, places=5)
        args_rgb = build_arg_parser().parse_args(["--track", "rgb", "--fps", "24"])
        self.assertEqual(args_rgb.track, "rgb")
        self.assertEqual(args_rgb.fps, 24.0)

    def test_select_top1_per_object_caps_and_orders(self):
        dets = [
            {"obj_id": 1, "score": 0.4},
            {"obj_id": 1, "score": 0.8},
            {"obj_id": 6, "score": 0.7},
            {"obj_id": 14, "score": 0.9},
            {"obj_id": 19, "score": 0.5},
        ]
        sel = select_top1_per_object(dets, max_objs=3)
        self.assertEqual([(d["obj_id"], d["score"]) for d in sel], [(14, 0.9), (1, 0.8), (6, 0.7)])

    def test_compute_pose_jitter_and_label_free_metrics(self):
        prev = {1: (np.eye(3), np.array([0.0, 0.0, 500.0]))}
        curr = [{"obj_id": 1, "R": np.eye(3), "t": np.array([3.0, 4.0, 500.0])}]
        dt, dr, updated = compute_pose_jitter(prev, curr)
        self.assertAlmostEqual(dt, 5.0, places=5)
        self.assertAlmostEqual(dr, 0.0, places=5)
        self.assertIn(1, updated)

        q_mask = np.zeros((40, 40), dtype=bool)
        q_mask[10:20, 10:20] = True
        r_depth = np.zeros((40, 40), dtype=np.float32)
        r_depth[10:20, 10:20] = 500.0
        s_depth = np.full((40, 40), 506.0, dtype=np.float32)
        lf = compute_label_free_metrics([{"mask": q_mask}], curr, [r_depth], s_depth)
        self.assertAlmostEqual(lf["sil_iou"], 1.0, places=5)
        self.assertAlmostEqual(lf["depth_res_mm"], 6.0, places=5)

    def test_compose_demo_frame_and_transition_card_even_dims(self):
        left = np.zeros((480, 640, 3), dtype=np.uint8)
        right = np.zeros((480, 640, 3), dtype=np.uint8)
        hist_b = collections.deque([12.0, 18.0, 5.0], maxlen=60)
        hist_s = collections.deque([1.2, 1.5, 1.1], maxlen=60)
        stats = {"seg_ms": 20.0, "pose_ms": 30.0, "tot_ms": 50.0, "n_objs": 5, "sil_iou": 0.88, "depth_res_mm": 4.2, "dt_mm": 1.4, "dr_deg": 0.8}
        frame = compose_demo_frame(left, right, 48, 0, 250, 1601, "rgbd", stats, stats, hist_b, hist_s)
        self.assertEqual(frame.shape, (FRAME_H, FRAME_W, 3))
        self.assertEqual(FRAME_W % 2, 0)
        self.assertEqual(FRAME_H % 2, 0)
        card = build_transition_card(59, 151, 400, 250, 25.0, 0.5)
        self.assertEqual(card.shape, (FRAME_H, FRAME_W, 3))

    def test_no_scene_gt_reference_in_demo_script(self):
        script_path = osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), "src", "scripts", "render_ycbv_test_all_demo.py")
        with open(script_path) as f:
            src_text = f.read()
        self.assertNotIn("scene_gt", src_text)


if __name__ == "__main__":
    unittest.main()
