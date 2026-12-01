"""Pure-CPU unit tests for Direction A (streaming/batching helpers) and Direction B (symmetry & depth-silhouette decoupling)."""
import math
import unittest

import numpy as np
import torch
import trimesh

from src.next.decoupled_refine import (
    DecoupledRefineConfig,
    DepthSilhouetteDecoupledRefiner,
    filter_stage1_detections,
)
from src.next.fast_sam2 import estimate_table_foreground_mask
from src.next.shared_features import (
    batch_crop_resize_pad,
    mask_principal_angle_deg,
    predict_inplane_roll_k,
)
from src.next.symmetry import (
    SymmetryGroupManager,
    discover_cad_symmetries,
    rotation_angle_deg,
    symmetries_from_bop_info,
)


class TestDirectionAHelpers(unittest.TestCase):
    def test_batch_crop_resize_pad_shapes_and_masking(self):
        rgb = torch.ones((3, 120, 160), dtype=torch.float32) * 2.0
        masks = torch.zeros((2, 120, 160), dtype=torch.bool)
        masks[0, 20:60, 30:70] = True
        masks[1, 50:100, 80:140] = True
        boxes = torch.tensor([[30.0, 20.0, 70.0, 60.0], [80.0, 50.0, 140.0, 100.0]])
        out = batch_crop_resize_pad(rgb, masks, boxes, out_size=64)
        self.assertEqual(tuple(out.shape), (2, 3, 64, 64))
        # Center should be foreground (~2.0), corners of non-square box padded to 0
        self.assertGreater(float(out[0, 0, 32, 32]), 1.5)
        self.assertAlmostEqual(float(out[1, 0, 0, 32]), 0.0, places=4)

    def test_mask_principal_angle_and_roll_prediction(self):
        m = torch.zeros((64, 64), dtype=torch.bool)
        m[28:36, 10:54] = True  # horizontal bar -> ~0 deg
        self.assertLess(abs(mask_principal_angle_deg(m)), 5.0)
        m_v = torch.zeros((64, 64), dtype=torch.bool)
        m_v[10:54, 28:36] = True  # vertical bar -> ~90 deg
        self.assertGreater(abs(mask_principal_angle_deg(m_v)), 80.0)
        # Temporal roll prediction
        R_ref = np.eye(3)
        R_90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
        self.assertEqual(predict_inplane_roll_k(R_prev=R_90, R_ref=R_ref), 1)
        self.assertEqual(predict_inplane_roll_k(prev_roll_k=3), 3)

    def test_table_foreground_mask_separates_raised_object(self):
        H, W = 120, 160
        depth = np.full((H, W), 800.0, dtype=np.float32)
        depth[40:80, 60:100] = 720.0  # object 80 mm closer to camera
        fg = estimate_table_foreground_mask(depth, plane_margin_mm=15.0)
        self.assertGreater(fg[45:75, 65:95].mean(), 0.95)
        self.assertLess(fg[:20, :20].mean(), 0.05)


class TestDirectionBSymmetryAndDecoupling(unittest.TestCase):
    def test_discover_cad_symmetries_cylinder_and_asymmetric(self):
        cyl = trimesh.creation.cylinder(radius=30.0, height=60.0, sections=48)
        info_c = discover_cad_symmetries(np.asarray(cyl.vertices), tol_ratio=0.03)
        self.assertTrue(info_c["is_symmetric"])
        self.assertTrue(info_c["is_continuous"])
        self.assertGreaterEqual(len(info_c["transforms"]), 12)

        # Asymmetric L-shape with distinct leg lengths
        b1 = trimesh.creation.box(extents=[80.0, 20.0, 12.0])
        b2 = trimesh.creation.box(extents=[20.0, 50.0, 12.0])
        b2.apply_translation([-30.0, 25.0, 0.0])
        b3 = trimesh.creation.cylinder(radius=6.0, height=25.0)
        b3.apply_translation([25.0, 4.0, 12.0])
        asym = trimesh.util.concatenate([b1, b2, b3])
        info_a = discover_cad_symmetries(np.asarray(asym.vertices), tol_ratio=0.02)
        self.assertFalse(info_a["is_symmetric"])
        self.assertEqual(len(info_a["transforms"]), 1)

    def test_symmetry_manager_quotient_diversity_and_distance(self):
        # 180-deg discrete Z symmetry
        R_z180 = np.diag([-1.0, -1.0, 1.0, 1.0])
        mgr = SymmetryGroupManager(models_info={1: {"symmetries_discrete": [R_z180.reshape(-1).tolist()]}})
        self.assertTrue(mgr.is_symmetric(1))
        self.assertLess(mgr.sym_rot_err_deg(1, np.eye(3), R_z180[:3, :3]), 1e-4)

        # Two equivalent hypotheses + one distinct hypothesis -> diverse selection keeps distinct mode!
        hyps = [
            {"R": np.eye(3), "t": np.array([0, 0, 500.0]), "n_inliers": 30, "sim": 50.0},
            {"R": R_z180[:3, :3], "t": np.array([0, 0, 500.0]), "n_inliers": 28, "sim": 49.0},
            {"R": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64), "t": np.array([0, 0, 500.0]), "n_inliers": 20, "sim": 40.0},
        ]
        sel = mgr.select_diverse_hypotheses(1, hyps, n_hyp=2)
        self.assertEqual(len(sel), 2)
        self.assertEqual(sel[1]["n_inliers"], 20)

    def test_decoupled_refiner_scores_silhouette_and_rgbd_depth(self):
        refiner = DepthSilhouetteDecoupledRefiner(DecoupledRefineConfig(sil_weight=0.4, use_rgbd=True, depth_weight=0.3))
        S = 112
        q_mask = torch.zeros((S, S), dtype=torch.bool)
        q_mask[24:88, 24:88] = True
        r_good = q_mask.clone()
        r_shrunk = torch.zeros((S, S), dtype=torch.bool)
        r_shrunk[34:78, 34:78] = True  # simulates +t_z depth overestimate shrinkage!
        q_depth = torch.zeros((S, S), dtype=torch.float32)
        q_depth[q_mask] = 600.0
        r_depth_good = torch.zeros((S, S), dtype=torch.float32)
        r_depth_good[r_good] = 602.0
        r_depth_bad = torch.zeros((S, S), dtype=torch.float32)
        r_depth_bad[r_shrunk] = 680.0

        s_good = refiner.score_hypothesis(0.68, q_mask, r_good, r_depth_good, q_depth)
        s_bad = refiner.score_hypothesis(0.71, q_mask, r_shrunk, r_depth_bad, q_depth)
        # Even though shrunk pose had higher 2D fm (0.71 > 0.68), decoupled score rejects it!
        self.assertGreater(s_good, s_bad)

    def test_pure_rgb_warp_z_lock_pulls_shrunk_pose_closer_and_respects_occlusion(self):
        S = 224
        K_c = np.array([[400.0, 0.0, 112.0], [0.0, 400.0, 112.0], [0.0, 0.0, 1.0]])
        # Ground-truth query mask: 80x80 square centered at (112, 112)
        q_mask = torch.zeros((S, S), dtype=torch.bool)
        q_mask[72:152, 72:152] = True

        # Simulated +10% Z overestimate: rendered square is 10% smaller (~72x72)
        class _MockRenderer:
            def __init__(self, half_side):
                self.hs = half_side

            def render(self, obj_id, T, K, hw):
                d = np.zeros(hw, dtype=np.float32)
                c = hw[0] // 2
                d[c - self.hs : c + self.hs, c - self.hs : c + self.hs] = float(T[2, 3])
                return np.zeros((hw[0], hw[1], 3), dtype=np.uint8), d

        refiner = DepthSilhouetteDecoupledRefiner(DecoupledRefineConfig(use_rgbd=False, enable_rgb_z_lock=True))
        t_far = np.array([0.0, 0.0, 660.0])  # +10% over true 600mm
        _, t_fixed = refiner.correct_z_depth(
            1, np.eye(3), t_far, np.eye(3), t_far, q_mask, q_mask, K_c, q_depth_mm=None, renderer=_MockRenderer(36), crop_size=S
        )
        # Should pull Z closer toward 600 mm (~590-615 mm) instead of pushing away!
        self.assertLess(t_fixed[2], 625.0)
        self.assertGreater(t_fixed[2], 575.0)

        # Simulated one-sided occlusion: q_mask is only the LEFT half of the 80x80 square (occluded on right!)
        q_occ = torch.zeros((S, S), dtype=torch.bool)
        q_occ[72:152, 72:112] = True
        t_true = np.array([0.0, 0.0, 600.0])
        _, t_occ = refiner.correct_z_depth(
            1, np.eye(3), t_true, np.eye(3), t_true, q_occ, q_occ, K_c, q_depth_mm=None, renderer=_MockRenderer(40), crop_size=S
        )
        # Asymmetric occlusion guard must NOT push the object away!
        self.assertAlmostEqual(float(t_occ[2]), 600.0, places=2)

    def test_stage1_garbage_mask_filter(self):
        H, W = 100, 100
        full_bg = np.ones((H, W), dtype=bool)
        good_obj = np.zeros((H, W), dtype=bool)
        good_obj[30:60, 30:60] = True
        tiny = np.zeros((H, W), dtype=bool)
        tiny[5:8, 5:8] = True
        dets = [
            {"mask": full_bg, "score": 0.60},   # rejected: > 65% area
            {"mask": good_obj, "score": 0.22},  # rejected: low score
            {"mask": tiny, "score": 0.70},      # rejected: tiny area
            {"mask": good_obj, "score": 0.55},  # kept!
        ]
        kept = filter_stage1_detections(dets, (H, W), min_score=0.30, max_area_frac=0.65)
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(kept[0]["score"], 0.55)


if __name__ == "__main__":
    unittest.main()
