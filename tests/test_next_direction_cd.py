"""Pure-CPU unit tests for Direction C (specular detection & weighted matching) and Direction D (uncertainty, multi-view pose-graph fusion, NBV planning)."""
import unittest

import cv2
import numpy as np
import torch

from src.next.multiview_fusion import (
    MultiViewPoseGraphFuser,
    ViewObservation,
    invert_se3,
    relative_camera_transform,
)
from src.next.nbv_planner import ActiveNBVPlanner
from src.next.specular_matching import (
    SpecularRobustMatcher,
    compute_mask_shape_descriptor,
    rerank_stage1_with_shape,
)
from src.next.specular_render import detect_specular_highlights, suppress_specular_for_sam2
from src.next.uncertainty import TrainingFreePoseUncertainty


class TestDirectionCSpecular(unittest.TestCase):
    def test_highlight_detection_and_tone_suppression(self):
        img = np.full((128, 128, 3), 90, dtype=np.uint8)
        img[48:64, 48:64] = 252  # bright specular hotspot
        mask = np.zeros((128, 128), dtype=bool)
        mask[20:108, 20:108] = True

        hl = detect_specular_highlights(img, mask)
        self.assertGreater(hl["spec_240_frac"], 0.02)
        self.assertGreater(hl["spec_peak_frac"], 0.02)
        self.assertGreater(hl["highlight_prob"][56, 56], 0.8)
        self.assertLess(hl["highlight_prob"][25, 25], 0.1)

        clean = suppress_specular_for_sam2(img)
        self.assertEqual(clean.shape, img.shape)
        self.assertEqual(clean.dtype, np.uint8)

    def test_specular_matcher_downweights_glare_patches(self):
        S = 64  # 4x4 patches
        rgb = torch.full((S, S, 3), 85, dtype=torch.uint8)
        rgb[0:16, 0:16, :] = 255  # patch 0 is completely blown-out glare
        mask = torch.ones((S, S), dtype=torch.bool)
        matcher = SpecularRobustMatcher(specular_downweight=0.7, edge_boost=0.3)
        w = matcher.compute_patch_weights(rgb, mask)
        self.assertEqual(tuple(w.shape), (16,))
        # Glare patch 0 should have strictly smaller trust weight than clean interior patch 10
        self.assertLess(float(w[0]), float(w[10]))

        # Weighted matching returns exact schema
        q = torch.nn.functional.normalize(torch.randn(10, 16), dim=-1)
        t = torch.nn.functional.normalize(torch.randn(4, 16, 16), dim=-1)
        t_val = torch.ones((4, 16), dtype=torch.bool)
        out = matcher.match_templates_weighted(q, t, t_val, w[:10])
        self.assertEqual(tuple(out["score_sum"].shape), (4,))
        self.assertEqual(tuple(out["mutual"].shape), (4, 10))

    def test_shape_descriptor_and_stage1_rerank(self):
        m_sq = np.zeros((100, 100), dtype=bool)
        m_sq[25:75, 25:75] = True
        d_sq = compute_mask_shape_descriptor(m_sq)
        self.assertEqual(d_sq.shape, (8,))
        self.assertAlmostEqual(float(np.linalg.norm(d_sq)), 1.0, places=4)

        masks = torch.zeros((2, 100, 100), dtype=torch.bool)
        masks[0, 25:75, 25:75] = True
        masks[1, :, :] = True  # full-frame background slab -> should be rejected!
        cls_scores = torch.full((2, 2, 5), 0.5)
        ref_shapes = torch.from_numpy(np.tile(d_sq, (2, 5, 1)))
        fused, valid = rerank_stage1_with_shape(cls_scores, masks, ref_shapes, max_area_frac=0.65)
        self.assertTrue(bool(valid[0]))
        self.assertFalse(bool(valid[1]))
        self.assertAlmostEqual(float(fused[1].max()), 0.0)


class TestDirectionDActiveMultiView(unittest.TestCase):
    def test_uncertainty_distinguishes_confident_vs_ambiguous_vs_glare(self):
        uq = TrainingFreePoseUncertainty(nbv_threshold=0.42)
        confident = {
            "obj_id": 1, "n_inliers": 38, "fallback": False, "fm_score": 0.78, "sil_iou": 0.88,
            "cands": [{"R": np.eye(3), "t": np.array([0, 0, 500.0]), "n_inliers": 38}],
            "all_scores": np.array([95.0, 20.0, 15.0, 10.0]),
        }
        r_ok = uq.evaluate(confident, specular_frac=0.01)
        self.assertFalse(r_ok.needs_nbv)
        self.assertEqual(r_ok.dominant_cause, "OK")

        # Competing 180-deg hypotheses -> SYMMETRY_AMBIGUITY
        ambig = {
            "obj_id": 1, "n_inliers": 14, "fallback": False, "fm_score": 0.50, "sil_iou": 0.65,
            "cands": [
                {"R": np.eye(3), "t": np.array([0, 0, 500.0]), "n_inliers": 14},
                {"R": np.diag([-1.0, -1.0, 1.0]), "t": np.array([0, 0, 500.0]), "n_inliers": 13},
            ],
            "all_scores": np.array([40.0, 39.5, 39.0, 38.5]),
        }
        r_amb = uq.evaluate(ambig, specular_frac=0.0)
        self.assertTrue(r_amb.needs_nbv)
        self.assertEqual(r_amb.dominant_cause, "SYMMETRY_AMBIGUITY")

        # Severe glare -> SPECULAR_GLARE
        r_glare = uq.evaluate(ambig, specular_frac=0.18)
        self.assertTrue(r_glare.needs_nbv)
        self.assertEqual(r_glare.dominant_cause, "SPECULAR_GLARE")

    def test_multiview_pose_graph_fusion_recovers_exact_pose(self):
        rng = np.random.RandomState(7)
        K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
        pts3d = rng.uniform(-50.0, 50.0, size=(30, 3))

        R_gt = cv2.Rodrigues(np.array([0.3, -0.5, 0.2]))[0]
        t_gt = np.array([20.0, -15.0, 550.0])

        # Two cameras separated by 35 deg around target
        T_w2c0 = np.eye(4)
        R_cam = cv2.Rodrigues(np.array([0.0, 0.55, 0.0]))[0]
        T_w2c1 = np.eye(4)
        T_w2c1[:3, :3] = R_cam
        T_w2c1[:3, 3] = np.array([-250.0, 10.0, 80.0])
        T_rel = relative_camera_transform(T_w2c0, T_w2c1)

        def proj(pts, T_rel_k, noise_px=0.5):
            T_obj = np.eye(4)
            T_obj[:3, :3], T_obj[:3, 3] = R_gt, t_gt
            Tk = T_rel_k @ T_obj
            xc = pts @ Tk[:3, :3].T + Tk[:3, 3]
            uv = np.stack([K[0, 0] * xc[:, 0] / xc[:, 2] + K[0, 2], K[1, 1] * xc[:, 1] / xc[:, 2] + K[1, 2]], axis=-1)
            return uv + rng.normal(0, noise_px, size=uv.shape), Tk

        uv0, _ = proj(pts3d, np.eye(4), noise_px=0.4)
        uv1, T1_gt = proj(pts3d, T_rel, noise_px=0.4)

        # View 0 has noisy initial pose (+25 mm Z drift, +10 deg rot error); View 1 is closer
        R_bad = R_gt @ cv2.Rodrigues(np.array([0.15, -0.1, 0.08]))[0]
        t_bad = t_gt + np.array([5.0, -4.0, 32.0])
        vw0 = ViewObservation(K=K, T_camk_from_cam0=np.eye(4), pose_R=R_bad, pose_t=t_bad, pts3d=pts3d, pts2d=uv0, confidence=0.6)
        vw1 = ViewObservation(K=K, T_camk_from_cam0=T_rel, pose_R=T1_gt[:3, :3], pose_t=T1_gt[:3, 3] + np.array([0, 0, 8.0]), pts3d=pts3d, pts2d=uv1, confidence=0.9)

        fuser = MultiViewPoseGraphFuser()
        out = fuser.fuse([vw0, vw1])
        self.assertTrue(out["optimized"])
        trans_err = float(np.linalg.norm(out["t"] - t_gt))
        rot_err = float(np.degrees(np.arccos(np.clip((np.trace(out["R"] @ R_gt.T) - 1.0) * 0.5, -1.0, 1.0))))
        self.assertLess(trans_err, 3.0)
        self.assertLess(rot_err, 1.5)

    def test_active_nbv_planner_returns_reachable_candidates(self):
        planner = ActiveNBVPlanner()
        T_cam0 = np.eye(4)
        T_cam0[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T_cam0[:3, 3] = np.array([0.45, 0.0, 0.45])
        pose_res = {
            "obj_id": 1,
            "R": np.eye(3),
            "t": np.array([0.0, 0.0, 400.0]),
            "cands": [
                {"R": np.eye(3), "t": np.array([0.0, 0.0, 400.0]), "n_inliers": 15},
                {"R": np.diag([-1.0, -1.0, 1.0]), "t": np.array([0.0, 0.0, 400.0]), "n_inliers": 14},
            ],
        }
        uq = TrainingFreePoseUncertainty().evaluate(pose_res)
        cands = planner.plan(T_cam0, pose_res, uq, top_n=3)
        self.assertEqual(len(cands), 3)
        for c in cands:
            self.assertGreaterEqual(c.T_base_cam_m[2, 3], 0.15)
            self.assertGreater(c.info_gain, 0.0)


if __name__ == "__main__":
    unittest.main()
