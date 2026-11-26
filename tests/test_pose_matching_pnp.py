"""Unit tests for src/pose/matching.py and src/pose/pnp.py (pure CPU)."""
import unittest
from unittest import mock

import cv2
import numpy as np
import torch

import src.pose.matching as matching_mod
from src.pose.matching import match_templates, mutual_nn
from src.pose.pnp import pose_from_template, rotation_between, solve_pnp_ransac


class TestMutualNN(unittest.TestCase):
    def test_normal_asymmetric_matrix(self):
        sim = torch.tensor(
            [
                [0.9, 0.2, 0.1],
                [0.8, 0.7, 0.3],  # row 1 prefers col 0, but col 0 prefers row 0 -> not mutual
                [0.1, 0.2, 0.95],
            ],
            dtype=torch.float32,
        )
        ia, ib = mutual_nn(sim)
        self.assertEqual(ia.tolist(), [0, 2])
        self.assertEqual(ib.tolist(), [0, 2])

    def test_empty_inputs(self):
        for shape in ((0, 5), (5, 0), (0, 0)):
            ia, ib = mutual_nn(torch.empty(shape, dtype=torch.float32))
            self.assertEqual(ia.numel(), 0)
            self.assertEqual(ib.numel(), 0)
            self.assertEqual(ia.dtype, torch.long)
            self.assertEqual(ib.dtype, torch.long)

    def test_all_neg_inf_rows_and_cols(self):
        inf = float("-inf")
        # All -inf matrix -> no matches
        ia, ib = mutual_nn(torch.full((4, 3), inf, dtype=torch.float32))
        self.assertEqual(ia.numel(), 0)
        self.assertEqual(ib.numel(), 0)

        # Row 0 all -inf, col 0 all -inf, valid mutual match at (1, 1) and (2, 2)
        sim = torch.tensor(
            [
                [inf, inf, inf],
                [inf, 0.8, 0.1],
                [inf, 0.2, 0.9],
            ],
            dtype=torch.float32,
        )
        ia, ib = mutual_nn(sim)
        self.assertEqual(ia.tolist(), [1, 2])
        self.assertEqual(ib.tolist(), [1, 2])


class TestMatchTemplates(unittest.TestCase):
    def test_chunked_vs_unchunked_equivalence_and_cross_check(self):
        g = torch.Generator().manual_seed(7)
        T, N, Nq, C = 7, 15, 11, 32
        q_feats = torch.nn.functional.normalize(torch.randn(Nq, C, generator=g), dim=-1)
        t_feats = torch.nn.functional.normalize(torch.randn(T, N, C, generator=g), dim=-1).half()
        t_valid = torch.rand(T, N, generator=g) > 0.3
        # Make template 3 completely invalid to test all-invalid handling
        t_valid[3] = False

        with mock.patch.object(matching_mod, "MAX_SIM_ENTRIES", 1e9):
            res_full = match_templates(q_feats, t_feats, t_valid)

        for entries in (1, Nq * N, 2 * Nq * N):
            with mock.patch.object(matching_mod, "MAX_SIM_ENTRIES", entries):
                res_chunk = match_templates(q_feats, t_feats, t_valid)
            for key in ("nn_qt", "best_sim", "mutual", "score_sum", "count"):
                torch.testing.assert_close(res_chunk[key], res_full[key], atol=0.0, rtol=0.0)

        # Template 3 has no valid patches
        self.assertEqual(int(res_full["count"][3]), 0)
        self.assertEqual(float(res_full["score_sum"][3]), 0.0)
        self.assertEqual(float(res_full["best_sim"][3].abs().max()), 0.0)
        self.assertFalse(bool(res_full["mutual"][3].any()))

        # Cross-check against mutual_nn template by template
        for ti in range(T):
            sim = q_feats.float() @ t_feats[ti].float().T
            sim = sim.masked_fill(~t_valid[ti][None, :], float("-inf"))
            ia, ib = mutual_nn(sim)
            self.assertEqual(int(res_full["count"][ti]), len(ia))
            if len(ia) > 0:
                self.assertEqual(res_full["nn_qt"][ti, ia].tolist(), ib.tolist())
                torch.testing.assert_close(
                    res_full["score_sum"][ti],
                    sim[ia, ib].sum(),
                    atol=1e-5,
                    rtol=1e-5,
                )

    def test_empty_dimensions(self):
        res = match_templates(
            torch.zeros(0, 8), torch.zeros(3, 5, 8), torch.ones(3, 5, dtype=torch.bool)
        )
        self.assertEqual(res["nn_qt"].shape, (3, 0))
        self.assertEqual(res["count"].tolist(), [0, 0, 0])
        self.assertEqual(res["score_sum"].tolist(), [0.0, 0.0, 0.0])


class TestSolvePnPRansac(unittest.TestCase):
    def setUp(self):
        self.K = np.array(
            [[572.4, 0.0, 320.0], [0.0, 573.6, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def test_synthetic_exact_pose_recovery_and_outliers(self):
        rng = np.random.default_rng(101)
        pts3d = rng.uniform(-80.0, 80.0, size=(30, 3))
        rvec_gt = np.array([0.4, -0.6, 0.25], dtype=np.float64)
        R_gt, _ = cv2.Rodrigues(rvec_gt)
        t_gt = np.array([25.0, -15.0, 620.0], dtype=np.float64)

        pts_c = (R_gt @ pts3d.T).T + t_gt
        proj = (self.K @ pts_c.T).T
        pts2d = proj[:, :2] / proj[:, 2:3]

        # Exact recovery without outliers
        res = solve_pnp_ransac(pts3d, pts2d, self.K, reproj_thr=2.0, iters=200)
        self.assertTrue(res["ok"])
        self.assertEqual(len(res["inliers"]), 30)
        cos = np.clip((np.trace(res["R"] @ R_gt.T) - 1.0) / 2.0, -1.0, 1.0)
        rot_err_deg = float(np.degrees(np.arccos(cos)))
        self.assertLess(rot_err_deg, 1e-3)
        self.assertLess(float(np.linalg.norm(res["t"] - t_gt)), 1e-2)

        # With 5 gross outliers
        pts2d_noisy = pts2d.copy()
        pts2d_noisy[:5] += np.array([150.0, -120.0])
        res_out = solve_pnp_ransac(pts3d, pts2d_noisy, self.K, reproj_thr=2.0, iters=300)
        self.assertTrue(res_out["ok"])
        self.assertGreaterEqual(len(res_out["inliers"]), 25)
        self.assertLess(float(np.linalg.norm(res_out["t"] - t_gt)), 1e-1)

    def test_fewer_than_four_points_and_length_mismatch(self):
        for n in (0, 1, 3):
            res = solve_pnp_ransac(np.zeros((n, 3)), np.zeros((n, 2)), self.K)
            self.assertFalse(res["ok"])
            self.assertEqual(len(res["inliers"]), 0)
        res_mis = solve_pnp_ransac(np.zeros((6, 3)), np.zeros((5, 2)), self.K)
        self.assertFalse(res_mis["ok"])

    def test_negative_or_zero_tz_rejected(self):
        pts3d = np.random.default_rng(5).uniform(-50.0, 50.0, size=(12, 3))
        pts2d = np.random.default_rng(6).uniform(100.0, 400.0, size=(12, 2))
        rvec = np.zeros((3, 1), dtype=np.float64)
        for tz in (0.0, -300.0):
            tvec = np.array([[0.0], [0.0], [tz]], dtype=np.float64)
            inliers = np.arange(10, dtype=np.int32).reshape(-1, 1)
            with mock.patch.object(cv2, "solvePnPRansac", return_value=(True, rvec, tvec, inliers)):
                with mock.patch.object(cv2, "solvePnPRefineLM", return_value=(rvec, tvec)):
                    res = solve_pnp_ransac(pts3d, pts2d, self.K)
            self.assertFalse(res["ok"])
            self.assertEqual(len(res["inliers"]), 0)


class TestRotationBetween(unittest.TestCase):
    def _assert_valid_rotation(self, R, a, b):
        self.assertEqual(R.shape, (3, 3))
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=12)
        a_u = np.asarray(a, dtype=np.float64)
        b_u = np.asarray(b, dtype=np.float64)
        a_u /= np.linalg.norm(a_u)
        b_u /= np.linalg.norm(b_u)
        np.testing.assert_allclose(R @ a_u, b_u, atol=1e-12)

    def test_identical_orthogonal_and_antiparallel(self):
        # Identical (including non-unit scale)
        R_id = rotation_between([0.0, 0.0, 2.5], [0.0, 0.0, 7.0])
        np.testing.assert_allclose(R_id, np.eye(3), atol=1e-12)

        # Orthogonal pairs
        for a, b in (
            ([1, 0, 0], [0, 1, 0]),
            ([0, 1, 0], [0, 0, 1]),
            ([0, 0, 1], [1, 0, 0]),
            ([1, 1, 0], [-1, 1, 0]),
        ):
            R = rotation_between(a, b)
            self._assert_valid_rotation(R, a, b)
            self.assertAlmostEqual(float(np.trace(R)), 1.0, places=12)  # 90 deg -> trace = 1

        # Anti-parallel pairs (axes + diagonal)
        for v in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -2, 3]):
            R = rotation_between(v, -np.asarray(v))
            self._assert_valid_rotation(R, v, -np.asarray(v))
            self.assertAlmostEqual(float(np.trace(R)), -1.0, places=12)  # 180 deg -> trace = -1


class TestPoseFromTemplate(unittest.TestCase):
    def test_identity_scale_and_ray_alignment(self):
        K_t = np.array([[500.0, 0.0, 319.5], [0.0, 500.0, 239.5], [0.0, 0.0, 1.0]])
        K_q = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
        R_t = cv2.Rodrigues(np.array([0.3, -0.2, 0.5]))[0]
        t_t = np.array([0.0, 0.0, 400.0])
        crop_t = (220.0, 140.0, 200.0)  # center at (319.5, 239.5) == optical axis

        # Identical camera and crop -> exact identity
        R, t = pose_from_template(R_t, t_t, K_t, crop_t, K_t, crop_t)
        np.testing.assert_allclose(R, R_t, atol=1e-12)
        np.testing.assert_allclose(t, t_t, atol=1e-12)

        # Twice as big in query crop -> half the depth, same focal length
        crop_big = (120.0, 40.0, 400.0)
        R_s, t_s = pose_from_template(R_t, t_t, K_t, crop_t, K_t, crop_big)
        np.testing.assert_allclose(R_s, R_t, atol=1e-12)
        np.testing.assert_allclose(t_s, 0.5 * t_t, atol=1e-12)

        # Off-center query crop and different focal length: t projects to exact query crop center
        crop_q = (420.0, 60.0, 150.0)
        R_q, t_q = pose_from_template(R_t, t_t, K_t, crop_t, K_q, crop_q)
        np.testing.assert_allclose(R_q @ R_q.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(R_q)), 1.0, places=12)
        proj = K_q @ t_q
        u_q, v_q = proj[0] / proj[2], proj[1] / proj[2]
        expected_u = crop_q[0] + crop_q[2] / 2.0 - 0.5
        expected_v = crop_q[1] + crop_q[2] / 2.0 - 0.5
        self.assertAlmostEqual(u_q, expected_u, places=9)
        self.assertAlmostEqual(v_q, expected_v, places=9)
        expected_norm = np.linalg.norm(t_t) * (crop_t[2] / crop_q[2]) * (K_q[0, 0] / K_t[0, 0])
        self.assertAlmostEqual(float(np.linalg.norm(t_q)), expected_norm, places=9)


if __name__ == "__main__":
    unittest.main()
