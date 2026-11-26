"""Unit tests for src/pose/geometry.py (pure CPU)."""
import unittest

import numpy as np
import torch

from src.pose.geometry import (
    PATCH,
    backproject_to_model,
    box_to_square_crop,
    crop_intrinsics,
    crop_resize,
    mask_to_box,
    normalize_rgb,
    patch_centers,
    patch_pool_centers,
    patch_pool_mask,
    patch_pool_xyz,
    rot90_points_back,
)


class TestMaskToBox(unittest.TestCase):
    def test_empty_mask_returns_none(self):
        self.assertIsNone(mask_to_box(np.zeros((32, 48), dtype=bool)))
        self.assertIsNone(mask_to_box(torch.zeros((32, 48), dtype=torch.bool)))

    def test_single_pixel(self):
        mask = np.zeros((20, 30), dtype=bool)
        mask[7, 13] = True
        self.assertEqual(mask_to_box(mask), (13.0, 7.0, 14.0, 8.0))
        self.assertEqual(mask_to_box(torch.from_numpy(mask)), (13.0, 7.0, 14.0, 8.0))

    def test_rectangle_and_disjoint_pixels(self):
        mask = np.zeros((40, 50), dtype=bool)
        mask[5:12, 10:25] = True
        mask[30, 40] = True
        self.assertEqual(mask_to_box(mask), (10.0, 5.0, 41.0, 31.0))


class TestCropResizeAndIntrinsics(unittest.TestCase):
    def test_crop_resize_identity(self):
        img = torch.arange(3 * 32 * 32, dtype=torch.float32).reshape(3, 32, 32)
        out_lin = crop_resize(img, left=0.0, top=0.0, side=32.0, out_size=32, mode="bilinear")
        out_nn = crop_resize(img, left=0.0, top=0.0, side=32.0, out_size=32, mode="nearest")
        torch.testing.assert_close(out_lin, img, atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(out_nn, img, atol=0.0, rtol=0.0)

    def test_crop_resize_exact_coordinate_mapping(self):
        # Image encoding exact pixel indices (u, v) in channels 0 and 1
        H, W = 64, 80
        v, u = torch.meshgrid(
            torch.arange(H, dtype=torch.float32),
            torch.arange(W, dtype=torch.float32),
            indexing="ij",
        )
        img = torch.stack((u, v), dim=0)  # (2, H, W)
        left, top, side, out_size = 12.5, 8.25, 32.0, 16
        out = crop_resize(img, left, top, side, out_size, mode="bilinear")
        s = side / out_size
        j = torch.arange(out_size, dtype=torch.float32)
        i = torch.arange(out_size, dtype=torch.float32)
        expected_u = left + (j + 0.5) * s - 0.5
        expected_v = top + (i + 0.5) * s - 0.5
        ey, ex = torch.meshgrid(expected_v, expected_u, indexing="ij")
        torch.testing.assert_close(out[0], ex, atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(out[1], ey, atol=1e-4, rtol=1e-5)

    def test_crop_resize_zero_pads_outside_bounds(self):
        img = torch.ones((1, 16, 16), dtype=torch.float32)
        out = crop_resize(img, left=-16.0, top=-16.0, side=16.0, out_size=16, mode="nearest")
        self.assertEqual(float(out.abs().max()), 0.0)

    def test_crop_intrinsics_projection_consistency(self):
        K = np.array(
            [[572.4114, 0.0, 325.2611], [0.0, 573.57043, 242.04899], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        # Identity crop leaves K unchanged
        np.testing.assert_allclose(crop_intrinsics(K, 0.0, 0.0, 64.0, 64), K, atol=1e-12)

        left, top, side, out_size = 113.5, 47.25, 224.0, 112
        s = side / out_size
        Kc = crop_intrinsics(K, left, top, side, out_size)

        rng = np.random.default_rng(42)
        X_c = rng.uniform([-100, -100, 300], [100, 100, 900], size=(25, 3))
        p_src = (K @ X_c.T).T
        u_src = p_src[:, 0] / p_src[:, 2]
        v_src = p_src[:, 1] / p_src[:, 2]

        p_crop = (Kc @ X_c.T).T
        j_crop = p_crop[:, 0] / p_crop[:, 2]
        i_crop = p_crop[:, 1] / p_crop[:, 2]

        # Docstring relation: u = left + (j + 0.5) * s - 0.5
        np.testing.assert_allclose(left + (j_crop + 0.5) * s - 0.5, u_src, atol=1e-10)
        np.testing.assert_allclose(top + (i_crop + 0.5) * s - 0.5, v_src, atol=1e-10)


class TestBackprojectToModel(unittest.TestCase):
    def test_backproject_roundtrip_and_invalid_mask(self):
        K = np.array(
            [[600.0, 0.0, 31.5], [0.0, 580.0, 23.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        # Arbitrary proper rotation via QR
        rng = np.random.default_rng(123)
        A = rng.normal(size=(3, 3))
        R, _ = np.linalg.qr(A)
        if np.linalg.det(R) < 0:
            R[:, 0] *= -1
        t = np.array([35.0, -20.0, 550.0], dtype=np.float64)

        H, W = 48, 64
        # Build synthetic depth map for known pixels by choosing camera-frame depth Z
        depth = torch.zeros((H, W), dtype=torch.float32)
        pixels = [(10, 15, 450.0), (20, 40, 620.5), (35, 5, 510.25), (0, 63, 700.0)]
        expected = {}
        for v, u, z in pixels:
            depth[v, u] = z
            x_c = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
            x_m = R.T @ (x_c - t)
            expected[(v, u)] = x_m

        xyz_m, valid = backproject_to_model(depth, K, R, t)
        self.assertEqual(xyz_m.shape, (H, W, 3))
        self.assertEqual(valid.shape, (H, W))
        self.assertEqual(int(valid.sum()), len(pixels))

        # Invalid pixels must be exact zeros
        self.assertEqual(float(xyz_m[~valid].abs().max()), 0.0)
        for (v, u), x_m in expected.items():
            self.assertTrue(bool(valid[v, u]))
            np.testing.assert_allclose(xyz_m[v, u].numpy(), x_m, atol=1e-3, rtol=1e-5)


class TestRot90PointsBack(unittest.TestCase):
    def test_all_k_match_torch_rot90_roundtrip(self):
        S = 64
        sample_pts = [(0, 0), (5, 17), (31, 32), (63, 0), (0, 63), (63, 63), (41, 12)]
        for k in (0, 1, 2, 3, 4, -1):
            rot_pts = []
            for x, y in sample_pts:
                img = torch.zeros((S, S), dtype=torch.float32)
                img[y, x] = 1.0
                r_img = torch.rot90(img, k, dims=(-2, -1))
                nz = torch.nonzero(r_img)
                self.assertEqual(nz.shape[0], 1)
                y_r, x_r = float(nz[0, 0]), float(nz[0, 1])
                rot_pts.append([x_r, y_r])

            rot_t = torch.tensor(rot_pts, dtype=torch.float32)
            expected_t = torch.tensor(sample_pts, dtype=torch.float32)
            back_t = rot90_points_back(rot_t, k, S)
            torch.testing.assert_close(back_t, expected_t, atol=0.0, rtol=0.0)

            rot_np = np.array(rot_pts, dtype=np.float64)
            back_np = rot90_points_back(rot_np, k, S)
            self.assertIsInstance(back_np, np.ndarray)
            np.testing.assert_allclose(back_np, np.array(sample_pts, dtype=np.float64), atol=0.0)


class TestPatchPooling(unittest.TestCase):
    def test_patch_pool_xyz_full_partial_and_empty(self):
        S = 2 * PATCH  # 32 -> 2x2 = 4 patches
        xyz = torch.full((S, S, 3), 999.0, dtype=torch.float32)  # sentinel in unmasked pixels
        mask = torch.zeros((S, S), dtype=torch.bool)

        # Patch (0, 0) [idx 0]: full patch with constant (1, 2, 3)
        mask[0:PATCH, 0:PATCH] = True
        xyz[0:PATCH, 0:PATCH] = torch.tensor([1.0, 2.0, 3.0])

        # Patch (0, 1) [idx 1]: 2 pixels masked -> mean of (10, 0, 0) and (20, 4, 6) = (15, 2, 3)
        mask[2, PATCH + 3] = True
        xyz[2, PATCH + 3] = torch.tensor([10.0, 0.0, 0.0])
        mask[5, PATCH + 7] = True
        xyz[5, PATCH + 7] = torch.tensor([20.0, 4.0, 6.0])

        # Patch (1, 0) [idx 2]: empty -> xyz (0, 0, 0), cover 0
        # Patch (1, 1) [idx 3]: half patch masked
        mask[PATCH : PATCH + PATCH // 2, PATCH:S] = True
        xyz[PATCH : PATCH + PATCH // 2, PATCH:S] = torch.tensor([-4.0, 8.0, 12.0])

        xyz_p, cover = patch_pool_xyz(xyz, mask)
        self.assertEqual(xyz_p.shape, (4, 3))
        self.assertEqual(cover.shape, (4,))

        torch.testing.assert_close(cover, torch.tensor([1.0, 2.0 / 256.0, 0.0, 0.5]))
        torch.testing.assert_close(xyz_p[0], torch.tensor([1.0, 2.0, 3.0]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(xyz_p[1], torch.tensor([15.0, 2.0, 3.0]), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(xyz_p[2], torch.tensor([0.0, 0.0, 0.0]), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(xyz_p[3], torch.tensor([-4.0, 8.0, 12.0]), atol=1e-5, rtol=1e-5)

        # patch_pool_mask matches cover
        torch.testing.assert_close(patch_pool_mask(mask), cover)

    def test_patch_pool_centers_full_partial_and_empty(self):
        S = 2 * PATCH
        mask = torch.zeros((S, S), dtype=torch.bool)
        # Patch 0 (0, 0): full -> equals patch_centers[0] = (7.5, 7.5)
        mask[0:PATCH, 0:PATCH] = True
        # Patch 1 (0, 1): two pixels at (x=18, y=2) and (x=22, y=6) -> centroid (20.0, 4.0)
        mask[2, 18] = True
        mask[6, 22] = True
        # Patch 2 (1, 0): empty -> fallback to patch_centers[2] = (7.5, 23.5)
        # Patch 3 (1, 1): single pixel at (x=30, y=29) -> (30.0, 29.0)
        mask[29, 30] = True

        pts = patch_pool_centers(mask)
        default_centers = patch_centers(S)
        self.assertEqual(pts.shape, (4, 2))
        torch.testing.assert_close(pts[0], default_centers[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pts[1], torch.tensor([20.0, 4.0]), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(pts[2], default_centers[2], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pts[3], torch.tensor([30.0, 29.0]), atol=1e-4, rtol=1e-4)

    def test_box_to_square_crop_and_normalize_rgb(self):
        left, top, side = box_to_square_crop((10.0, 20.0, 30.0, 60.0), pad=1.5)
        self.assertAlmostEqual(side, 60.0)
        self.assertAlmostEqual(left + 0.5 * side, 20.0)
        self.assertAlmostEqual(top + 0.5 * side, 40.0)

        rgb = np.zeros((4, 6, 3), dtype=np.uint8)
        norm = normalize_rgb(rgb)
        self.assertEqual(norm.shape, (3, 4, 6))
        self.assertEqual(norm.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
