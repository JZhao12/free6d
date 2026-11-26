"""Unit tests for bop_meta, trimesh_utils, dataloader I/O, pyrender import order, and PoseEstimator (pure CPU)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image

from src.dataloader.base_bop import BaseBOP
from src.dataloader.bop import load_rgb_uint8
from src.pose.estimator import PoseConfig, PoseEstimator
from src.pose.geometry import PATCH, crop_intrinsics, patch_centers
from src.utils.trimesh_utils import as_mesh

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestBopMeta(unittest.TestCase):
    def test_all_seven_bop_datasets(self):
        from src.utils import bop_meta

        expected_datasets = ("lmo", "tless", "tudl", "icbin", "itodd", "hb", "ycbv")
        self.assertEqual(bop_meta.BOP23_DATASETS, expected_datasets)

        for ds in expected_datasets:
            expected_split = "test_primesense" if ds in ("tless", "hb") else "test"
            self.assertEqual(bop_meta.split_name(ds), expected_split)
            self.assertEqual(bop_meta.split_dashed(ds), expected_split.replace("_", "-"))

            expected_cad = "models_cad" if ds == "tless" else "models"
            self.assertEqual(bop_meta.cad_dir_name(ds), expected_cad)
            self.assertEqual(
                bop_meta.cad_dir(f"/data/{ds}", ds),
                os.path.join(f"/data/{ds}", expected_cad),
            )

            expected_hw = (540, 720) if ds == "tless" else (480, 640)
            self.assertEqual(bop_meta.seg_template_hw(ds), expected_hw)

            self.assertEqual(
                bop_meta.default_prediction_filename(ds),
                f"CustomSam2AutomaticMaskGenerator_template_pyrender0_aggavg_5_{ds}.json",
            )

        # Custom prediction filename options and tless substring handling
        self.assertEqual(bop_meta.seg_template_hw("tless_custom"), (540, 720))
        self.assertEqual(
            bop_meta.default_prediction_filename(
                "ycbv", rendering="pbr", level=1, agg="avg_3", seg_name="Seg"
            ),
            "Seg_template_pbr1_aggavg_3_ycbv.json",
        )


class TestTrimeshAsMesh(unittest.TestCase):
    def test_single_mesh_passthrough(self):
        box = trimesh.creation.box(extents=(1.0, 2.0, 3.0))
        self.assertIs(as_mesh(box), box)

    def test_multi_node_scene_preserves_colors_and_transforms(self):
        box_red = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        box_red.visual.vertex_colors = np.tile(
            np.array([255, 0, 0, 255], dtype=np.uint8), (len(box_red.vertices), 1)
        )
        box_blue = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        box_blue.visual.vertex_colors = np.tile(
            np.array([0, 0, 255, 255], dtype=np.uint8), (len(box_blue.vertices), 1)
        )

        scene = trimesh.Scene()
        t_red = np.eye(4)
        t_red[:3, 3] = [10.0, 0.0, 0.0]
        t_blue = np.eye(4)
        t_blue[:3, 3] = [-5.0, 20.0, 3.0]
        scene.add_geometry(box_red, node_name="red_node", transform=t_red)
        scene.add_geometry(box_blue, node_name="blue_node", transform=t_blue)

        merged = as_mesh(scene)
        self.assertIsInstance(merged, trimesh.Trimesh)
        self.assertEqual(len(merged.faces), len(box_red.faces) + len(box_blue.faces))

        # Node transforms must be baked into world coordinates
        np.testing.assert_allclose(merged.bounds[0], [-5.5, -0.5, -0.5], atol=1e-5)
        np.testing.assert_allclose(merged.bounds[1], [10.5, 20.5, 3.5], atol=1e-5)

        # Vertex/face colors must be preserved (red and blue present, not dropped to grey)
        vcolors = np.asarray(merged.visual.vertex_colors)
        has_red = np.any((vcolors[:, 0] == 255) & (vcolors[:, 1] == 0) & (vcolors[:, 2] == 0))
        has_blue = np.any((vcolors[:, 0] == 0) & (vcolors[:, 1] == 0) & (vcolors[:, 2] == 255))
        self.assertTrue(has_red, "Red vertex color was lost during as_mesh")
        self.assertTrue(has_blue, "Blue vertex color was lost during as_mesh")

        # Also verify face-colored scene preserves face colors
        f_a = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        f_a.visual.face_colors = np.tile(
            np.array([0, 255, 0, 255], dtype=np.uint8), (len(f_a.faces), 1)
        )
        f_b = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        f_b.visual.face_colors = np.tile(
            np.array([255, 255, 0, 255], dtype=np.uint8), (len(f_b.faces), 1)
        )
        scene_f = trimesh.Scene()
        scene_f.add_geometry(f_a, transform=t_red)
        scene_f.add_geometry(f_b, transform=t_blue)
        merged_f = as_mesh(scene_f)
        fcolors = np.asarray(merged_f.visual.face_colors)
        self.assertTrue(np.any((fcolors[:, 0] == 0) & (fcolors[:, 1] == 255) & (fcolors[:, 2] == 0)))
        self.assertTrue(
            np.any((fcolors[:, 0] == 255) & (fcolors[:, 1] == 255) & (fcolors[:, 2] == 0))
        )

    def test_empty_scene_raises(self):
        with self.assertRaises(ValueError):
            as_mesh(trimesh.Scene())


class TestLoadRgbUint8AndFindImageDir(unittest.TestCase):
    def test_load_rgb_uint8_8bit_and_16bit_bright_and_dark(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1) 8-bit grayscale
            gray = np.array([[0, 128], [64, 255]], dtype=np.uint8)
            p_gray = os.path.join(tmpdir, "gray.png")
            Image.fromarray(gray, mode="L").save(p_gray)
            out_gray = load_rgb_uint8(p_gray)
            self.assertEqual(out_gray.dtype, np.uint8)
            self.assertEqual(out_gray.shape, (2, 2, 3))
            for c in range(3):
                np.testing.assert_array_equal(out_gray[..., c], gray)

            # 2) 8-bit RGB
            rgb = np.array(
                [[[10, 20, 30], [40, 50, 60]], [[70, 80, 90], [200, 210, 220]]],
                dtype=np.uint8,
            )
            p_rgb = os.path.join(tmpdir, "rgb.png")
            Image.fromarray(rgb, mode="RGB").save(p_rgb)
            out_rgb = load_rgb_uint8(p_rgb)
            self.assertEqual(out_rgb.dtype, np.uint8)
            np.testing.assert_array_equal(out_rgb, rgb)

            # 3) Bright 16-bit (I;16 TIFF & PNG)
            bright16 = np.array([[0, 32768], [16384, 65535]], dtype=np.uint16)
            for ext in (".tif", ".png"):
                p_b16 = os.path.join(tmpdir, f"bright16{ext}")
                Image.fromarray(bright16).save(p_b16)
                out_b16 = load_rgb_uint8(p_b16)
                self.assertEqual(out_b16.dtype, np.uint8)
                self.assertEqual(out_b16.shape, (2, 2, 3))
                self.assertEqual(int(out_b16[0, 0, 0]), 0)
                self.assertIn(int(out_b16[0, 1, 0]), (127, 128))
                self.assertEqual(int(out_b16[1, 1, 0]), 255)
                np.testing.assert_array_equal(out_b16[..., 0], out_b16[..., 1])
                np.testing.assert_array_equal(out_b16[..., 0], out_b16[..., 2])

            # 4) DARK 16-bit (max <= 255): MUST still divide by 65535, NOT stay at 200!
            dark16 = np.array([[0, 100], [150, 200]], dtype=np.uint16)
            for ext in (".tif", ".png"):
                p_d16 = os.path.join(tmpdir, f"dark16{ext}")
                Image.fromarray(dark16).save(p_d16)
                out_d16 = load_rgb_uint8(p_d16)
                self.assertEqual(out_d16.dtype, np.uint8)
                self.assertEqual(out_d16.shape, (2, 2, 3))
                # 200 / 65535 * 255 ~= 0.778 -> truncated uint8 is 0 (at most 1 if rounded)
                self.assertLessEqual(
                    int(out_d16.max()),
                    1,
                    f"Dark 16-bit {ext} was not rescaled by 65535 (max={out_d16.max()})",
                )

    def test_find_image_dir_ignores_junk_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # rgb/ with .DS_Store, Thumbs.db, README.txt and .png
            scene_rgb = os.path.join(tmpdir, "000001")
            rgb_dir = os.path.join(scene_rgb, "rgb")
            os.makedirs(rgb_dir)
            for fname in (".DS_Store", "Thumbs.db", "notes.txt", "000000.png"):
                open(os.path.join(rgb_dir, fname), "wb").close()
            found_dir, ext = BaseBOP.find_image_dir(scene_rgb)
            self.assertEqual(found_dir, rgb_dir)
            self.assertEqual(ext, ".png")

            # gray/ with .DS_Store and .tif
            scene_gray = os.path.join(tmpdir, "000002")
            gray_dir = os.path.join(scene_gray, "gray")
            os.makedirs(gray_dir)
            for fname in (".DS_Store", "000000.tif"):
                open(os.path.join(gray_dir, fname), "wb").close()
            found_dir, ext = BaseBOP.find_image_dir(scene_gray)
            self.assertEqual(found_dir, gray_dir)
            self.assertEqual(ext, ".tif")

            # Only junk files -> FileNotFoundError
            scene_empty = os.path.join(tmpdir, "000003")
            os.makedirs(os.path.join(scene_empty, "rgb"))
            open(os.path.join(scene_empty, "rgb", ".DS_Store"), "wb").close()
            with self.assertRaises(FileNotFoundError):
                BaseBOP.find_image_dir(scene_empty)

            # Missing rgb/ and gray/ -> FileNotFoundError
            scene_missing = os.path.join(tmpdir, "000004")
            os.makedirs(scene_missing)
            with self.assertRaises(FileNotFoundError):
                BaseBOP.find_image_dir(scene_missing)


class TestPyrenderImportOrder(unittest.TestCase):
    def _run_import_probe(self, extra_env):
        with tempfile.TemporaryDirectory() as stub_dir:
            # Stub pyrender records PYOPENGL_PLATFORM and DISPLAY at the exact moment it is imported
            with open(os.path.join(stub_dir, "pyrender.py"), "w") as f:
                f.write(
                    "import os\n"
                    "OBSERVED_PLATFORM = os.environ.get('PYOPENGL_PLATFORM')\n"
                    "OBSERVED_DISPLAY = os.environ.get('DISPLAY')\n"
                )
            env = {k: v for k, v in os.environ.items() if k not in ("PYOPENGL_PLATFORM", "DISPLAY")}
            env.update(extra_env)
            env["PYTHONPATH"] = stub_dir + os.pathsep + REPO_ROOT
            code = (
                "import json, src.poses.pyrender, pyrender; "
                "print(json.dumps({'platform': pyrender.OBSERVED_PLATFORM, "
                "'display': pyrender.OBSERVED_DISPLAY}))"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_pyopengl_platform_set_before_import_pyrender(self):
        res = self._run_import_probe({})
        self.assertEqual(res["platform"], "egl")
        self.assertIsNone(res["display"])

        # Respect explicit override via setdefault
        res_override = self._run_import_probe({"PYOPENGL_PLATFORM": "osmesa"})
        self.assertEqual(res_override["platform"], "osmesa")


class _RollAwareMockExtractor:
    """Pure-CPU mock extractor: returns high-scoring features ONLY for a chosen query roll."""

    def __init__(self, target_roll_idx, dim=16):
        self.target_roll_idx = target_roll_idx
        self.dim = dim

    def extract(self, imgs):
        # imgs: (B, 3, S, S) where B == len(ks)
        B, _, S, _ = imgs.shape
        N = (S // PATCH) ** 2
        feats = torch.zeros((B, N, self.dim), dtype=torch.float32)
        # Non-target rolls get feature vector e_1 (orthogonal to template feature e_0)
        feats[:, :, 1] = 1.0
        # Target roll gets feature vector e_0 (cosine similarity 1.0 with template 0)
        feats[self.target_roll_idx, :, 1] = 0.0
        feats[self.target_roll_idx, :, 0] = 1.0
        return feats


class _MockBank:
    def __init__(self, entry):
        self.entry = entry

    def get(self, obj_id):
        return self.entry


class _RefineMockRenderer:
    """
    Pure-CPU mock renderer for testing PoseEstimator._refine status sync.
    Encodes the call index in RGB channel 0 and emits a depth map with >64 valid pixels
    (and <1024 pixels at S=64 to also verify scaled min_render_px).
    """

    def __init__(self, pts3d_grid, R_gt, t_gt, K_c, S):
        self.pts3d_grid = pts3d_grid  # (N, 3) model coordinates for each patch
        self.R_gt = R_gt
        self.t_gt = t_gt
        self.K_c = K_c
        self.S = S
        self.calls = 0

    def render(self, obj_id, T_m2c, K, hw):
        H, W = hw
        rgb = np.zeros((H, W, 3), dtype=np.uint8)
        rgb[..., 0] = min(255, self.calls + 1)  # tag which refine iteration rendered this
        depth = np.zeros((H, W), dtype=np.float32)

        R = T_m2c[:3, :3]
        t = T_m2c[:3, 3]
        # Fill 10x10 region inside each 16x16 patch (16 * 100 = 1600? Wait: use 8x8 -> 16*64=1024?
        # Use 12x12 inside 4 patches or 5x5? Wait: patch cover >= 0.5 needs >= 128 px per patch!
        # Let's fill 12x12 = 144 px (cover=144/256=0.5625 >= 0.5) in 12 of 16 patches -> 1728 px,
        # OR fill 12x12 in 6 patches -> 864 px (< 1024, >= 64) so min_render_px scaling is also verified!
        # Wait: we need >= min_inliers (say min_inliers=8 -> 10 patches * 12*12? No, 8 patches * 10*13=130 -> 1040.
        # Better: for min_inliers=6 -> 6 patches * 144 = 864 px < 1024 and >= 64!).
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        G = self.S // PATCH
        for p in range(len(self.pts3d_grid)):
            if self.pts3d_grid[p] is None:
                continue
            pi, pj = divmod(p, G)
            X_m = self.pts3d_grid[p]
            # Depth Z at patch center pixel so backproject_to_model recovers X_m when rendered at (R, t)
            # Note: backproject_to_model computes X_m = R^T (X_c - t), so set Z = (R X_m + t)_z
            # AND we want the rendered pose at call 0 to have X_m at each patch center under (R, t):
            # If we compute Z from the actual T_m2c so every pixel in the patch back-projects near X_m:
            X_c = R @ X_m + t
            z_val = float(X_c[2])
            if z_val <= 1.0:
                continue
            y0, x0 = pi * PATCH + 2, pj * PATCH + 2
            depth[y0 : y0 + 12, x0 : x0 + 12] = z_val
        self.calls += 1
        return rgb, depth


class _RefineMockExtractor:
    """
    Produces orthogonal patch features for query and rendered images:
    - Query crop: exact unit basis e_p for each patch p.
    - Render #1 (initial fallback pose): 0.6 * e_p + 0.8 * e_noise (mutual NN matches p<->p, fm ~ 0.6).
    - Render #2 (refined pose): 1.0 * e_p if improve=True (fm ~ 1.0 > 0.6), else 0.1 * e_p (fm drops).
    """

    def __init__(self, S, improve=True):
        self.S = S
        self.N = (S // PATCH) ** 2
        self.dim = self.N + 1
        self.improve = improve
        self.extract_calls = 0

    def extract(self, imgs):
        B = imgs.shape[0]
        feats = torch.zeros((B, self.N, self.dim), dtype=torch.float32)
        eye = torch.eye(self.N, dtype=torch.float32)
        if self.extract_calls == 0:
            # Query crop extraction
            feats[:, :, : self.N] = eye
        elif self.extract_calls == 1:
            # First refine render (it == 0)
            feats[:, :, : self.N] = 0.6 * eye
            feats[:, :, self.N] = 0.8
        else:
            # Subsequent refine render (it >= 1)
            if self.improve:
                feats[:, :, : self.N] = eye
            else:
                feats[:, :, : self.N] = 0.1 * eye
                feats[:, :, self.N] = float(np.sqrt(1.0 - 0.01))
        self.extract_calls += 1
        return feats


class TestPoseEstimatorCPU(unittest.TestCase):
    def test_fallback_searches_all_four_query_rolls_and_rotates_pose(self):
        S = 64
        N = (S // PATCH) ** 2
        H, W = 128, 128
        # Camera centered at (63.5, 63.5) and query mask centered at (63.5, 63.5)
        K = np.array([[200.0, 0.0, 63.5], [0.0, 200.0, 63.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        mask = np.zeros((H, W), dtype=bool)
        mask[32:96, 32:96] = True
        image = np.full((H, W, 3), 128, dtype=np.uint8)

        # Template 0 has only 2 valid patches (< 4 -> PnP cannot run -> guaranteed fallback)
        t_feats = torch.zeros((2, N, 16), dtype=torch.float16)
        t_feats[0, :2, 0] = 1.0  # matches target roll feature e_0
        t_feats[1, :2, 2] = 1.0  # orthogonal to everything
        t_valid = torch.zeros((2, N), dtype=torch.bool)
        t_valid[:, :2] = True

        R_t = cv2.Rodrigues(np.array([0.2, -0.3, 0.1]))[0]
        t_t = np.array([0.0, 0.0, 400.0], dtype=np.float64)
        T_t = np.eye(4, dtype=np.float64)
        T_t[:3, :3] = R_t
        T_t[:3, 3] = t_t

        entry = {
            "feats": t_feats,
            "valid": t_valid,
            "xyz": torch.zeros((2, N, 3), dtype=torch.float32),
            "poses": torch.from_numpy(np.stack([T_t, T_t])),
            "K": torch.from_numpy(np.stack([K, K])),
            "crops": torch.tensor([[32.0, 32.0, 64.0], [32.0, 32.0, 64.0]], dtype=torch.float64),
        }

        for target_k in (0, 1, 2, 3):
            cfg = PoseConfig(crop_size=S, q_rolls=4, min_inliers=8, refine_iters=0, n_hyp=1)
            est = PoseEstimator(
                _RollAwareMockExtractor(target_roll_idx=target_k, dim=16),
                _MockBank(entry),
                renderer=None,
                cfg=cfg,
                device="cpu",
            )
            results = est.estimate_image(image, K, [{"obj_id": 1, "mask": mask, "score": 0.9}])
            res = results[0]
            self.assertTrue(res["fallback"])
            self.assertEqual(res["roll"], target_k)
            self.assertEqual(res["template"], 0)
            self.assertEqual(res["n_inliers"], 0)

            # Verify valid rotation matrix
            R_fb, t_fb = res["R"], res["t"]
            np.testing.assert_allclose(R_fb @ R_fb.T, np.eye(3), atol=1e-10)
            self.assertAlmostEqual(float(np.linalg.det(R_fb)), 1.0, places=10)

            # Physical check: a 3D model point that projects to (cx + 10, cy) in the template
            # (hence at (cx + 10, cy) in rot90(query, k)) must project under (R_fb, t_fb) to
            # rot90_points_back((cx + 10, cy), k) in the unrotated query!
            # Choose X_c_template = [20, 0, 400] -> projects to u = cx + 200*20/400 = cx + 10, v = cy
            X_c_tpl = np.array([20.0, 0.0, 400.0])
            X_m = R_t.T @ (X_c_tpl - t_t)
            X_c_q = R_fb @ X_m + t_fb
            proj = K @ X_c_q
            u_q, v_q = proj[0] / proj[2], proj[1] / proj[2]
            # Expected offset from crop center in unrotated query for k = 0,1,2,3:
            # k=0: (+10, 0), k=1: (0, +10), k=2: (-10, 0), k=3: (0, -10)
            expected_dx, expected_dy = [(10.0, 0.0), (0.0, 10.0), (-10.0, 0.0), (0.0, -10.0)][target_k]
            # Account for crop_pad=1.1 scaling t_fb by 64 / (64*1.1) -> projected offset scales by 1.1
            scale = cfg.crop_pad
            self.assertAlmostEqual(u_q - K[0, 2], expected_dx * scale, places=4)
            self.assertAlmostEqual(v_q - K[1, 2], expected_dy * scale, places=4)

        # Off-center query mask with k=1: object origin must STILL project to query crop center
        # (rotation must be around crop viewing ray, not swinging t around the camera Z-axis)
        mask_off = np.zeros((H, W), dtype=bool)
        mask_off[16:64, 72:120] = True  # crop center at (95.5, 39.5)
        cfg = PoseConfig(crop_size=S, q_rolls=4, min_inliers=8, refine_iters=0, n_hyp=1)
        est_off = PoseEstimator(
            _RollAwareMockExtractor(target_roll_idx=1, dim=16),
            _MockBank(entry),
            renderer=None,
            cfg=cfg,
            device="cpu",
        )
        res_off = est_off.estimate_image(image, K, [{"obj_id": 1, "mask": mask_off, "score": 0.9}])[0]
        self.assertTrue(res_off["fallback"])
        self.assertEqual(res_off["roll"], 1)
        proj_origin = K @ res_off["t"]
        u0, v0 = proj_origin[0] / proj_origin[2], proj_origin[1] / proj_origin[2]
        self.assertAlmostEqual(u0, 95.5, places=3)
        self.assertAlmostEqual(v0, 39.5, places=3)

    def test_refine_syncs_fallback_status_and_inliers(self):
        S = 64
        N = (S // PATCH) ** 2  # 16
        H, W = 128, 128
        K = np.array([[200.0, 0.0, 63.5], [0.0, 200.0, 63.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        mask = np.zeros((H, W), dtype=bool)
        mask[32:96, 32:96] = True
        image = np.full((H, W, 3), 128, dtype=np.uint8)

        # Compute exact crop_intrinsics for this mask with crop_pad=1.0
        crop = (32.0, 32.0, 64.0)
        K_c = crop_intrinsics(K, *crop, S)

        # Construct a ground-truth pose and 6 non-coplanar model points that project to 6 patch centers
        # 6 patches * 144 px = 864 px (< 1024, >= 64 -> also verifies scaled min_render_px at S=64!)
        R_gt = cv2.Rodrigues(np.array([0.15, -0.25, 0.2]))[0]
        t_gt = np.array([5.0, -3.0, 420.0], dtype=np.float64)
        centers = patch_centers(S).numpy()
        active_patches = [0, 2, 5, 7, 10, 15]  # 6 patches across the 4x4 grid
        depths_gt = [390.0, 440.0, 410.0, 460.0, 400.0, 450.0]  # non-coplanar depths
        pts3d_grid = [None] * N
        # Wait: in _refine, backproject_to_model backprojects rendered depth using cur=(R_init, t_init),
        # and then PnP solves for (R, t) from (r_xyz, q_pts).
        # To make r_xyz equal known X_m that projects to q_pts under (R_gt, t_gt), construct X_m from (R_init, t_init)
        # by letting R_init = R_gt, t_init = t_gt + delta so at it=0 backprojection of depth_z at patch center
        # yields exact 3D points whose projection under R_init is patch center (identity solve -> 6 inliers!).
        for p, z in zip(active_patches, depths_gt):
            u, v = centers[p]
            x_c = np.array([(u - K_c[0, 2]) * z / K_c[0, 0], (v - K_c[1, 2]) * z / K_c[1, 1], z])
            pts3d_grid[p] = R_gt.T @ (x_c - t_gt)

        # Empty template bank (0 valid patches -> coarse PnP fails -> fallback candidate at (R_gt, t_gt))
        T_init = np.eye(4, dtype=np.float64)
        T_init[:3, :3] = R_gt
        T_init[:3, 3] = t_gt
        entry = {
            "feats": torch.zeros((1, N, N + 1), dtype=torch.float16),
            "valid": torch.zeros((1, N), dtype=torch.bool),
            "xyz": torch.zeros((1, N, 3), dtype=torch.float32),
            "poses": torch.from_numpy(T_init[None]),
            "K": torch.from_numpy(K[None]),
            "crops": torch.tensor([[32.0, 32.0, 64.0]], dtype=torch.float64),
        }

        # Case 1: Refine improves fm (steps >= 1) -> fallback must flip False and n_inliers >= 6!
        cfg = PoseConfig(
            crop_size=S, crop_pad=1.0, q_rolls=1, min_inliers=6,
            refine_iters=1, refine_radius=0.5, n_hyp=1,
        )
        est_ok = PoseEstimator(
            _RefineMockExtractor(S, improve=True),
            _MockBank(entry),
            _RefineMockRenderer(pts3d_grid, R_gt, t_gt, K_c, S),
            cfg=cfg,
            device="cpu",
        )
        res_ok = est_ok.estimate_image(image, K, [{"obj_id": 1, "mask": mask, "score": 0.9}])[0]
        self.assertGreaterEqual(res_ok["refine_steps"], 1)
        self.assertFalse(res_ok["fallback"])
        self.assertGreaterEqual(res_ok["n_inliers"], 6)
        # 6 rendered valid patches out of 16 union patches with cosine similarity 1.0 -> 6/16 = 0.375
        self.assertAlmostEqual(res_ok["fm_score"], 6.0 / 16.0, places=4)

        # Case 2: Refine does NOT improve fm (steps == 0) -> fallback stays True, n_inliers stays 0
        est_no = PoseEstimator(
            _RefineMockExtractor(S, improve=False),
            _MockBank(entry),
            _RefineMockRenderer(pts3d_grid, R_gt, t_gt, K_c, S),
            cfg=cfg,
            device="cpu",
        )
        res_no = est_no.estimate_image(image, K, [{"obj_id": 1, "mask": mask, "score": 0.9}])[0]
        self.assertEqual(res_no["refine_steps"], 0)
        self.assertTrue(res_no["fallback"])
        self.assertEqual(res_no["n_inliers"], 0)


if __name__ == "__main__":
    unittest.main()
