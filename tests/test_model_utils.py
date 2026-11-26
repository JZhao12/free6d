"""Unit tests for src/model/utils.py (pure CPU)."""
import os
import tempfile
import types
import unittest

import numpy as np
import torch

from src.model.utils import Detections, convert_npz_to_json, mask_to_rle, rle_to_mask


class TestRLE(unittest.TestCase):
    def _assert_roundtrip(self, mask):
        rle = mask_to_rle(mask)
        self.assertEqual(rle["size"], list(mask.shape))
        self.assertEqual(sum(rle["counts"]), mask.size)
        if mask.size > 0 and bool(mask[0, 0]):
            self.assertEqual(rle["counts"][0], 0)
        decoded = rle_to_mask(rle)
        self.assertEqual(decoded.shape, mask.shape)
        self.assertEqual(decoded.dtype, bool)
        np.testing.assert_array_equal(decoded, mask.astype(bool))

    def test_empty_full_single_pixel_and_random(self):
        # Empty & full
        self._assert_roundtrip(np.zeros((16, 24), dtype=bool))
        self._assert_roundtrip(np.ones((16, 24), dtype=bool))
        self._assert_roundtrip(np.zeros((0, 0), dtype=bool))

        # 1x1 edge cases
        self._assert_roundtrip(np.array([[False]]))
        self._assert_roundtrip(np.array([[True]]))

        # 1-pixel masks at corners and interior
        for r, c in ((0, 0), (0, 19), (14, 0), (14, 19), (7, 11)):
            m = np.zeros((15, 20), dtype=bool)
            m[r, c] = True
            self._assert_roundtrip(m)

        # Random masks of various shapes and densities
        rng = np.random.default_rng(1234)
        for shape in ((17, 23), (32, 32), (1, 13), (13, 1), (48, 64)):
            for p in (0.05, 0.5, 0.95):
                self._assert_roundtrip(rng.random(shape) < p)


class TestDetectionsLifecycle(unittest.TestCase):
    def _make_sample_detections(self):
        H, W = 64, 64
        masks = torch.zeros((2, H, W), dtype=torch.bool)
        masks[0, 10:30, 10:30] = True
        masks[1, 30:55, 20:50] = True
        boxes = torch.tensor([[10, 10, 30, 30], [20, 30, 50, 55]], dtype=torch.long)
        scores = torch.tensor([0.9, 0.7], dtype=torch.float32)
        object_ids = torch.tensor([0, 3], dtype=torch.long)
        return Detections(
            {"masks": masks, "boxes": boxes, "scores": scores, "object_ids": object_ids}
        )

    def test_clone_torch_and_numpy_states(self):
        # 1) Torch state
        det = self._make_sample_detections()
        cloned = det.clone()
        self.assertNotIn("keys", cloned.keys)
        self.assertEqual(set(cloned.keys), {"masks", "boxes", "scores", "object_ids"})
        for k in det.keys:
            torch.testing.assert_close(getattr(cloned, k), getattr(det, k))
        # Independence check: mutating clone must not mutate original
        cloned.boxes[0, 0] = 999
        cloned.scores[0] = -1.0
        cloned.masks[0, 10, 10] = False
        self.assertEqual(int(det.boxes[0, 0]), 10)
        self.assertAlmostEqual(float(det.scores[0]), 0.9, places=5)
        self.assertTrue(bool(det.masks[0, 10, 10]))

        # 2) Numpy state
        det_np = self._make_sample_detections()
        det_np.to_numpy()
        cloned_np = det_np.clone()
        self.assertNotIn("keys", cloned_np.keys)
        self.assertEqual(set(cloned_np.keys), {"masks", "boxes", "scores", "object_ids"})
        for k in det_np.keys:
            np.testing.assert_array_equal(
                np.asarray(getattr(cloned_np, k)), np.asarray(getattr(det_np, k))
            )
        # Independence check on numpy clone
        cloned_np.boxes[0, 0] = 777
        cloned_np.scores[0] = -2.0
        cloned_np.masks[0, 10, 10] = False
        self.assertEqual(int(det_np.boxes[0, 0]), 10)
        self.assertAlmostEqual(float(det_np.scores[0]), 0.9, places=5)
        self.assertTrue(bool(det_np.masks[0, 10, 10]))

    def test_add_attribute_deduplicates_keys(self):
        det = self._make_sample_detections()
        new_scores = torch.tensor([0.5, 0.4], dtype=torch.float32)
        det.add_attribute("scores", new_scores)
        self.assertEqual(det.keys.count("scores"), 1)
        torch.testing.assert_close(det.scores, new_scores)

        extra = torch.tensor([1, 2])
        det.add_attribute("extra", extra)
        det.add_attribute("extra", extra + 1)
        self.assertEqual(det.keys.count("extra"), 1)
        torch.testing.assert_close(det.extra, extra + 1)

    def test_apply_nms_per_object_id_empty_and_multi_object(self):
        # Empty detections must not crash
        empty = Detections(
            {
                "boxes": torch.zeros((0, 4), dtype=torch.long),
                "masks": torch.zeros((0, 32, 32), dtype=torch.bool),
                "scores": torch.zeros((0,), dtype=torch.float32),
                "object_ids": torch.zeros((0,), dtype=torch.long),
            }
        )
        empty.apply_nms_per_object_id(nms_thresh=0.5)
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.boxes.shape, (0, 4))
        self.assertEqual(empty.masks.shape, (0, 32, 32))

        # Multi-object: overlapping boxes of SAME object suppressed; DIFFERENT object kept
        boxes = torch.tensor(
            [
                [10, 10, 50, 50],    # obj 0, high score -> KEEP
                [12, 12, 52, 52],    # obj 0, overlaps heavily with #0 -> DROP
                [10, 10, 50, 50],    # obj 1, exact same box as #0 -> KEEP (different obj)
                [100, 100, 140, 140],  # obj 0, disjoint -> KEEP
            ],
            dtype=torch.long,
        )
        masks = torch.zeros((4, 160, 160), dtype=torch.bool)
        scores = torch.tensor([0.9, 0.6, 0.8, 0.7], dtype=torch.float32)
        object_ids = torch.tensor([0, 0, 1, 0], dtype=torch.long)
        det = Detections(
            {"boxes": boxes, "masks": masks, "scores": scores, "object_ids": object_ids}
        )
        det.apply_nms_per_object_id(nms_thresh=0.5)
        self.assertEqual(len(det), 3)
        # Verify the suppressed box (score 0.6) is gone and the 3 survivors remain
        kept_scores = sorted(det.scores.tolist())
        self.assertEqual([round(s, 2) for s in kept_scores], [0.7, 0.8, 0.9])
        self.assertEqual(sorted(det.object_ids.tolist()), [0, 0, 1])

    def test_load_from_file_with_obj_ids_for_lmo(self):
        lmo_ids = [1, 5, 6, 8, 9, 10, 11, 12]
        masks = np.zeros((3, 32, 32), dtype=bool)
        masks[0, 2:10, 2:10] = True
        masks[1, 10:20, 10:20] = True
        masks[2, 20:30, 5:15] = True
        boxes = np.array([[2, 2, 10, 10], [10, 10, 20, 20], [5, 20, 15, 30]], dtype=np.int64)
        scores = np.array([0.95, 0.80, 0.65], dtype=np.float32)
        object_ids = np.array([0, 1, 7], dtype=np.int64)  # maps to LM-O category_ids [1, 5, 12]

        det = Detections(
            {"masks": masks, "boxes": boxes, "scores": scores, "object_ids": object_ids}
        )
        det.to_numpy()
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = os.path.join(tmpdir, "lmo_det")
            det.save_to_file(
                scene_id=2,
                frame_id=42,
                runtime=0.25,
                file_path=base_path,
                dataset_name="lmo",
                obj_ids=lmo_ids,
            )
            npz_path = base_path + ".npz"
            # Verify raw saved category_ids are [1, 5, 12]
            with np.load(npz_path) as raw:
                np.testing.assert_array_equal(raw["category_id"], [1, 5, 12])

            # Load back with obj_ids mapping
            loader = Detections({"boxes": torch.zeros((0, 4), dtype=torch.long)})
            loaded = loader.load_from_file(npz_path, obj_ids=lmo_ids)
            np.testing.assert_array_equal(loaded["object_ids"], [0, 1, 7])
            np.testing.assert_array_equal(loaded["boxes"], boxes)
            np.testing.assert_allclose(loaded["scores"], scores)
            np.testing.assert_array_equal(loaded["masks"], masks)

            # Verify convert_npz_to_json preserves category_ids and RLE round-trips
            res, _ = convert_npz_to_json(0, [npz_path], save_segmentation_results=True)
            self.assertEqual([r["category_id"] for r in res], [1, 5, 12])
            for idx, r in enumerate(res):
                np.testing.assert_array_equal(rle_to_mask(r["segmentation"]), masks[idx])

    def test_remove_very_small_detections(self):
        H, W = 100, 100  # img_area = 10000
        # min_box_size = 0.1 -> box_area / 10000 > 0.01 (box_area > 100)
        # min_mask_size = 0.005 -> mask_area / 10000 > 0.005 (mask_area > 50)
        cfg = types.SimpleNamespace(min_box_size=0.1, min_mask_size=0.005)

        boxes = torch.tensor(
            [
                [10, 10, 30, 30],  # area 400 (>100), mask 100 (>50) -> KEEP
                [10, 10, 30, 30],  # area 400 (>100), mask 10 (<=50) -> DROP
                [10, 10, 18, 18],  # area 64 (<=100), mask 64 (>50)  -> DROP
                [10, 10, 20, 20],  # area 100 (==100), mask 100      -> DROP (strict >)
            ],
            dtype=torch.long,
        )
        masks = torch.zeros((4, H, W), dtype=torch.bool)
        masks[0, 10:20, 10:20] = True  # 100 px
        masks[1, 10:12, 10:15] = True  # 10 px
        masks[2, 10:18, 10:18] = True  # 64 px
        masks[3, 10:20, 10:20] = True  # 100 px
        scores = torch.tensor([0.9, 0.8, 0.7, 0.6], dtype=torch.float32)
        object_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        det = Detections(
            {"boxes": boxes, "masks": masks, "scores": scores, "object_ids": object_ids}
        )
        det.remove_very_small_detections(cfg)
        self.assertEqual(len(det), 1)
        self.assertEqual(int(det.object_ids[0]), 0)
        self.assertAlmostEqual(float(det.scores[0]), 0.9, places=5)


if __name__ == "__main__":
    unittest.main()
