"""Unit tests for src/utils/bbox_utils.py and src/model/loss.py (pure CPU)."""
import time
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from src.model.loss import PairwiseSimilarity
from src.utils.bbox_utils import (
    CropResizePad,
    crop_image,
    make_bbox_square,
    xywh_to_xyxy,
    xyxy_to_xywh,
)


class TestCropResizePad(unittest.TestCase):
    def test_square_sizes_exact_output_shape(self):
        # Includes sizes that triggered float32 scale_factor rounding bugs (e.g., 223x223)
        img = torch.randn(4, 3, 320, 320)
        boxes = torch.tensor(
            [
                [10, 20, 15, 25],     # 5x5
                [10, 20, 47, 43],     # 37x23
                [5, 10, 28, 37],      # 23x27
                [0, 0, 300, 11],      # 300x11 very wide
            ],
            dtype=torch.long,
        )
        for sz in (5, 10, 11, 23, 27, 37, 40, 224, 300):
            crp = CropResizePad(sz, pad_value=0.0)
            out = crp(img, boxes)
            self.assertEqual(out.shape, (4, 3, sz, sz), f"Failed for target_size={sz}")

    def test_rectangular_target_sizes(self):
        img = torch.ones(2, 3, 120, 160)
        boxes = torch.tensor([[10, 20, 70, 50], [30, 10, 50, 110]], dtype=torch.long)
        for target_hw in ((64, 128), (128, 64), (50, 75), (27, 40)):
            crp = CropResizePad(target_hw, pad_value=-1.0)
            out = crp(img, boxes)
            self.assertEqual(out.shape, (2, 3, target_hw[0], target_hw[1]))
            # Foreground pixels should remain 1.0 and padded pixels should contain -1.0
            self.assertAlmostEqual(float(out.max()), 1.0, places=5)
            self.assertAlmostEqual(float(out.min()), -1.0, places=5)

    def test_empty_batch(self):
        img = torch.zeros(0, 3, 64, 64)
        boxes = torch.zeros(0, 4, dtype=torch.long)
        out = CropResizePad(224)(img, boxes)
        self.assertEqual(out.shape, (0, 3, 224, 224))

    def test_degenerate_zero_width_or_height_box_raises(self):
        img = torch.zeros(1, 3, 64, 64)
        crp = CropResizePad(32)
        for bad_box in (
            [[10, 10, 10, 30]],  # zero width
            [[10, 20, 30, 20]],  # zero height
            [[25, 10, 15, 30]],  # negative width
            [[10, 30, 30, 10]],  # negative height
        ):
            with self.assertRaises(ValueError):
                crp(img, torch.tensor(bad_box, dtype=torch.long))


class TestBboxConversions(unittest.TestCase):
    def test_xyxy_xywh_1d_and_2d_half_open_consistency(self):
        box_1d = np.array([10, 20, 30, 55])
        xywh_1d = np.asarray(xyxy_to_xywh(box_1d))
        np.testing.assert_array_equal(xywh_1d, [10, 20, 20, 35])
        np.testing.assert_array_equal(xywh_to_xyxy(xywh_1d), box_1d)

        boxes_2d = np.array([[10, 20, 30, 55], [0, 0, 1, 1], [5, 8, 100, 50]])
        xywh_2d = xyxy_to_xywh(boxes_2d)
        np.testing.assert_array_equal(xywh_2d[0], xywh_1d)
        np.testing.assert_array_equal(xywh_2d[1], [0, 0, 1, 1])
        np.testing.assert_array_equal(xywh_to_xyxy(xywh_2d), boxes_2d)

        with self.assertRaises(ValueError):
            xyxy_to_xywh(np.zeros((1, 1, 4)))
        with self.assertRaises(ValueError):
            xywh_to_xyxy(np.zeros((1, 1, 4)))

    def test_make_bbox_square_odd_and_even_diffs(self):
        cases = [
            [10, 20, 30, 60],  # w=20, h=40 (even diff=20)
            [10, 20, 31, 60],  # w=21, h=40 (odd diff=19)
            [5, 10, 45, 25],   # w=40, h=15 (odd diff=25)
            [5, 10, 45, 26],   # w=40, h=16 (even diff=24)
            [10, 10, 30, 30],  # already square
        ]
        for box in cases:
            orig_w = box[2] - box[0]
            orig_h = box[3] - box[1]
            sq = make_bbox_square(np.array(box))
            new_w = sq[2] - sq[0]
            new_h = sq[3] - sq[1]
            self.assertEqual(new_w, new_h, f"Not square for {box}: got {sq}")
            self.assertEqual(new_w, max(orig_w, orig_h))
            # Original box must remain contained inside the squared box
            self.assertLessEqual(sq[0], box[0])
            self.assertLessEqual(sq[1], box[1])
            self.assertGreaterEqual(sq[2], box[2])
            self.assertGreaterEqual(sq[3], box[3])

    def test_crop_image_formats_and_invalid_raises(self):
        img = np.arange(20 * 30 * 3).reshape(20, 30, 3)
        c1 = crop_image(img, [5, 4, 15, 12], format="xyxy")
        c2 = crop_image(img, [5, 4, 10, 8], format="xywh")
        np.testing.assert_array_equal(c1, c2)
        self.assertEqual(c1.shape, (8, 10, 3))

        with self.assertRaises(ValueError):
            crop_image(img, [5, 4, 15, 12], format="cxcywh")


class TestPairwiseSimilarity(unittest.TestCase):
    def test_numerical_equivalence_vs_exact_cosine(self):
        g = torch.Generator().manual_seed(42)
        Q, O, T, D = 12, 5, 9, 64
        query = torch.randn(Q, D, generator=g)
        ref = torch.randn(O, T, D, generator=g)

        sim = PairwiseSimilarity(metric="cosine")(query, ref)
        self.assertEqual(sim.shape, (Q, O, T))

        # Exact reference cosine similarity clamped to [0, 1]
        expected = torch.empty((Q, O, T), dtype=torch.float32)
        for q in range(Q):
            for o in range(O):
                for t in range(T):
                    expected[q, o, t] = F.cosine_similarity(
                        query[q : q + 1], ref[o, t : t + 1], dim=-1
                    ).clamp(min=0.0, max=1.0)
        torch.testing.assert_close(sim, expected, atol=1e-5, rtol=1e-5)

        # Negative cosines must be clamped to 0.0, identical to 1.0
        v = torch.tensor([[1.0, 2.0, -3.0]])
        r = torch.stack([v, -v], dim=1)  # (1, 2, 3)
        out = PairwiseSimilarity()(v, r)
        torch.testing.assert_close(out, torch.tensor([[[1.0, 0.0]]]), atol=1e-6, rtol=0.0)

    def test_invalid_metric_raises(self):
        with self.assertRaises(ValueError):
            PairwiseSimilarity(metric="l2")

    def test_low_memory_large_scale_no_4d_repeat(self):
        # Old 4D .repeat on (Q=64, O=33, T=642, D=1024) fp32 allocated ~5.5 GB per tensor (>11 GB total).
        # With normalized einsum, output is only 64*33*642*4 ~= 5.4 MB and executes quickly on CPU.
        Q, O, T, D = 64, 33, 642, 256
        query = torch.randn(Q, D)
        ref = torch.randn(O, T, D)
        t0 = time.perf_counter()
        out = PairwiseSimilarity(metric="cosine", chunk_size=16)(query, ref)
        elapsed = time.perf_counter() - t0
        self.assertEqual(out.shape, (Q, O, T))
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        self.assertLess(elapsed, 15.0)


if __name__ == "__main__":
    unittest.main()
