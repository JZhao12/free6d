import json
import tempfile
import unittest
from pathlib import Path

from src.scripts import generate_paper_figures as gpf

REPO_ROOT = Path(__file__).resolve().parents[1]
MASTER_JSON = REPO_ROOT / "outputs" / "next_bop23" / "master_bop23_results.json"
M1_DIR = REPO_ROOT / "outputs" / "next_m1_m4"
DEMO_VIDEO = M1_DIR / "videos" / "demo_1_ycbv_test_all_streamsym_vs_baseline.mp4"


class TestPaperFigures(unittest.TestCase):
    def test_keyframe_indices_match_spec(self):
        self.assertEqual(gpf.KEYFRAME_INDICES, [0, 120, 320, 420])

    def test_data_loading_parity_with_master_json(self):
        self.assertTrue(MASTER_JSON.is_file(), f"Missing {MASTER_JSON}")
        data = gpf.load_figure_data(MASTER_JSON, M1_DIR)

        with open(MASTER_JSON, "r", encoding="utf-8") as f:
            expected_master = json.load(f)

        # Verify 5-GT means match master_bop23_results.json
        rgb_row = gpf._find_row(data["master"]["table_b_pure_rgb_pose"]["single_view_rows"], "StreamSym-6D (Pure-RGB)")
        rgbd_row = gpf._find_row(data["master"]["table_c_rgbd_pose"]["single_view_rows"], "StreamSym-6D (RGB-D)")
        self.assertAlmostEqual(
            rgb_row["mean_5ds_gt_pct"],
            expected_master["ours_5gt_detailed"]["means_5gt"]["streamsymrgb"]["bop19"]["AR"] * 100.0,
            places=2,
        )
        self.assertAlmostEqual(
            rgbd_row["mean_5ds_gt_pct"],
            expected_master["ours_5gt_detailed"]["means_5gt"]["streamsymrgbd"]["bop19"]["AR"] * 100.0,
            places=2,
        )

        # Verify HB + ITODD BG-Slab FP parity
        hb_ss = data["master"]["hb_itodd_diagnostics"]["results"]["streamsymrgb"]["hb"]["diagnostics"]["effective_bg_slab_fp_count"]
        it_ss = data["master"]["hb_itodd_diagnostics"]["results"]["streamsymrgb"]["itodd"]["diagnostics"]["effective_bg_slab_fp_count"]
        self.assertEqual(hb_ss + it_ss, 0)

        # Verify YCB-V symmetry depth-drift cure parity
        ycbv_dec = data["bench_ab"]["exp_a3_b1_stage2_bop"]["ycbv"]["dirAB_rgbd_decoupled"]
        self.assertEqual(ycbv_dec["ycbv_sym"]["depth_dom_frac"], 0.0)
        self.assertAlmostEqual(ycbv_dec["ycbv_obj16"]["AR_mssd"] * 100.0, 86.67, places=2)

    def test_generate_all_figures_to_temp_dir(self):
        self.assertTrue(DEMO_VIDEO.is_file(), f"Missing demo video {DEMO_VIDEO}")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            outputs = gpf.generate_all(MASTER_JSON, M1_DIR, DEMO_VIDEO, out_dir)
            self.assertEqual(len(outputs), 8)
            for path in outputs:
                self.assertTrue(path.is_file(), f"Expected figure output {path}")
                raw = path.read_bytes()
                self.assertGreater(len(raw), 1000)
                if path.suffix == ".pdf":
                    self.assertTrue(raw.startswith(b"%PDF-"), f"Invalid PDF header in {path}")
                elif path.suffix == ".png":
                    self.assertTrue(raw.startswith(b"\x89PNG"), f"Invalid PNG header in {path}")


if __name__ == "__main__":
    unittest.main()
