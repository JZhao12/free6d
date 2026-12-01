"""
Aggregate exact M2.1 controlled comparison metrics (`dirabrgb` vs `dirabcrgb` on
`tless`, `ycbv`, `itodd`) directly from disk JSON outputs.

Clearly separates `quick_eval` (evaluated on the processed subset images only)
from `bop_toolkit` scores (evaluated against the full `test_targets_bop19.json`
ground-truth denominator), plus `outputs/next_bop23/*_diag.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
from typing import Any, Dict, Optional

from src.utils.bop_meta import split_dashed


def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not osp.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def collect_run_entry(root: str, out_diag_dir: str, ds: str, mode: str, full_method: str) -> Dict[str, Any]:
    sp = split_dashed(ds)
    stem = f"{full_method}_{ds}-{sp}"
    stats_path = osp.join(root, "results", "pose_exps", f"{stem}_stats.json")
    stats = _load_json(stats_path)
    if stats is None:
        raise FileNotFoundError(f"Missing stats JSON: {stats_path}")

    diag_path = osp.join(out_diag_dir, f"{full_method}_{ds}_diag.json")
    diag = _load_json(diag_path) or stats.get("diag")

    coco_segm = _load_json(osp.join(root, "results", "bop_eval", stem, "scores_bop22_coco_segm.json"))
    coco_bbox = _load_json(osp.join(root, "results", "bop_eval", stem, "scores_bop22_coco_bbox.json"))
    pose_bop19 = _load_json(osp.join(root, "results", "bop_eval_pose", stem, "scores_bop19.json"))

    qe = stats.get("quick_eval")
    quick_block = None
    if qe is not None:
        quick_block = {
            "denominator": "processed_subset_images",
            "n_targets": qe.get("n_targets"),
            "n_est": qe.get("n_est"),
            "AR_mssd": qe.get("AR_mssd"),
            "AR_mspd": qe.get("AR_mspd"),
            "AR_mean2": qe.get("AR_mean2"),
            "recall_mssd_0_1": qe.get("recall_mssd_0.1"),
            "recall_mspd_10": qe.get("recall_mspd_10"),
        }

    bop_block: Optional[Dict[str, Any]] = None
    if coco_segm is not None or coco_bbox is not None or pose_bop19 is not None:
        bop_block = {
            "denominator": "full_test_targets_bop19_gt",
            "coco_segm": None if coco_segm is None else {
                "AP": coco_segm.get("AP"),
                "AP50": coco_segm.get("AP50"),
                "AP75": coco_segm.get("AP75"),
                "AR100": coco_segm.get("AR100"),
                "average_time_per_image": coco_segm.get("average_time_per_image"),
            },
            "coco_bbox": None if coco_bbox is None else {
                "AP": coco_bbox.get("AP"),
                "AP50": coco_bbox.get("AP50"),
                "AP75": coco_bbox.get("AP75"),
                "AR100": coco_bbox.get("AR100"),
            },
            "pose_bop19": None if pose_bop19 is None else {
                "AR_VSD": pose_bop19.get("bop19_average_recall_vsd"),
                "AR_MSSD": pose_bop19.get("bop19_average_recall_mssd"),
                "AR_MSPD": pose_bop19.get("bop19_average_recall_mspd"),
                "AR": pose_bop19.get("bop19_average_recall"),
                "average_time_per_image": pose_bop19.get("bop19_average_time_per_image"),
            },
        }

    return {
        "mode": mode,
        "full_method": full_method,
        "dataset": ds,
        "split": sp,
        "image_stride": stats.get("args", {}).get("image_stride"),
        "counts": stats.get("counts"),
        "timings": {
            "onboarding_time_s": stats.get("onboarding_time"),
            "mean_stage1_time_per_image_s": stats.get("mean_stage1_time_per_image"),
            "mean_pose_time_per_image_s": stats.get("mean_pose_time_per_image"),
            "mean_total_time_per_image_s": stats.get("mean_total_time_per_image"),
            "timers_per_image_s": stats.get("timers"),
        },
        "mean_n_matches": stats.get("mean_n_matches"),
        "mean_n_inliers": stats.get("mean_n_inliers"),
        "quick_eval": quick_block,
        "bop_toolkit": bop_block,
        "diag": diag,
    }


def _diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return round(float(a) - float(b), 6)


def compute_deltas(ab: Dict[str, Any], abc: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "definition": "dirabcrgb (streamsymrgbcmp) minus dirabrgb (dirabrgbcmp)",
        "timings_s": {
            "stage1_per_img": _diff(abc["timings"]["mean_stage1_time_per_image_s"], ab["timings"]["mean_stage1_time_per_image_s"]),
            "pose_per_img": _diff(abc["timings"]["mean_pose_time_per_image_s"], ab["timings"]["mean_pose_time_per_image_s"]),
            "total_per_img": _diff(abc["timings"]["mean_total_time_per_image_s"], ab["timings"]["mean_total_time_per_image_s"]),
        },
    }
    if ab.get("quick_eval") and abc.get("quick_eval"):
        out["quick_eval"] = {
            "AR_mssd": _diff(abc["quick_eval"]["AR_mssd"], ab["quick_eval"]["AR_mssd"]),
            "AR_mspd": _diff(abc["quick_eval"]["AR_mspd"], ab["quick_eval"]["AR_mspd"]),
            "AR_mean2": _diff(abc["quick_eval"]["AR_mean2"], ab["quick_eval"]["AR_mean2"]),
        }
    if ab.get("bop_toolkit") and abc.get("bop_toolkit"):
        b_ab, b_abc = ab["bop_toolkit"], abc["bop_toolkit"]
        out["bop_toolkit"] = {}
        if b_ab.get("coco_segm") and b_abc.get("coco_segm"):
            out["bop_toolkit"]["coco_segm_AP"] = _diff(b_abc["coco_segm"]["AP"], b_ab["coco_segm"]["AP"])
        if b_ab.get("coco_bbox") and b_abc.get("coco_bbox"):
            out["bop_toolkit"]["coco_bbox_AP"] = _diff(b_abc["coco_bbox"]["AP"], b_ab["coco_bbox"]["AP"])
        if b_ab.get("pose_bop19") and b_abc.get("pose_bop19"):
            out["bop_toolkit"]["pose_AR_VSD"] = _diff(b_abc["pose_bop19"]["AR_VSD"], b_ab["pose_bop19"]["AR_VSD"])
            out["bop_toolkit"]["pose_AR_MSSD"] = _diff(b_abc["pose_bop19"]["AR_MSSD"], b_ab["pose_bop19"]["AR_MSSD"])
            out["bop_toolkit"]["pose_AR_MSPD"] = _diff(b_abc["pose_bop19"]["AR_MSPD"], b_ab["pose_bop19"]["AR_MSPD"])
            out["bop_toolkit"]["pose_AR"] = _diff(b_abc["pose_bop19"]["AR"], b_ab["pose_bop19"]["AR"])
    if ab.get("diag") and abc.get("diag"):
        out["diag"] = {
            "stage1_recall_at_05": _diff(abc["diag"].get("stage1_recall_at_05"), ab["diag"].get("stage1_recall_at_05")),
            "high_glare_recall_at_05": _diff(abc["diag"].get("high_glare_recall_at_05"), ab["diag"].get("high_glare_recall_at_05")),
            "bg_slab_fp_count": int(abc["diag"]["bg_slab_fp_count"]) - int(ab["diag"]["bg_slab_fp_count"]),
            "estimates_over_instances": _diff(abc["diag"].get("estimates_over_instances"), ab["diag"].get("estimates_over_instances")),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description="Aggregate M2.1 dirabrgb vs dirabcrgb comparison")
    ap.add_argument("--root", default="./datasets/bop23_challenge")
    ap.add_argument("--out_diag_dir", default="./outputs/next_bop23")
    ap.add_argument("--tag", default="cmp")
    ap.add_argument("--out_json", default="./outputs/next_bop23/m2_1_dirabrgb_vs_dirabcrgb_cmp.json")
    args = ap.parse_args()

    datasets_cfg = [
        ("tless", 4),
        ("ycbv", 5),
        ("itodd", 7),
    ]
    report: Dict[str, Any] = {
        "tag": args.tag,
        "notes": {
            "quick_eval_denominator": "Evaluated strictly on the processed stride-subset images.",
            "bop_toolkit_denominator": "Evaluated against full test_targets_bop19.json ground truth (so absolute values scale with 1/stride on subsets, while relative ratios/deltas between dirabrgb and dirabcrgb on identical strides remain exact).",
        },
        "datasets": {},
    }

    for ds, expected_stride in datasets_cfg:
        ab = collect_run_entry(args.root, args.out_diag_dir, ds, "dirabrgb", f"dirabrgb{args.tag}")
        abc = collect_run_entry(args.root, args.out_diag_dir, ds, "dirabcrgb", f"streamsymrgb{args.tag}")
        report["datasets"][ds] = {
            "expected_image_stride": expected_stride,
            "dirabrgb": ab,
            "dirabcrgb": abc,
            "delta_dirabcrgb_minus_dirabrgb": compute_deltas(ab, abc),
        }

    os.makedirs(osp.dirname(osp.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
