"""
Aggregate full BOP'23 5-GT dual-track evaluation metrics (M2.2) strictly from
on-disk artifacts (`test_targets_bop19.json`, `results/pose_exps/*_stats.json`,
`results/bop_eval_pose/*/scores_bop19.json`, `results/bop_eval/*/scores_bop22_coco_*.json`,
and `outputs/next_bop23/*_diag.json`).

Covers:
  - Datasets (5 public-GT BOP'23 test sets): lmo, tless, tudl, icbin, ycbv
  - Methods (4): free6d, free6drefine, streamsymrgb, streamsymrgbd
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
from typing import Any, Dict, List, Optional, Tuple

from src.utils.bop_meta import split_dashed

DATASETS_5GT: Tuple[str, ...] = ("lmo", "tless", "tudl", "icbin", "ycbv")

METHOD_SPECS: Dict[str, Dict[str, str]] = {
    "free6d": {"track": "rgb", "stage1_source_method": "free6d"},
    "free6drefine": {"track": "rgb", "stage1_source_method": "free6d"},
    "streamsymrgb": {"track": "rgb", "stage1_source_method": "streamsymrgb"},
    "streamsymrgbd": {"track": "rgbd", "stage1_source_method": "streamsymrgb"},
}

COMPARISON_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("streamsymrgb_minus_free6d", "streamsymrgb", "free6d"),
    ("streamsymrgb_minus_free6drefine", "streamsymrgb", "free6drefine"),
    ("streamsymrgbd_minus_free6drefine", "streamsymrgbd", "free6drefine"),
    ("streamsymrgbd_minus_streamsymrgb", "streamsymrgbd", "streamsymrgb"),
)


def _load_json(path: str) -> Optional[Any]:
    if not osp.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _round6(val: Optional[float]) -> Optional[float]:
    if val is None:
        return None
    return round(float(val), 6)


def _diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return round(float(a) - float(b), 6)


def _ratio(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or float(den) == 0.0:
        return None
    return round(float(num) / float(den), 6)


def load_dataset_denominator(root: str, ds: str) -> Dict[str, Any]:
    """Compute exact (images, targets, instances) from test_targets_bop19.json."""
    targets_path = osp.join(root, "datasets", ds, "test_targets_bop19.json")
    items = _load_json(targets_path)
    if items is None:
        raise FileNotFoundError(f"Missing targets JSON: {targets_path}")

    unique_imgs = {(int(it["scene_id"]), int(it["im_id"])) for it in items}
    total_instances = sum(int(it["inst_count"]) for it in items)
    return {
        "split": split_dashed(ds),
        "images": len(unique_imgs),
        "targets": len(items),
        "instances": total_instances,
    }


def _extract_coco_block(raw: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    out: Dict[str, Any] = {
        "AP": float(raw["AP"]),
        "AP50": float(raw["AP50"]),
        "AP75": float(raw["AP75"]),
        "AR100": float(raw["AR100"]),
        "average_time_per_image": float(raw["average_time_per_image"]),
    }
    if "_source" in raw:
        out["source"] = raw["_source"]
    return out


def validate_full_coverage(
    stats: Dict[str, Any],
    denom: Dict[str, Any],
    method: str,
    ds: str,
) -> List[str]:
    """Return a list of invariant violations; empty list means full coverage verified."""
    errors: List[str] = []
    counts = stats.get("counts") or {}
    args = stats.get("args") or {}

    for key in ("images", "targets", "instances"):
        got = counts.get(key)
        exp = denom[key]
        if got != exp:
            errors.append(f"{method}/{ds}: counts.{key}={got} != expected {exp}")

    stride = args.get("image_stride")
    if stride != 1:
        errors.append(f"{method}/{ds}: args.image_stride={stride} != 1")

    if "max_images" in args and args["max_images"] is not None:
        if int(args["max_images"]) != 0:
            errors.append(f"{method}/{ds}: args.max_images={args['max_images']} != 0")

    return errors


def collect_method_dataset_entry(
    root: str,
    out_diag_dir: str,
    method: str,
    ds: str,
    denom: Dict[str, Any],
) -> Dict[str, Any]:
    """Collect and validate one (method, ds) entry strictly from disk."""
    spec = METHOD_SPECS[method]
    sp = split_dashed(ds)
    stem = f"{method}_{ds}-{sp}"

    stats_path = osp.join(root, "results", "pose_exps", f"{stem}_stats.json")
    stats = _load_json(stats_path)
    if stats is None:
        raise FileNotFoundError(f"Missing stats JSON: {stats_path}")

    bop19_path = osp.join(root, "results", "bop_eval_pose", stem, "scores_bop19.json")
    bop19_raw = _load_json(bop19_path)
    if bop19_raw is None:
        raise FileNotFoundError(f"Missing BOP19 pose scores JSON: {bop19_path}")

    violations = validate_full_coverage(stats, denom, method, ds)
    if violations:
        raise ValueError("Full-coverage invariant failed: " + "; ".join(violations))

    stage1_owner = spec["stage1_source_method"]
    shared_from: Optional[str] = None if stage1_owner == method else stage1_owner

    coco_segm_path = osp.join(root, "results", "bop_eval", stem, "scores_bop22_coco_segm.json")
    coco_bbox_path = osp.join(root, "results", "bop_eval", stem, "scores_bop22_coco_bbox.json")
    coco_segm_raw = _load_json(coco_segm_path)
    coco_bbox_raw = _load_json(coco_bbox_path)

    if shared_from is None:
        if coco_segm_raw is None:
            raise FileNotFoundError(f"Missing COCO segm scores JSON: {coco_segm_path}")
        if coco_bbox_raw is None:
            raise FileNotFoundError(f"Missing COCO bbox scores JSON: {coco_bbox_path}")

    diag_path = osp.join(out_diag_dir, f"{method}_{ds}_diag.json")
    diag = _load_json(diag_path)
    if method in ("streamsymrgb", "streamsymrgbd") and diag is None:
        raise FileNotFoundError(f"Missing diagnostics JSON: {diag_path}")

    counts = stats["counts"]
    mean_pose_t = float(stats["mean_pose_time_per_image"])
    mean_tot_t = float(stats["mean_total_time_per_image"])
    if stats.get("mean_stage1_time_per_image") is not None:
        mean_s1_t = float(stats["mean_stage1_time_per_image"])
    else:
        mean_s1_t = mean_tot_t - mean_pose_t

    n_instances = int(counts["instances"])
    n_estimates = int(counts["estimates"])

    return {
        "dataset": ds,
        "split": sp,
        "stem": stem,
        "track": spec["track"],
        "stage1_source_method": stage1_owner,
        "full_coverage_verified": True,
        "bop19": {
            "AR": float(bop19_raw["bop19_average_recall"]),
            "AR_VSD": float(bop19_raw["bop19_average_recall_vsd"]),
            "AR_MSSD": float(bop19_raw["bop19_average_recall_mssd"]),
            "AR_MSPD": float(bop19_raw["bop19_average_recall_mspd"]),
            "average_time_per_image": float(bop19_raw["bop19_average_time_per_image"]),
            "source": bop19_raw.get("_source", "local"),
        },
        "coco": {
            "shared_from": shared_from,
            "segm": _extract_coco_block(coco_segm_raw),
            "bbox": _extract_coco_block(coco_bbox_raw),
        },
        "stats": {
            "images": int(counts["images"]),
            "targets": int(counts["targets"]),
            "instances": n_instances,
            "estimates": n_estimates,
            "fallbacks": int(counts["fallbacks"]),
            "estimate_coverage": _round6(n_estimates / n_instances) if n_instances > 0 else 0.0,
            "onboarding_time_s": float(stats["onboarding_time"]),
            "mean_stage1_time_per_image_s": _round6(mean_s1_t),
            "mean_pose_time_per_image_s": _round6(mean_pose_t),
            "mean_total_time_per_image_s": _round6(mean_tot_t),
            "fps_total": _round6(1.0 / mean_tot_t) if mean_tot_t > 0 else None,
            "fps_pose_only": _round6(1.0 / mean_pose_t) if mean_pose_t > 0 else None,
            "timers_per_image_s": stats.get("timers") or {},
            "mean_n_matches": _round6(stats.get("mean_n_matches")),
            "mean_n_inliers": _round6(stats.get("mean_n_inliers")),
        },
        "diag": diag,
    }


def _compute_method_mean(
    method: str,
    method_results: Dict[str, Optional[Dict[str, Any]]],
    all_results: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
    datasets: Tuple[str, ...],
) -> Optional[Dict[str, Any]]:
    entries = [method_results[ds] for ds in datasets if method_results.get(ds) is not None]
    if not entries:
        return None

    n = len(entries)
    bop_mean = {
        "AR": _round6(sum(e["bop19"]["AR"] for e in entries) / n),
        "AR_VSD": _round6(sum(e["bop19"]["AR_VSD"] for e in entries) / n),
        "AR_MSSD": _round6(sum(e["bop19"]["AR_MSSD"] for e in entries) / n),
        "AR_MSPD": _round6(sum(e["bop19"]["AR_MSPD"] for e in entries) / n),
    }

    spec = METHOD_SPECS[method]
    stage1_owner = spec["stage1_source_method"]
    shared_from: Optional[str] = None if stage1_owner == method else stage1_owner

    if shared_from is None:
        segm_ap = _round6(sum(e["coco"]["segm"]["AP"] for e in entries) / n)
        bbox_ap = _round6(sum(e["coco"]["bbox"]["AP"] for e in entries) / n)
        coco_mean = {
            "shared_from": None,
            "segm_AP": segm_ap,
            "bbox_AP": bbox_ap,
            "effective_segm_AP": segm_ap,
            "effective_bbox_AP": bbox_ap,
        }
    else:
        owner_entries = [
            all_results[stage1_owner][ds]
            for ds in datasets
            if method_results.get(ds) is not None and all_results.get(stage1_owner, {}).get(ds) is not None
        ]
        eff_segm = (
            _round6(sum(e["coco"]["segm"]["AP"] for e in owner_entries) / len(owner_entries))
            if len(owner_entries) == n
            else None
        )
        eff_bbox = (
            _round6(sum(e["coco"]["bbox"]["AP"] for e in owner_entries) / len(owner_entries))
            if len(owner_entries) == n
            else None
        )
        coco_mean = {
            "shared_from": shared_from,
            "segm_AP": None,
            "bbox_AP": None,
            "effective_segm_AP": eff_segm,
            "effective_bbox_AP": eff_bbox,
        }

    mean_s1 = sum(e["stats"]["mean_stage1_time_per_image_s"] for e in entries) / n
    mean_pose = sum(e["stats"]["mean_pose_time_per_image_s"] for e in entries) / n
    mean_tot = sum(e["stats"]["mean_total_time_per_image_s"] for e in entries) / n
    mean_fps = sum(e["stats"]["fps_total"] for e in entries if e["stats"]["fps_total"] is not None) / n

    return {
        "n_datasets": n,
        "complete": n == len(datasets),
        "bop19": bop_mean,
        "coco": coco_mean,
        "stats": {
            "total_images": sum(e["stats"]["images"] for e in entries),
            "total_targets": sum(e["stats"]["targets"] for e in entries),
            "total_instances": sum(e["stats"]["instances"] for e in entries),
            "total_estimates": sum(e["stats"]["estimates"] for e in entries),
            "total_fallbacks": sum(e["stats"]["fallbacks"] for e in entries),
            "mean_stage1_time_per_image_s": _round6(mean_s1),
            "mean_pose_time_per_image_s": _round6(mean_pose),
            "mean_total_time_per_image_s": _round6(mean_tot),
            "fps_from_mean_total_time": _round6(1.0 / mean_tot) if mean_tot > 0 else None,
            "mean_per_dataset_fps": _round6(mean_fps),
        },
    }


def _effective_coco_ap(
    all_results: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
    method: str,
    ds: str,
) -> Tuple[Optional[float], Optional[float]]:
    owner = METHOD_SPECS[method]["stage1_source_method"]
    entry = all_results.get(owner, {}).get(ds)
    if entry is None:
        return None, None
    segm = entry["coco"].get("segm")
    bbox = entry["coco"].get("bbox")
    return (
        None if segm is None else segm["AP"],
        None if bbox is None else bbox["AP"],
    )


def _compute_comparisons(
    all_results: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
    means_5gt: Dict[str, Optional[Dict[str, Any]]],
    datasets: Tuple[str, ...],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for pair_name, meth_a, meth_b in COMPARISON_PAIRS:
        per_ds: Dict[str, Optional[Dict[str, Any]]] = {}
        for ds in datasets:
            ea = all_results.get(meth_a, {}).get(ds)
            eb = all_results.get(meth_b, {}).get(ds)
            if ea is None or eb is None:
                per_ds[ds] = None
                continue
            sa_segm, sa_bbox = _effective_coco_ap(all_results, meth_a, ds)
            sb_segm, sb_bbox = _effective_coco_ap(all_results, meth_b, ds)
            per_ds[ds] = {
                "bop19": {
                    "AR": _diff(ea["bop19"]["AR"], eb["bop19"]["AR"]),
                    "AR_VSD": _diff(ea["bop19"]["AR_VSD"], eb["bop19"]["AR_VSD"]),
                    "AR_MSSD": _diff(ea["bop19"]["AR_MSSD"], eb["bop19"]["AR_MSSD"]),
                    "AR_MSPD": _diff(ea["bop19"]["AR_MSPD"], eb["bop19"]["AR_MSPD"]),
                },
                "coco": {
                    "effective_segm_AP": _diff(sa_segm, sb_segm),
                    "effective_bbox_AP": _diff(sa_bbox, sb_bbox),
                },
                "timings": {
                    "mean_stage1_time_per_image_s": _diff(
                        ea["stats"]["mean_stage1_time_per_image_s"],
                        eb["stats"]["mean_stage1_time_per_image_s"],
                    ),
                    "mean_pose_time_per_image_s": _diff(
                        ea["stats"]["mean_pose_time_per_image_s"],
                        eb["stats"]["mean_pose_time_per_image_s"],
                    ),
                    "mean_total_time_per_image_s": _diff(
                        ea["stats"]["mean_total_time_per_image_s"],
                        eb["stats"]["mean_total_time_per_image_s"],
                    ),
                    "speedup_total": _ratio(
                        eb["stats"]["mean_total_time_per_image_s"],
                        ea["stats"]["mean_total_time_per_image_s"],
                    ),
                },
            }

        ma = means_5gt.get(meth_a)
        mb = means_5gt.get(meth_b)
        if ma is None or mb is None or not ma.get("complete") or not mb.get("complete"):
            mean_delta = None
        else:
            mean_delta = {
                "bop19": {
                    "AR": _diff(ma["bop19"]["AR"], mb["bop19"]["AR"]),
                    "AR_VSD": _diff(ma["bop19"]["AR_VSD"], mb["bop19"]["AR_VSD"]),
                    "AR_MSSD": _diff(ma["bop19"]["AR_MSSD"], mb["bop19"]["AR_MSSD"]),
                    "AR_MSPD": _diff(ma["bop19"]["AR_MSPD"], mb["bop19"]["AR_MSPD"]),
                },
                "coco": {
                    "effective_segm_AP": _diff(
                        ma["coco"]["effective_segm_AP"],
                        mb["coco"]["effective_segm_AP"],
                    ),
                    "effective_bbox_AP": _diff(
                        ma["coco"]["effective_bbox_AP"],
                        mb["coco"]["effective_bbox_AP"],
                    ),
                },
                "timings": {
                    "mean_stage1_time_per_image_s": _diff(
                        ma["stats"]["mean_stage1_time_per_image_s"],
                        mb["stats"]["mean_stage1_time_per_image_s"],
                    ),
                    "mean_pose_time_per_image_s": _diff(
                        ma["stats"]["mean_pose_time_per_image_s"],
                        mb["stats"]["mean_pose_time_per_image_s"],
                    ),
                    "mean_total_time_per_image_s": _diff(
                        ma["stats"]["mean_total_time_per_image_s"],
                        mb["stats"]["mean_total_time_per_image_s"],
                    ),
                    "fps_from_mean_total_time": _diff(
                        ma["stats"]["fps_from_mean_total_time"],
                        mb["stats"]["fps_from_mean_total_time"],
                    ),
                    "speedup_total": _ratio(
                        mb["stats"]["mean_total_time_per_image_s"],
                        ma["stats"]["mean_total_time_per_image_s"],
                    ),
                },
            }

        out[pair_name] = {
            "definition": f"{meth_a} minus {meth_b}",
            "per_dataset": per_ds,
            "mean_5gt": mean_delta,
        }
    return out


def aggregate_m2_2(
    root: str,
    out_diag_dir: str,
    allow_incomplete: bool = False,
) -> Dict[str, Any]:
    """Build the full M2.2 5-GT dual-track summary dictionary strictly from disk."""
    denominators: Dict[str, Dict[str, Any]] = {}
    for ds in DATASETS_5GT:
        denominators[ds] = load_dataset_denominator(root, ds)

    results: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {m: {} for m in METHOD_SPECS}
    missing_entries: List[str] = []

    for method in METHOD_SPECS:
        for ds in DATASETS_5GT:
            try:
                results[method][ds] = collect_method_dataset_entry(
                    root=root,
                    out_diag_dir=out_diag_dir,
                    method=method,
                    ds=ds,
                    denom=denominators[ds],
                )
            except FileNotFoundError:
                if not allow_incomplete:
                    raise
                results[method][ds] = None
                missing_entries.append(f"{method}/{ds}")

    means_5gt: Dict[str, Optional[Dict[str, Any]]] = {}
    for method in METHOD_SPECS:
        means_5gt[method] = _compute_method_mean(
            method=method,
            method_results=results[method],
            all_results=results,
            datasets=DATASETS_5GT,
        )

    comparisons = _compute_comparisons(results, means_5gt, DATASETS_5GT)

    return {
        "schema_version": "1.0",
        "milestone": "M2.2",
        "complete": len(missing_entries) == 0,
        "missing_entries": missing_entries,
        "datasets_order": list(DATASETS_5GT),
        "methods": METHOD_SPECS,
        "dataset_denominators": denominators,
        "results": results,
        "means_5gt": means_5gt,
        "comparisons": comparisons,
    }


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Aggregate M2.2 5-GT dual-track BOP'23 results from disk.")
    ap.add_argument("--root", default="./datasets/bop23_challenge")
    ap.add_argument("--out_diag_dir", default="./outputs/next_bop23")
    ap.add_argument("--out_json", default="./outputs/next_bop23/m2_2_5gt_dual_track.json")
    ap.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Allow missing method/dataset runs (marks missing entries as null without failing).",
    )
    args = ap.parse_args(argv)

    report = aggregate_m2_2(
        root=args.root,
        out_diag_dir=args.out_diag_dir,
        allow_incomplete=args.allow_incomplete,
    )

    os.makedirs(osp.dirname(osp.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {args.out_json} (complete={report['complete']}, missing={len(report['missing_entries'])})")


if __name__ == "__main__":
    main()
