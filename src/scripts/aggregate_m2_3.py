"""
Aggregate M2.3 results strictly from on-disk artifacts:
  1. `hb_itodd_diagnostics`: Full HB & ITODD dual-track diagnostics (`free6d`,
     `free6drefine`, `streamsymrgb`, `streamsymrgbd`).
  2. `dirdmv_multiview`: Dir-D multi-view pose-graph NBV fusion on `ycbv` &
     `tless` (`streamsymrgb`, `streamsymrgbd`, `dirdmvrgb`, `dirdmvrgbd`).
  3. `ablations_ycbv_tless`: Step-by-step full-dataset ablations on `tless` &
     `ycbv` (`free6d` -> `free6drefine` -> `dirabatched` -> `dirabrgb` ->
     `streamsymrgb` -> `streamsymrgbd`).
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
from typing import Any, Dict, List, Optional, Tuple

from src.scripts.aggregate_m2_2_5gt import (
    _diff,
    _extract_coco_block,
    _load_json,
    _ratio,
    _round6,
    load_dataset_denominator,
    validate_full_coverage,
)
from src.utils.bop_meta import split_dashed

# Section 1: HB & ITODD diagnostics
HB_ITODD_DATASETS: Tuple[str, ...] = ("hb", "itodd")
HB_ITODD_METHODS: Dict[str, Dict[str, str]] = {
    "free6d": {"track": "rgb", "stage1_source_method": "free6d"},
    "free6drefine": {"track": "rgb", "stage1_source_method": "free6d"},
    "streamsymrgb": {"track": "rgb", "stage1_source_method": "streamsymrgb"},
    "streamsymrgbd": {"track": "rgbd", "stage1_source_method": "streamsymrgbd"},
}
HB_ITODD_COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("streamsymrgb_minus_free6d", "streamsymrgb", "free6d"),
    ("streamsymrgbd_minus_free6d", "streamsymrgbd", "free6d"),
    ("streamsymrgb_minus_free6drefine", "streamsymrgb", "free6drefine"),
    ("streamsymrgbd_minus_free6drefine", "streamsymrgbd", "free6drefine"),
    ("streamsymrgbd_minus_streamsymrgb", "streamsymrgbd", "streamsymrgb"),
)

# Section 2: Dir-D Multi-View on ycbv & tless
DIRDMV_DATASETS: Tuple[str, ...] = ("ycbv", "tless")
DIRDMV_METHODS: Dict[str, Dict[str, Any]] = {
    "streamsymrgb": {"track": "rgb", "is_multiview": False, "stage1_source_method": "streamsymrgb"},
    "streamsymrgbd": {"track": "rgbd", "is_multiview": False, "stage1_source_method": "streamsymrgb"},
    "dirdmvrgb": {"track": "rgb", "is_multiview": True, "stage1_source_method": "streamsymrgb"},
    "dirdmvrgbd": {"track": "rgbd", "is_multiview": True, "stage1_source_method": "streamsymrgb"},
}
DIRDMV_COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("dirdmvrgb_minus_streamsymrgb", "dirdmvrgb", "streamsymrgb"),
    ("dirdmvrgbd_minus_streamsymrgbd", "dirdmvrgbd", "streamsymrgbd"),
    ("dirdmvrgbd_minus_dirdmvrgb", "dirdmvrgbd", "dirdmvrgb"),
)

# Section 3: Full Ablations on tless & ycbv
ABLATION_DATASETS: Tuple[str, ...] = ("tless", "ycbv")
ABLATION_CHAIN: Tuple[str, ...] = (
    "free6d",
    "free6drefine",
    "dirabatched",
    "dirabrgb",
    "streamsymrgb",
    "streamsymrgbd",
)
ABLATION_METHODS: Dict[str, Dict[str, str]] = {
    "free6d": {"track": "rgb", "stage1_source_method": "free6d", "label": "Original Free6D (coarse)"},
    "free6drefine": {"track": "rgb", "stage1_source_method": "free6d", "label": "Original Free6D (refine)"},
    "dirabatched": {"track": "rgb", "stage1_source_method": "dirabrgb", "label": "Dir-A only (BatchedPoseEstimator)"},
    "dirabrgb": {"track": "rgb", "stage1_source_method": "dirabrgb", "label": "Dir-A+B (-Dir-C)"},
    "streamsymrgb": {"track": "rgb", "stage1_source_method": "streamsymrgb", "label": "Dir-A+B+C (Pure-RGB)"},
    "streamsymrgbd": {"track": "rgbd", "stage1_source_method": "streamsymrgb", "label": "Dir-A+B+C (RGB-D)"},
}
ABLATION_COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("dirabrgb_minus_dirabatched", "dirabrgb", "dirabatched"),
    ("streamsymrgb_minus_dirabrgb", "streamsymrgb", "dirabrgb"),
    ("streamsymrgbd_minus_streamsymrgb", "streamsymrgbd", "streamsymrgb"),
    ("dirabatched_minus_free6drefine", "dirabatched", "free6drefine"),
    ("dirabrgb_minus_free6drefine", "dirabrgb", "free6drefine"),
    ("streamsymrgb_minus_free6d", "streamsymrgb", "free6d"),
    ("streamsymrgb_minus_free6drefine", "streamsymrgb", "free6drefine"),
    ("streamsymrgbd_minus_free6drefine", "streamsymrgbd", "free6drefine"),
)


def _extract_stats_block(stats: Dict[str, Any]) -> Dict[str, Any]:
    counts = stats["counts"]
    mean_pose_t = float(stats["mean_pose_time_per_image"])
    mean_tot_t = float(stats["mean_total_time_per_image"])
    if stats.get("mean_stage1_time_per_image") is not None:
        mean_s1_t = float(stats["mean_stage1_time_per_image"])
    else:
        mean_s1_t = mean_tot_t - mean_pose_t

    n_instances = int(counts["instances"])
    n_estimates = int(counts["estimates"])

    records = stats.get("estimate_records") or []
    mv_fused_count: Optional[int] = None
    mv_fused_rate: Optional[float] = None
    if records and any("mv_fused" in r for r in records):
        mv_fused_count = sum(1 for r in records if r.get("mv_fused"))
        mv_fused_rate = _round6(mv_fused_count / len(records))

    return {
        "images": int(counts["images"]),
        "targets": int(counts["targets"]),
        "instances": n_instances,
        "estimates": n_estimates,
        "fallbacks": int(counts["fallbacks"]),
        "estimates_over_instances": _round6(n_estimates / n_instances) if n_instances > 0 else 0.0,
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
        "mv_fused_count": mv_fused_count,
        "mv_fused_rate": mv_fused_rate,
    }


def _pct_reduction(before: Optional[float], after: Optional[float]) -> Optional[float]:
    if before is None or after is None or float(before) == 0.0:
        return None
    return _round6(100.0 * (float(before) - float(after)) / float(before))


def collect_diag_dataset_entry(
    root: str,
    out_diag_dir: str,
    method: str,
    ds: str,
    denom: Dict[str, Any],
) -> Dict[str, Any]:
    """Collect and validate one HB/ITODD (method, ds) entry strictly from disk."""
    spec = HB_ITODD_METHODS[method]
    sp = split_dashed(ds)
    stem = f"{method}_{ds}-{sp}"

    stats_path = osp.join(root, "results", "pose_exps", f"{stem}_stats.json")
    stats = _load_json(stats_path)
    if stats is None:
        raise FileNotFoundError(f"Missing stats JSON: {stats_path}")

    violations = validate_full_coverage(stats, denom, method, ds)
    if violations:
        raise ValueError("Full-coverage invariant failed: " + "; ".join(violations))

    stage1_owner = spec["stage1_source_method"]
    shared_from: Optional[str] = None if stage1_owner == method else stage1_owner

    diag_path = osp.join(out_diag_dir, f"{method}_{ds}_diag.json")
    diag = _load_json(diag_path)
    if shared_from is None and diag is None:
        raise FileNotFoundError(f"Missing diagnostics JSON: {diag_path}")

    st_block = _extract_stats_block(stats)

    if shared_from is not None:
        own_recall = None
        own_bg_raw = None
        own_bg_fp = None
        own_glare_cnt = None
        own_glare_rec = None
    else:
        assert diag is not None
        own_recall = diag.get("stage1_recall_at_05")
        own_bg_raw = diag.get("bg_slab_raw_count")
        own_bg_fp = diag.get("bg_slab_fp_count")
        own_glare_cnt = diag.get("high_glare_gt_count")
        own_glare_rec = diag.get("high_glare_recall_at_05")

    return {
        "dataset": ds,
        "split": sp,
        "stem": stem,
        "track": spec["track"],
        "stage1_source_method": stage1_owner,
        "full_coverage_verified": True,
        "stats": st_block,
        "diagnostics": {
            "stage1_shared_from": shared_from,
            "stage1_recall_at_05": own_recall,
            "bg_slab_raw_count": own_bg_raw,
            "bg_slab_fp_count": own_bg_fp,
            "high_glare_gt_count": own_glare_cnt,
            "high_glare_recall_at_05": own_glare_rec,
            "effective_stage1_recall_at_05": own_recall,
            "effective_bg_slab_raw_count": own_bg_raw,
            "effective_bg_slab_fp_count": own_bg_fp,
            "effective_high_glare_recall_at_05": own_glare_rec,
            "estimates_over_instances": st_block["estimates_over_instances"],
            "fallbacks": st_block["fallbacks"],
            "mean_stage1_time_per_image_s": st_block["mean_stage1_time_per_image_s"],
            "mean_pose_time_per_image_s": st_block["mean_pose_time_per_image_s"],
            "mean_total_time_per_image_s": st_block["mean_total_time_per_image_s"],
            "fps_total": st_block["fps_total"],
        },
        "diag_raw": diag,
    }


def _resolve_effective_hb_itodd_diagnostics(
    results: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
) -> None:
    """Populate `effective_*` fields for methods sharing Stage-1 (e.g. free6drefine -> free6d)."""
    for method, spec in HB_ITODD_METHODS.items():
        owner = spec["stage1_source_method"]
        if owner == method:
            continue
        for ds in HB_ITODD_DATASETS:
            entry = results.get(method, {}).get(ds)
            owner_entry = results.get(owner, {}).get(ds)
            if entry is None or owner_entry is None:
                continue
            od = owner_entry["diagnostics"]
            ed = entry["diagnostics"]
            ed["effective_stage1_recall_at_05"] = od["effective_stage1_recall_at_05"]
            ed["effective_bg_slab_raw_count"] = od["effective_bg_slab_raw_count"]
            ed["effective_bg_slab_fp_count"] = od["effective_bg_slab_fp_count"]
            ed["effective_high_glare_recall_at_05"] = od["effective_high_glare_recall_at_05"]


def _compute_hb_itodd_mean(
    method_results: Dict[str, Optional[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    entries = [method_results[ds] for ds in HB_ITODD_DATASETS if method_results.get(ds) is not None]
    if not entries:
        return None
    n = len(entries)

    eff_rec = [e["diagnostics"]["effective_stage1_recall_at_05"] for e in entries if e["diagnostics"]["effective_stage1_recall_at_05"] is not None]
    eff_bg_raw = [e["diagnostics"]["effective_bg_slab_raw_count"] for e in entries if e["diagnostics"]["effective_bg_slab_raw_count"] is not None]
    eff_bg_fp = [e["diagnostics"]["effective_bg_slab_fp_count"] for e in entries if e["diagnostics"]["effective_bg_slab_fp_count"] is not None]
    eff_glare = [e["diagnostics"]["effective_high_glare_recall_at_05"] for e in entries if e["diagnostics"]["effective_high_glare_recall_at_05"] is not None]

    mean_s1 = sum(e["stats"]["mean_stage1_time_per_image_s"] for e in entries) / n
    mean_pose = sum(e["stats"]["mean_pose_time_per_image_s"] for e in entries) / n
    mean_tot = sum(e["stats"]["mean_total_time_per_image_s"] for e in entries) / n
    valid_fps = [e["stats"]["fps_total"] for e in entries if e["stats"].get("fps_total") is not None]
    mean_fps = (sum(valid_fps) / len(valid_fps)) if valid_fps else None

    return {
        "n_datasets": n,
        "complete": n == len(HB_ITODD_DATASETS),
        "diagnostics": {
            "effective_stage1_recall_at_05": _round6(sum(eff_rec) / len(eff_rec)) if len(eff_rec) == n else None,
            "total_bg_slab_raw_count": sum(eff_bg_raw) if len(eff_bg_raw) == n else None,
            "total_bg_slab_fp_count": sum(eff_bg_fp) if len(eff_bg_fp) == n else None,
            "effective_high_glare_recall_at_05": _round6(sum(eff_glare) / len(eff_glare)) if len(eff_glare) == n else None,
            "mean_estimates_over_instances": _round6(sum(e["diagnostics"]["estimates_over_instances"] for e in entries) / n),
            "total_fallbacks": sum(e["diagnostics"]["fallbacks"] for e in entries),
        },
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


def _compute_hb_itodd_comparisons(
    results: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
    means: Dict[str, Optional[Dict[str, Any]]],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for pair_name, meth_a, meth_b in HB_ITODD_COMPARISONS:
        per_ds: Dict[str, Optional[Dict[str, Any]]] = {}
        for ds in HB_ITODD_DATASETS:
            ea = results.get(meth_a, {}).get(ds)
            eb = results.get(meth_b, {}).get(ds)
            if ea is None or eb is None:
                per_ds[ds] = None
                continue
            da, db = ea["diagnostics"], eb["diagnostics"]
            sa, sb = ea["stats"], eb["stats"]
            per_ds[ds] = {
                "effective_stage1_recall_at_05": _diff(da["effective_stage1_recall_at_05"], db["effective_stage1_recall_at_05"]),
                "effective_bg_slab_fp_count": _diff(da["effective_bg_slab_fp_count"], db["effective_bg_slab_fp_count"]),
                "bg_slab_fp_reduction_pct": _pct_reduction(db["effective_bg_slab_fp_count"], da["effective_bg_slab_fp_count"]),
                "effective_high_glare_recall_at_05": _diff(da["effective_high_glare_recall_at_05"], db["effective_high_glare_recall_at_05"]),
                "estimates_over_instances": _diff(da["estimates_over_instances"], db["estimates_over_instances"]),
                "fallbacks": _diff(da["fallbacks"], db["fallbacks"]),
                "timings": {
                    "mean_stage1_time_per_image_s": _diff(sa["mean_stage1_time_per_image_s"], sb["mean_stage1_time_per_image_s"]),
                    "mean_pose_time_per_image_s": _diff(sa["mean_pose_time_per_image_s"], sb["mean_pose_time_per_image_s"]),
                    "mean_total_time_per_image_s": _diff(sa["mean_total_time_per_image_s"], sb["mean_total_time_per_image_s"]),
                    "fps_total": _diff(sa["fps_total"], sb["fps_total"]),
                    "speedup_total": _ratio(sb["mean_total_time_per_image_s"], sa["mean_total_time_per_image_s"]),
                    "speedup_stage1": _ratio(sb["mean_stage1_time_per_image_s"], sa["mean_stage1_time_per_image_s"]),
                },
            }

        ma = means.get(meth_a)
        mb = means.get(meth_b)
        if ma is None or mb is None or not ma.get("complete") or not mb.get("complete"):
            mean_delta = None
        else:
            mda, mdb = ma["diagnostics"], mb["diagnostics"]
            msa, msb = ma["stats"], mb["stats"]
            mean_delta = {
                "effective_stage1_recall_at_05": _diff(mda["effective_stage1_recall_at_05"], mdb["effective_stage1_recall_at_05"]),
                "effective_bg_slab_fp_count": _diff(mda["total_bg_slab_fp_count"], mdb["total_bg_slab_fp_count"]),
                "bg_slab_fp_reduction_pct": _pct_reduction(mdb["total_bg_slab_fp_count"], mda["total_bg_slab_fp_count"]),
                "effective_high_glare_recall_at_05": _diff(mda["effective_high_glare_recall_at_05"], mdb["effective_high_glare_recall_at_05"]),
                "estimates_over_instances": _diff(mda["mean_estimates_over_instances"], mdb["mean_estimates_over_instances"]),
                "fallbacks": _diff(mda["total_fallbacks"], mdb["total_fallbacks"]),
                "timings": {
                    "mean_stage1_time_per_image_s": _diff(msa["mean_stage1_time_per_image_s"], msb["mean_stage1_time_per_image_s"]),
                    "mean_pose_time_per_image_s": _diff(msa["mean_pose_time_per_image_s"], msb["mean_pose_time_per_image_s"]),
                    "mean_total_time_per_image_s": _diff(msa["mean_total_time_per_image_s"], msb["mean_total_time_per_image_s"]),
                    "fps_from_mean_total_time": _diff(msa["fps_from_mean_total_time"], msb["fps_from_mean_total_time"]),
                    "mean_per_dataset_fps": _diff(msa["mean_per_dataset_fps"], msb["mean_per_dataset_fps"]),
                    "speedup_total": _ratio(msb["mean_total_time_per_image_s"], msa["mean_total_time_per_image_s"]),
                    "speedup_stage1": _ratio(msb["mean_stage1_time_per_image_s"], msa["mean_stage1_time_per_image_s"]),
                },
            }

        out[pair_name] = {
            "definition": f"{meth_a} minus {meth_b}",
            "per_dataset": per_ds,
            "mean_2ds": mean_delta,
        }
    return out


def collect_pose_dataset_entry(
    root: str,
    out_diag_dir: str,
    method: str,
    ds: str,
    denom: Dict[str, Any],
    spec: Dict[str, Any],
    require_diag: bool,
) -> Dict[str, Any]:
    """Collect and validate one pose-evaluated (method, ds) entry strictly from disk."""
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

    # M2.2 Advisory 1: When Stage-1 is shared (shared_from is not None), force
    # coco.segm = None and coco.bbox = None without reading disk bop_eval/<stem>/.
    if shared_from is not None:
        coco_segm_raw = None
        coco_bbox_raw = None
    else:
        coco_segm_path = osp.join(root, "results", "bop_eval", stem, "scores_bop22_coco_segm.json")
        coco_bbox_path = osp.join(root, "results", "bop_eval", stem, "scores_bop22_coco_bbox.json")
        coco_segm_raw = _load_json(coco_segm_path)
        coco_bbox_raw = _load_json(coco_bbox_path)
        if coco_segm_raw is None:
            raise FileNotFoundError(f"Missing COCO segm scores JSON: {coco_segm_path}")
        if coco_bbox_raw is None:
            raise FileNotFoundError(f"Missing COCO bbox scores JSON: {coco_bbox_path}")

    diag_path = osp.join(out_diag_dir, f"{method}_{ds}_diag.json")
    diag = _load_json(diag_path)
    if require_diag and diag is None:
        raise FileNotFoundError(f"Missing diagnostics JSON: {diag_path}")

    st_block = _extract_stats_block(stats)

    entry: Dict[str, Any] = {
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
        "stats": st_block,
        "diag": diag,
    }
    if "is_multiview" in spec:
        entry["is_multiview"] = bool(spec["is_multiview"])
    return entry


def _compute_pose_method_mean(
    method: str,
    method_results: Dict[str, Optional[Dict[str, Any]]],
    all_results: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
    datasets: Tuple[str, ...],
    specs: Dict[str, Dict[str, Any]],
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

    spec = specs[method]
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
            if len(owner_entries) == n and all(e["coco"]["segm"] is not None for e in owner_entries)
            else None
        )
        eff_bbox = (
            _round6(sum(e["coco"]["bbox"]["AP"] for e in owner_entries) / len(owner_entries))
            if len(owner_entries) == n and all(e["coco"]["bbox"] is not None for e in owner_entries)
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

    # M2.2 Advisory 2: Divide by len(valid_fps), NEVER len(entries).
    valid_fps = [e["stats"]["fps_total"] for e in entries if e["stats"].get("fps_total") is not None]
    mean_fps = (sum(valid_fps) / len(valid_fps)) if valid_fps else None

    total_inst = sum(e["stats"]["instances"] for e in entries)
    total_est = sum(e["stats"]["estimates"] for e in entries)

    mv_counts = [e["stats"]["mv_fused_count"] for e in entries if e["stats"].get("mv_fused_count") is not None]
    mv_rates = [e["stats"]["mv_fused_rate"] for e in entries if e["stats"].get("mv_fused_rate") is not None]

    return {
        "n_datasets": n,
        "complete": n == len(datasets),
        "bop19": bop_mean,
        "coco": coco_mean,
        "stats": {
            "total_images": sum(e["stats"]["images"] for e in entries),
            "total_targets": sum(e["stats"]["targets"] for e in entries),
            "total_instances": total_inst,
            "total_estimates": total_est,
            "total_fallbacks": sum(e["stats"]["fallbacks"] for e in entries),
            "mean_estimate_coverage": _round6(sum(e["stats"]["estimate_coverage"] for e in entries) / n),
            "mean_stage1_time_per_image_s": _round6(mean_s1),
            "mean_pose_time_per_image_s": _round6(mean_pose),
            "mean_total_time_per_image_s": _round6(mean_tot),
            "fps_from_mean_total_time": _round6(1.0 / mean_tot) if mean_tot > 0 else None,
            "mean_per_dataset_fps": _round6(mean_fps),
            "total_mv_fused_count": sum(mv_counts) if len(mv_counts) == n else None,
            "mean_mv_fused_rate": _round6(sum(mv_rates) / len(mv_rates)) if len(mv_rates) == n else None,
        },
    }


def _effective_coco_ap(
    all_results: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
    specs: Dict[str, Dict[str, Any]],
    method: str,
    ds: str,
) -> Tuple[Optional[float], Optional[float]]:
    owner = specs[method]["stage1_source_method"]
    entry = all_results.get(owner, {}).get(ds)
    if entry is None:
        return None, None
    segm = entry["coco"].get("segm")
    bbox = entry["coco"].get("bbox")
    return (
        None if segm is None else segm["AP"],
        None if bbox is None else bbox["AP"],
    )


def _compute_pose_comparisons(
    all_results: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
    means_2ds: Dict[str, Optional[Dict[str, Any]]],
    datasets: Tuple[str, ...],
    specs: Dict[str, Dict[str, Any]],
    pairs: Tuple[Tuple[str, str, str], ...],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for pair_name, meth_a, meth_b in pairs:
        per_ds: Dict[str, Optional[Dict[str, Any]]] = {}
        for ds in datasets:
            ea = all_results.get(meth_a, {}).get(ds)
            eb = all_results.get(meth_b, {}).get(ds)
            if ea is None or eb is None:
                per_ds[ds] = None
                continue
            sa_segm, sa_bbox = _effective_coco_ap(all_results, specs, meth_a, ds)
            sb_segm, sb_bbox = _effective_coco_ap(all_results, specs, meth_b, ds)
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
                "estimate_coverage": _diff(
                    ea["stats"]["estimate_coverage"],
                    eb["stats"]["estimate_coverage"],
                ),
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
                    "fps_total": _diff(
                        ea["stats"]["fps_total"],
                        eb["stats"]["fps_total"],
                    ),
                    "speedup_total": _ratio(
                        eb["stats"]["mean_total_time_per_image_s"],
                        ea["stats"]["mean_total_time_per_image_s"],
                    ),
                },
            }

        ma = means_2ds.get(meth_a)
        mb = means_2ds.get(meth_b)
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
                "estimate_coverage": _diff(
                    ma["stats"]["mean_estimate_coverage"],
                    mb["stats"]["mean_estimate_coverage"],
                ),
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
                    "mean_per_dataset_fps": _diff(
                        ma["stats"]["mean_per_dataset_fps"],
                        mb["stats"]["mean_per_dataset_fps"],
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
            "mean_2ds": mean_delta,
        }
    return out


def aggregate_m2_3(
    root: str,
    out_diag_dir: str,
    allow_incomplete: bool = False,
) -> Dict[str, Any]:
    """Build the full M2.3 report dictionary strictly from disk."""
    missing_entries: List[str] = []

    # ---- Section 1: HB & ITODD Diagnostics ----
    hb_itodd_denoms = {ds: load_dataset_denominator(root, ds) for ds in HB_ITODD_DATASETS}
    hb_itodd_results: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {m: {} for m in HB_ITODD_METHODS}
    for method in HB_ITODD_METHODS:
        for ds in HB_ITODD_DATASETS:
            try:
                hb_itodd_results[method][ds] = collect_diag_dataset_entry(
                    root=root,
                    out_diag_dir=out_diag_dir,
                    method=method,
                    ds=ds,
                    denom=hb_itodd_denoms[ds],
                )
            except FileNotFoundError:
                if not allow_incomplete:
                    raise
                hb_itodd_results[method][ds] = None
                missing_entries.append(f"hb_itodd:{method}/{ds}")

    _resolve_effective_hb_itodd_diagnostics(hb_itodd_results)
    hb_itodd_means = {m: _compute_hb_itodd_mean(hb_itodd_results[m]) for m in HB_ITODD_METHODS}
    hb_itodd_cmps = _compute_hb_itodd_comparisons(hb_itodd_results, hb_itodd_means)

    hb_itodd_section = {
        "datasets_order": list(HB_ITODD_DATASETS),
        "methods": HB_ITODD_METHODS,
        "dataset_denominators": hb_itodd_denoms,
        "results": hb_itodd_results,
        "means_2ds": hb_itodd_means,
        "comparisons": hb_itodd_cmps,
    }

    # ---- Section 2: Dir-D Multi-View on ycbv & tless ----
    dirdmv_denoms = {ds: load_dataset_denominator(root, ds) for ds in DIRDMV_DATASETS}
    dirdmv_results: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {m: {} for m in DIRDMV_METHODS}
    for method, spec in DIRDMV_METHODS.items():
        for ds in DIRDMV_DATASETS:
            try:
                dirdmv_results[method][ds] = collect_pose_dataset_entry(
                    root=root,
                    out_diag_dir=out_diag_dir,
                    method=method,
                    ds=ds,
                    denom=dirdmv_denoms[ds],
                    spec=spec,
                    require_diag=True,
                )
            except FileNotFoundError:
                if not allow_incomplete:
                    raise
                dirdmv_results[method][ds] = None
                missing_entries.append(f"dirdmv:{method}/{ds}")

    dirdmv_means = {
        m: _compute_pose_method_mean(m, dirdmv_results[m], dirdmv_results, DIRDMV_DATASETS, DIRDMV_METHODS)
        for m in DIRDMV_METHODS
    }
    dirdmv_cmps = _compute_pose_comparisons(
        dirdmv_results, dirdmv_means, DIRDMV_DATASETS, DIRDMV_METHODS, DIRDMV_COMPARISONS
    )

    dirdmv_section = {
        "is_multiview": True,
        "label": "Multi-View (Dir-D Pose-Graph NBV Fusion using BOP scene_camera.json extrinsics; not directly comparable to single-view methods)",
        "datasets_order": list(DIRDMV_DATASETS),
        "methods": DIRDMV_METHODS,
        "dataset_denominators": dirdmv_denoms,
        "results": dirdmv_results,
        "means_2ds": dirdmv_means,
        "comparisons": dirdmv_cmps,
    }

    # ---- Section 3: Full Ablations on tless & ycbv ----
    abl_denoms = {ds: load_dataset_denominator(root, ds) for ds in ABLATION_DATASETS}
    abl_results: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {m: {} for m in ABLATION_METHODS}
    for method, spec in ABLATION_METHODS.items():
        require_diag = not method.startswith("free6d")
        for ds in ABLATION_DATASETS:
            try:
                abl_results[method][ds] = collect_pose_dataset_entry(
                    root=root,
                    out_diag_dir=out_diag_dir,
                    method=method,
                    ds=ds,
                    denom=abl_denoms[ds],
                    spec=spec,
                    require_diag=require_diag,
                )
            except FileNotFoundError:
                if not allow_incomplete:
                    raise
                abl_results[method][ds] = None
                missing_entries.append(f"ablations:{method}/{ds}")

    abl_means = {
        m: _compute_pose_method_mean(m, abl_results[m], abl_results, ABLATION_DATASETS, ABLATION_METHODS)
        for m in ABLATION_METHODS
    }
    abl_cmps = _compute_pose_comparisons(
        abl_results, abl_means, ABLATION_DATASETS, ABLATION_METHODS, ABLATION_COMPARISONS
    )

    ablations_section = {
        "datasets_order": list(ABLATION_DATASETS),
        "ablation_chain": list(ABLATION_CHAIN),
        "methods": ABLATION_METHODS,
        "dataset_denominators": abl_denoms,
        "results": abl_results,
        "means_2ds": abl_means,
        "comparisons": abl_cmps,
    }

    return {
        "schema_version": "1.0",
        "milestone": "M2.3",
        "complete": len(missing_entries) == 0,
        "missing_entries": missing_entries,
        "hb_itodd_diagnostics": hb_itodd_section,
        "dirdmv_multiview": dirdmv_section,
        "ablations_ycbv_tless": ablations_section,
    }


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Aggregate M2.3 HB/ITODD diagnostics, Dir-D multi-view, and ablations.")
    ap.add_argument("--root", default="./datasets/bop23_challenge")
    ap.add_argument("--out_diag_dir", default="./outputs/next_bop23")
    ap.add_argument("--out_json", default="./outputs/next_bop23/m2_3_diag_dirdmv_ablations.json")
    ap.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Allow missing method/dataset runs (marks missing entries as null without failing).",
    )
    args = ap.parse_args(argv)

    report = aggregate_m2_3(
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
