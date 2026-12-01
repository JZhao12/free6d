"""
Compute CPU-only `mask_visib` & timing diagnostics for existing Free6D baseline
predictions on HB and ITODD without modifying any `free6d*` files.

Usage:
  python -m src.scripts.compute_free6d_diag [--root ./datasets/bop23_challenge] [--out_dir ./outputs/next_bop23]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import os.path as osp
from typing import Dict, List, Tuple

import numpy as np

from src.pose.bop_io import SceneReader, det_mask, load_detections, load_targets
from src.scripts.run_next_bop import compute_mask_visib_diagnostics
from src.utils.bop_meta import default_prediction_filename, split_dashed


def compute_free6d_dataset_diag(
    ds: str,
    root: str = "./datasets/bop23_challenge",
    out_dir: str = "./outputs/next_bop23",
) -> Dict:
    ds_dir = osp.join(root, "datasets", ds)
    seg_path = osp.join(root, "results", "seg_exps", default_prediction_filename(ds, rendering="pyrender"))
    stem = f"free6d_{ds}-{split_dashed(ds)}"
    csv_path = osp.join(root, "results", "pose_exps", f"{stem}.csv")
    stats_path = osp.join(root, "results", "pose_exps", f"{stem}_stats.json")

    for p in (seg_path, csv_path, stats_path):
        if not osp.isfile(p):
            raise FileNotFoundError(f"Required Free6D output missing: {p}")

    targets = load_targets(ds_dir)
    reader = SceneReader(ds_dir, ds)
    images: List[Tuple[int, int]] = sorted(targets.keys())

    loaded = load_detections(seg_path)
    known_times = [
        float(ds_list[0]["time"])
        for ds_list in loaded.values()
        if ds_list and "time" in ds_list[0] and float(ds_list[0]["time"]) > 0.0
    ]
    fb_time = float(np.mean(known_times)) if known_times else 0.0

    kept_masks_by_img: Dict[Tuple[int, int], List[np.ndarray]] = {}
    stage1_times: List[float] = []
    bg_slab_raw_count = 0
    bg_slab_fp_count = 0

    for sc, im in images:
        dets_raw = loaded.get((sc, im), [])
        t_s1 = float(dets_raw[0]["time"]) if (dets_raw and "time" in dets_raw[0]) else fb_time
        stage1_times.append(t_s1)
        masks_img: List[np.ndarray] = []
        H = W = None
        for d in dets_raw:
            m = det_mask(d)
            if H is None:
                H, W = m.shape[:2]
            frac = float(m.sum()) / float(max(H * W, 1))
            if frac > 0.65:
                bg_slab_raw_count += 1
                bg_slab_fp_count += 1
            masks_img.append(m)
        kept_masks_by_img[(sc, im)] = masks_img

    with open(stats_path) as f:
        stats = json.load(f)
    with open(csv_path, newline="") as f:
        csv_rows = sum(1 for _ in csv.DictReader(f))

    total_estimates = int(stats["counts"]["estimates"])
    if csv_rows != total_estimates:
        raise ValueError(f"{csv_path} row count {csv_rows} != stats estimates {total_estimates}")
    total_instances = int(stats["counts"]["instances"])

    mean_pose = float(stats["mean_pose_time_per_image"])
    mean_tot = float(stats["mean_total_time_per_image"])

    diag = compute_mask_visib_diagnostics(
        reader=reader,
        dataset=ds,
        images=images,
        kept_masks_by_img=kept_masks_by_img,
        bg_slab_raw_count=bg_slab_raw_count,
        bg_slab_fp_count=bg_slab_fp_count,
        total_estimates=total_estimates,
        total_instances=total_instances,
        stage1_times=stage1_times,
        pose_times=[mean_pose],
        total_times=[mean_tot],
        full_method="free6d",
        track="rgb",
        mode="free6d_baseline",
    )
    if diag is None:
        raise RuntimeError(f"No mask_visib ground truth masks found for {ds} under {ds_dir}")

    os.makedirs(out_dir, exist_ok=True)
    out_path = osp.join(out_dir, f"free6d_{ds}_diag.json")
    with open(out_path, "w") as f:
        json.dump(diag, f, indent=2)
    return diag


def main():
    ap = argparse.ArgumentParser(description="Compute CPU-only Free6D diagnostics on HB and ITODD")
    ap.add_argument("--root", default="./datasets/bop23_challenge")
    ap.add_argument("--out_dir", default="./outputs/next_bop23")
    ap.add_argument("--datasets", nargs="+", default=["hb", "itodd"])
    args = ap.parse_args()

    for ds in args.datasets:
        diag = compute_free6d_dataset_diag(ds, root=args.root, out_dir=args.out_dir)
        print(f"[free6d_{ds}_diag] {json.dumps(diag)}")


if __name__ == "__main__":
    main()
