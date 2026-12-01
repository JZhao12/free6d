"""
Build the consolidated M2.4 master BOP'23 benchmark summary (`master_bop23_results.json`
and `master_bop23_results.md`) strictly from verified on-disk artifacts.

Data sources read directly from disk:
  1. `datasets/bop23_challenge/` via `aggregate_m2_2_5gt` & `aggregate_m2_3`:
     - `datasets/<ds>/test_targets_bop19.json` denominators
     - `results/pose_exps/*_stats.json`
     - `results/bop_eval_pose/*/scores_bop19.json`
     - `results/bop_eval/*/scores_bop22_coco_{segm,bbox}.json`
     - `outputs/next_bop23/*_diag.json`
  2. `docs/bop_website_scores/*.json` (all 21 files: 7 free6d bop19, 7 free6d coco_segm,
     7 free6drefine bop19), cross-checked to <= 1e-12 against local 5-GT results.
  3. `outputs/next_bop23/m2_2_5gt_dual_track.json` & `m2_3_diag_dirdmv_ablations.json`
     (cross-checked to <= 1e-12 against fresh raw-disk aggregation) and
     `m2_1_dirabrgb_vs_dirabcrgb_cmp.json` (isolated strided subset section).
  4. `outputs/next_m1_m4/{bench_direction_ab,bench_direction_c,bench_direction_d,closed_loop_sim_results}.json`.
  5. Embedded verified literature baselines (optionally cross-checked against
     `--baselines_md BASELINES_LITERATURE.md`).

Strict isolation & no-conflation guarantees:
  - 5-GT Mean ({lmo, tless, tudl, icbin, ycbv}) vs 7-ds BOP Mean are never conflated.
  - `streamsymrgb` / `streamsymrgbd` have `null` (`N/A (no public GT)`) for HB/ITODD
    pose/segm GT scores and 7-ds GT mean; 7-ds runtime/FPS and HB/ITODD diagnostics
    are reported in dedicated sections.
  - Table A (2D Segm), Table B (Pure-RGB 6D Pose), and Table C (RGB-D 6D Pose) are
    strictly separated, and Multi-View (`dirdmv*`, `is_multiview=True`) is strictly
    isolated from Single-View rows.
  - External continuous video sequence is strictly excluded (verified absent from
    both JSON and Markdown outputs).
  - `render_master_markdown(report)` is a pure deterministic function taking ONLY
    `report` (zero disk reads, zero hardcoded numeric literals), guaranteeing zero
    drift between `master_bop23_results.json` and `master_bop23_results.md`.
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from src.scripts.aggregate_m2_2_5gt import (
    DATASETS_5GT,
    _diff,
    _load_json,
    _ratio,
    _round6,
    aggregate_m2_2,
    load_dataset_denominator,
)
from src.scripts.aggregate_m2_3 import (
    ABLATION_CHAIN,
    ABLATION_DATASETS,
    ABLATION_METHODS,
    DIRDMV_DATASETS,
    HB_ITODD_DATASETS,
    aggregate_m2_3,
)
from src.utils.bop_meta import BOP23_DATASETS, split_dashed

DATASETS_7DS: Tuple[str, ...] = tuple(BOP23_DATASETS)
DATASETS_DIAG_2: Tuple[str, ...] = HB_ITODD_DATASETS

DATASET_DISPLAY_NAMES: Dict[str, str] = {
    "lmo": "LM-O",
    "tless": "T-LESS",
    "tudl": "TUD-L",
    "icbin": "IC-BIN",
    "itodd": "ITODD",
    "hb": "HB",
    "ycbv": "YCB-V",
}

FORBIDDEN_EXTERNAL_TOKENS: Tuple[str, ...] = ("Pose-" + "Pipeline", "test_" + "all")

BOP_METHOD_URLS: Dict[str, str] = {
    "free6d_1830": "https://bop.felk.cvut.cz/method_info/1830/",
    "free6drefine_1831": "https://bop.felk.cvut.cz/method_info/1831/",
}

NEW_BIBTEX_ENTRIES: Dict[str, str] = {
    "caraffa2025freezev2": (
        "@article{caraffa2025freezev2,\n"
        "  author  = {Caraffa, Andrea and Boscaini, Davide and Poiesi, Fabio},\n"
        "  title   = {Accurate and efficient zero-shot {6D} pose estimation with frozen foundation models},\n"
        "  journal = {arXiv preprint arXiv:2506.09784},\n"
        "  year    = {2025}\n"
        "}"
    ),
    "chen2025zeropose": (
        "@article{chen2025zeropose,\n"
        "  author  = {Chen, Jianqiu and Sun, Mingshan and Bao, Tianpeng and Zhao, Rui and Wu, Liwei and He, Zhenyu},\n"
        "  title   = {{ZeroPose}: {CAD}-prompted zero-shot object {6D} pose estimation in cluttered scenes},\n"
        "  journal = {IEEE Trans. Circuits Syst. Video Technol.},\n"
        "  volume  = {35},\n"
        "  number  = {2},\n"
        "  pages   = {1251--1264},\n"
        "  year    = {2025}\n"
        "}"
    ),
}

CITATION_KEYS_MAP: Dict[str, str] = {
    "CNOS": "nguyen2023cnos",
    "SAM-6D": "lin2024sam6d",
    "ZS6D": "ausserlechner2024zs6d",
    "MegaPose": "labbe2022megapose",
    "GenFlow": "moon2024genflow",
    "GigaPose": "nguyen2024gigapose",
    "FoundPose": "ornek2024foundpose",
    "Pos3R": "deng2025pos3r",
    "FoundationPose": "wen2024foundationpose",
    "FreeZe": "caraffa2024freeze",
    "FreeZeV2": "caraffa2025freezev2",
    "ZeroPose": "chen2025zeropose",
    "BOP23": "hodan2024bop",
}


def _lit_ds_dict(
    lmo: Optional[float],
    tless: Optional[float],
    tudl: Optional[float],
    icbin: Optional[float],
    itodd: Optional[float],
    hb: Optional[float],
    ycbv: Optional[float],
) -> Dict[str, Optional[float]]:
    return {
        "lmo": lmo,
        "tless": tless,
        "tudl": tudl,
        "icbin": icbin,
        "itodd": itodd,
        "hb": hb,
        "ycbv": ycbv,
    }


def _make_lit_row(
    *,
    method: str,
    track: str,
    modality: str,
    training_free: Any,
    datasets_pct: Dict[str, Optional[float]],
    time_s_per_img: Optional[str],
    source: str,
    cite_key: str,
    templates: Optional[str] = None,
    detections: Optional[str] = None,
    refinement: Optional[str] = None,
    mean_7ds_reported_pct: Optional[float] = None,
    mean_7ds_footnote: Optional[str] = None,
    mean_7ds_note: Optional[str] = None,
) -> Dict[str, Any]:
    vals_5 = [datasets_pct[d] for d in DATASETS_5GT]
    vals_7 = [datasets_pct[d] for d in DATASETS_7DS]
    mean_5 = round(sum(vals_5) / 5.0, 1) if all(v is not None for v in vals_5) else None
    mean_7_calc = round(sum(vals_7) / 7.0, 1) if all(v is not None for v in vals_7) else None
    rep_7 = mean_7ds_reported_pct if mean_7ds_reported_pct is not None else mean_7_calc
    row: Dict[str, Any] = {
        "method": method,
        "method_id": None,
        "is_ours": False,
        "is_multiview": False,
        "track": track,
        "modality": modality,
        "training_free": training_free,
        "datasets_pct": datasets_pct,
        "mean_5ds_gt_pct": mean_5,
        "mean_7ds_bop_pct": mean_7_calc,
        "mean_7ds_reported_pct": rep_7,
        "mean_7ds_footnote": mean_7ds_footnote,
        "mean_7ds_note": mean_7ds_note,
        "time_s_per_img": time_s_per_img,
        "source": source,
        "cite_key": cite_key,
    }
    if templates is not None:
        row["templates"] = templates
    if detections is not None:
        row["detections"] = detections
    if refinement is not None:
        row["refinement"] = refinement
    return row


LITERATURE_TABLE_A_RGB: Tuple[Dict[str, Any], ...] = (
    _make_lit_row(
        method="CNOS (SAM + DINOv2)",
        track="rgb",
        modality="RGB",
        templates="Pyrender",
        training_free=True,
        datasets_pct=_lit_ds_dict(33.3, 38.3, 35.8, 27.2, 14.8, 45.9, 57.6),
        time_s_per_img="1.71 (V100)",
        source="ICCVW'23 T1/T4",
        cite_key="nguyen2023cnos",
    ),
    _make_lit_row(
        method="CNOS (SAM + DINOv2)",
        track="rgb",
        modality="RGB",
        templates="BlenderProc",
        training_free=True,
        datasets_pct=_lit_ds_dict(39.6, 39.7, 39.1, 28.4, 28.2, 48.0, 59.5),
        time_s_per_img="--",
        source="ICCVW'23 T1",
        cite_key="nguyen2023cnos",
    ),
    _make_lit_row(
        method="CNOS (FastSAM + DINOv2)",
        track="rgb",
        modality="RGB",
        templates="BlenderProc",
        training_free=True,
        datasets_pct=_lit_ds_dict(39.7, 37.4, 48.0, 27.0, 25.4, 51.1, 59.9),
        time_s_per_img="0.34 (V100)",
        source="ICCVW'23 T1/T4",
        cite_key="nguyen2023cnos",
    ),
    _make_lit_row(
        method="SAM-6D ISM (FastSAM, sem only)",
        track="rgb",
        modality="RGB",
        templates="Pyrender",
        training_free=True,
        datasets_pct=_lit_ds_dict(39.5, 37.6, 48.7, 25.7, 25.3, 51.2, 60.2),
        time_s_per_img="0.45 (3090)",
        source="CVPR'24 T1/T6",
        cite_key="lin2024sam6d",
    ),
    _make_lit_row(
        method="SAM-6D ISM (SAM, sem only)",
        track="rgb",
        modality="RGB",
        templates="Pyrender",
        training_free=True,
        datasets_pct=_lit_ds_dict(43.4, 39.1, 48.2, 33.3, 28.8, 55.1, 60.3),
        time_s_per_img="2.80 (3090)",
        source="CVPR'24 T1/T6",
        cite_key="lin2024sam6d",
    ),
)

LITERATURE_TABLE_A_RGBD_REF: Tuple[Dict[str, Any], ...] = (
    _make_lit_row(
        method="SAM-6D ISM (SAM, Full)",
        track="rgbd",
        modality="RGB-D",
        templates="Pyrender",
        training_free=True,
        datasets_pct=_lit_ds_dict(46.0, 45.1, 56.9, 35.7, 33.2, 59.3, 60.5),
        time_s_per_img="2.80 (3090)",
        source="CVPR'24 T1/T6",
        cite_key="lin2024sam6d",
    ),
)

LITERATURE_TABLE_B_PURE_RGB: Tuple[Dict[str, Any], ...] = (
    _make_lit_row(
        method="ZS6D (ICRA'24)",
        track="rgb",
        modality="RGB",
        detections="SAM/Custom",
        refinement="--",
        training_free=True,
        datasets_pct=_lit_ds_dict(21.0, 29.8, None, None, None, None, 32.4),
        time_s_per_img="--",
        source="arXiv:2309.11986",
        cite_key="ausserlechner2024zs6d",
    ),
    _make_lit_row(
        method="MegaPose (CoRL'22, coarse)",
        track="rgb",
        modality="RGB",
        detections="CNOS",
        refinement="--",
        training_free=False,
        datasets_pct=_lit_ds_dict(22.9, 17.7, 25.8, 15.2, 10.8, 25.1, 28.1),
        time_s_per_img="--",
        source="Pos3R'25 T1",
        cite_key="labbe2022megapose",
    ),
    _make_lit_row(
        method="GenFlow (CVPR'24, coarse)",
        track="rgb",
        modality="RGB",
        detections="CNOS",
        refinement="--",
        training_free=False,
        datasets_pct=_lit_ds_dict(25.0, 21.5, 30.0, 16.8, 15.4, 28.3, 27.7),
        time_s_per_img="--",
        source="Pos3R'25 T1",
        cite_key="moon2024genflow",
    ),
    _make_lit_row(
        method="GigaPose (CVPR'24, coarse)",
        track="rgb",
        modality="RGB",
        detections="CNOS",
        refinement="--",
        training_free=False,
        datasets_pct=_lit_ds_dict(29.9, 27.3, 30.2, 23.1, 18.8, 34.8, 29.0),
        time_s_per_img="0.384 (pose)",
        source="CVPR'24 T1 / Pos3R T1",
        cite_key="nguyen2024gigapose",
    ),
    _make_lit_row(
        method="FoundPose (ECCV'24, coarse)",
        track="rgb",
        modality="RGB",
        detections="CNOS",
        refinement="--",
        training_free=True,
        datasets_pct=_lit_ds_dict(39.6, 33.8, 46.7, 23.9, 20.4, 50.8, 45.2),
        time_s_per_img="1.70",
        source="Pos3R'25 T1",
        cite_key="ornek2024foundpose",
    ),
    _make_lit_row(
        method="FoundPose + FM (1-hyp)",
        track="rgb",
        modality="RGB",
        detections="CNOS",
        refinement="Featuremetric",
        training_free=True,
        datasets_pct=_lit_ds_dict(39.5, 39.6, 56.7, 28.3, 26.2, 58.5, 49.7),
        time_s_per_img="--",
        source="FoundPose arXiv T1",
        cite_key="ornek2024foundpose",
    ),
    _make_lit_row(
        method="Pos3R (CVPR'25, 40 tpl)",
        track="rgb",
        modality="RGB",
        detections="CNOS (FastSAM)",
        refinement="--",
        training_free=True,
        datasets_pct=_lit_ds_dict(32.3, 31.5, 47.3, 33.1, 25.1, 53.7, 53.9),
        mean_7ds_reported_pct=39.5,
        mean_7ds_footnote="*",
        mean_7ds_note="Paper-reported 7-ds mean 39.5% from unrounded recalls (arithmetic mean of 1-decimal table values is 39.6%).",
        time_s_per_img="1.40",
        source="CVPR'25 T1",
        cite_key="deng2025pos3r",
    ),
    _make_lit_row(
        method="MegaPose (5-hyp)",
        track="rgb",
        modality="RGB",
        detections="CNOS",
        refinement="MegaPose",
        training_free=False,
        datasets_pct=_lit_ds_dict(56.0, 50.7, 68.4, 41.4, 33.8, 70.4, 62.1),
        time_s_per_img="47.4",
        source="Pos3R'25 T1",
        cite_key="labbe2022megapose",
    ),
    _make_lit_row(
        method="GenFlow (CVPR'24)",
        track="rgb",
        modality="RGB",
        detections="CNOS",
        refinement="GenFlow",
        training_free=False,
        datasets_pct=_lit_ds_dict(56.3, 52.3, 68.4, 45.3, 39.5, 73.9, 63.3),
        mean_7ds_reported_pct=57.0,
        mean_7ds_footnote="*",
        mean_7ds_note="Reported as 57.0* in Pos3R'25 T1 (matches arithmetic mean 57.0%).",
        time_s_per_img="20.9",
        source="Pos3R'25 T1",
        cite_key="moon2024genflow",
    ),
    _make_lit_row(
        method="FoundPose + MegaPose (5-hyp)",
        track="rgb",
        modality="RGB",
        detections="CNOS",
        refinement="MegaPose",
        training_free=False,
        datasets_pct=_lit_ds_dict(58.6, 54.9, 65.7, 44.4, 36.1, 70.3, 67.3),
        time_s_per_img="11.2",
        source="Pos3R'25 T1",
        cite_key="ornek2024foundpose",
    ),
    _make_lit_row(
        method="Pos3R + MegaPose (5-hyp)",
        track="rgb",
        modality="RGB",
        detections="CNOS (FastSAM)",
        refinement="MegaPose",
        training_free=False,
        datasets_pct=_lit_ds_dict(56.5, 57.5, 66.8, 46.0, 37.5, 70.1, 66.4),
        time_s_per_img="8.0",
        source="CVPR'25 T1",
        cite_key="deng2025pos3r",
    ),
    _make_lit_row(
        method="GigaPose + MegaPose (5-hyp)",
        track="rgb",
        modality="RGB",
        detections="CNOS",
        refinement="MegaPose",
        training_free=False,
        datasets_pct=_lit_ds_dict(59.9, 57.0, 64.5, 46.7, 39.7, 72.2, 66.3),
        mean_7ds_reported_pct=57.9,
        mean_7ds_footnote="*",
        mean_7ds_note="Reported as 57.9% in Pos3R'25 T1 (arithmetic mean of 1-decimal table values is 58.0%).",
        time_s_per_img="7.3",
        source="Pos3R'25 T1",
        cite_key="nguyen2024gigapose",
    ),
    _make_lit_row(
        method="FoundPose + FM + MegaPose (5-hyp)",
        track="rgb",
        modality="RGB",
        detections="CNOS",
        refinement="FM + MegaPose",
        training_free=False,
        datasets_pct=_lit_ds_dict(61.0, 57.0, 69.3, 47.9, 40.7, 72.3, 69.0),
        time_s_per_img="20.5",
        source="FoundPose arXiv T1",
        cite_key="ornek2024foundpose",
    ),
    _make_lit_row(
        method="GigaPose + GenFlow (5-hyp)",
        track="rgb",
        modality="RGB",
        detections="CNOS",
        refinement="GenFlow",
        training_free=False,
        datasets_pct=_lit_ds_dict(63.1, 58.2, 66.4, 49.8, 45.3, 75.6, 65.2),
        time_s_per_img="10.64",
        source="GigaPose CVPR'24 T1",
        cite_key="nguyen2024gigapose",
    ),
)

LITERATURE_TABLE_C_RGBD: Tuple[Dict[str, Any], ...] = (
    _make_lit_row(
        method="MegaPose-RGBD (BOP'23 #3)",
        track="rgbd",
        modality="RGB-D",
        detections="CNOS",
        refinement="MegaPose + Depth",
        training_free=False,
        datasets_pct=_lit_ds_dict(62.6, 48.7, 85.1, 46.7, 46.8, 73.0, 76.4),
        time_s_per_img="~34",
        source="SAM-6D T2 / BOP'23",
        cite_key="labbe2022megapose",
    ),
    _make_lit_row(
        method="SAM-6D (BOP'23 #5)",
        track="rgbd",
        modality="RGB-D",
        detections="CNOS",
        refinement="PEM (no refine)",
        training_free=False,
        datasets_pct=_lit_ds_dict(63.5, 43.0, 80.2, 51.8, 48.4, 69.1, 79.2),
        mean_7ds_reported_pct=62.2,
        mean_7ds_footnote="*",
        mean_7ds_note="BOP'23 #5 leaderboard 7-ds mean 62.2* (matches arithmetic mean 62.2%).",
        time_s_per_img="3.87",
        source="BOP'23 T3",
        cite_key="lin2024sam6d",
    ),
    _make_lit_row(
        method="SAM-6D (FastSAM, CVPR'24)",
        track="rgbd",
        modality="RGB-D",
        detections="SAM-6D ISM (FastSAM)",
        refinement="PEM (no refine)",
        training_free=False,
        datasets_pct=_lit_ds_dict(66.7, 48.5, 82.9, 51.0, 57.2, 73.6, 83.4),
        time_s_per_img="1.43 (3090)",
        source="CVPR'24 T2/T6",
        cite_key="lin2024sam6d",
    ),
    _make_lit_row(
        method="GenFlow-MultiHypo16 (CVPR'24)",
        track="rgbd",
        modality="RGB-D",
        detections="CNOS (FastSAM)",
        refinement="GenFlow + Depth",
        training_free=False,
        datasets_pct=_lit_ds_dict(62.9, 51.7, 85.8, 53.3, 55.9, 78.2, 82.5),
        time_s_per_img="~20–35",
        source="CVPR'24 T1",
        cite_key="moon2024genflow",
    ),
    _make_lit_row(
        method="GenFlow-MultiHypo16 (BOP'23 #1)",
        track="rgbd",
        modality="RGB-D",
        detections="CNOS (FastSAM)",
        refinement="GenFlow + Depth",
        training_free=False,
        datasets_pct=_lit_ds_dict(63.5, 52.1, 86.2, 53.4, 55.4, 77.9, 83.3),
        time_s_per_img="34.58",
        source="BOP'23 T3",
        cite_key="moon2024genflow",
    ),
    _make_lit_row(
        method="SAM-6D (SAM, CVPR'24)",
        track="rgbd",
        modality="RGB-D",
        detections="SAM-6D ISM (SAM)",
        refinement="PEM (no refine)",
        training_free=False,
        datasets_pct=_lit_ds_dict(69.9, 51.5, 90.4, 58.8, 60.2, 77.6, 84.5),
        time_s_per_img="4.37 (3090)",
        source="CVPR'24 T2/T6",
        cite_key="lin2024sam6d",
    ),
    _make_lit_row(
        method="FoundationPose (CVPR'24)",
        track="rgbd",
        modality="RGB-D",
        detections="CNOS",
        refinement="Render-and-compare (RGB-D)",
        training_free=False,
        datasets_pct=_lit_ds_dict(73.3, 61.7, 90.6, 52.8, 60.9, 80.9, 88.2),
        time_s_per_img="~1.3/obj (+det)",
        source="CVPR'24 / NVIDIA",
        cite_key="wen2024foundationpose",
    ),
    _make_lit_row(
        method="FreeZe (ECCV'24, no refine)",
        track="rgbd",
        modality="RGB-D",
        detections="CNOS",
        refinement="None (GeDi+DINOv2)",
        training_free=True,
        datasets_pct=_lit_ds_dict(67.6, 50.0, 88.1, 48.7, 52.0, 76.1, 77.4),
        time_s_per_img="--",
        source="ECCV'24 T1",
        cite_key="caraffa2024freeze",
    ),
    _make_lit_row(
        method="FreeZe (ECCV'24, +SAR/ICP)",
        track="rgbd",
        modality="RGB-D",
        detections="CNOS",
        refinement="ICP + SAR",
        training_free=True,
        datasets_pct=_lit_ds_dict(69.0, 52.0, 93.6, 49.9, 56.1, 79.0, 85.3),
        time_s_per_img="2.72",
        source="ECCV'24 T1",
        cite_key="caraffa2024freeze",
    ),
    _make_lit_row(
        method="FreeZe (ECCV'24, +SAR/ICP)",
        track="rgbd",
        modality="RGB-D",
        detections="SAM-6D",
        refinement="ICP + SAR",
        training_free=True,
        datasets_pct=_lit_ds_dict(71.6, 53.1, 94.9, 54.5, 58.6, 79.6, 84.0),
        time_s_per_img="4.79",
        source="ECCV'24 T1",
        cite_key="caraffa2024freeze",
    ),
    _make_lit_row(
        method="FreeZeV2 (arXiv'25)",
        track="rgbd",
        modality="RGB-D",
        detections="CNOS",
        refinement="ICP + SAR",
        training_free=True,
        datasets_pct=_lit_ds_dict(63.8, 68.2, 94.6, 58.7, 51.5, 82.2, 78.8),
        time_s_per_img="1.50",
        source="arXiv:2506.09784 T2",
        cite_key="caraffa2025freezev2",
    ),
    _make_lit_row(
        method="FreeZeV2 (arXiv'25, ensemble)",
        track="rgbd",
        modality="RGB-D",
        detections="Multi-det Ensemble",
        refinement="ICP + SAR",
        training_free=True,
        datasets_pct=_lit_ds_dict(None, None, None, None, None, None, None),
        mean_7ds_reported_pct=80.1,
        time_s_per_img="4.40",
        source="arXiv:2506.09784 T2",
        cite_key="caraffa2025freezev2",
    ),
    _make_lit_row(
        method="FreeZeV2.1 (BOP'24 Accurate)",
        track="rgbd",
        modality="RGB-D",
        detections="Multi-det Ensemble",
        refinement="ICP + SAR (M=2N)",
        training_free=True,
        datasets_pct=_lit_ds_dict(77.7, 79.9, 97.5, 71.1, 75.4, 89.5, 91.8),
        time_s_per_img="21.71",
        source="BOP'24 Leaderboard",
        cite_key="caraffa2025freezev2",
    ),
    _make_lit_row(
        method="ZeroPose (TCSVT'25 / BOP'23)",
        track="rgbd",
        modality="RGB-D",
        detections="SAM+ImageBind",
        refinement="Multi-Hypo Refinement",
        training_free="Mixed/TF",
        datasets_pct=_lit_ds_dict(None, None, None, None, None, None, None),
        mean_7ds_reported_pct=53.8,
        time_s_per_img="3.82 (det)",
        source="BOP'23 T3/T6",
        cite_key="chen2025zeropose",
    ),
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def _max_abs_tree_diff(a: Any, b: Any, path: str = "$") -> float:
    """Compare two JSON-like structures strictly, returning max numeric abs diff."""
    if isinstance(a, bool) or isinstance(b, bool):
        if type(a) is not type(b) or a != b:
            raise ValueError(f"Boolean mismatch at {path}: {a!r} vs {b!r}")
        return 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    if isinstance(a, dict) and isinstance(b, dict):
        keys_a = set(a.keys())
        keys_b = set(b.keys())
        if keys_a != keys_b:
            raise ValueError(
                f"Dict key mismatch at {path}: only_in_a={sorted(keys_a - keys_b)}, "
                f"only_in_b={sorted(keys_b - keys_a)}"
            )
        max_d = 0.0
        for k in sorted(keys_a):
            d = _max_abs_tree_diff(a[k], b[k], f"{path}.{k}")
            if d > max_d:
                max_d = d
        return max_d
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError(f"List length mismatch at {path}: {len(a)} vs {len(b)}")
        max_d = 0.0
        for idx, (ia, ib) in enumerate(zip(a, b)):
            d = _max_abs_tree_diff(ia, ib, f"{path}[{idx}]")
            if d > max_d:
                max_d = d
        return max_d
    if a != b:
        raise ValueError(f"Value mismatch at {path}: {a!r} vs {b!r}")
    return 0.0


def _assert_no_forbidden_tokens(obj: Any, context: str) -> None:
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    for tok in FORBIDDEN_EXTERNAL_TOKENS:
        if tok in text:
            raise ValueError(f"Forbidden external sequence token {tok!r} found in {context}")


def _mean_or_none(vals: List[Optional[float]]) -> Optional[float]:
    if not vals or any(v is None for v in vals):
        return None
    return _round6(sum(float(v) for v in vals if v is not None) / len(vals))


# ---------------------------------------------------------------------------
# Website scores & BASELINES_LITERATURE.md loading / cross-check
# ---------------------------------------------------------------------------

def load_bop_website_scores(website_dir: str) -> Dict[str, Any]:
    """Load all 21 official BOP website score JSONs under `website_dir`."""
    free6d_bop19: Dict[str, Dict[str, Any]] = {}
    free6d_coco_segm: Dict[str, Dict[str, Any]] = {}
    free6drefine_bop19: Dict[str, Dict[str, Any]] = {}
    files_loaded: List[str] = []

    for ds in DATASETS_7DS:
        sp = split_dashed(ds)
        p_bop = osp.join(website_dir, f"free6d_{ds}-{sp}_scores_bop19.json")
        p_segm = osp.join(website_dir, f"free6d_{ds}-{sp}_scores_bop22_coco_segm.json")
        p_ref = osp.join(website_dir, f"free6drefine_{ds}-{sp}_scores_bop19.json")
        for p in (p_bop, p_segm, p_ref):
            if not osp.isfile(p):
                raise FileNotFoundError(f"Missing official BOP website score file: {p}")
            files_loaded.append(p)
        free6d_bop19[ds] = _load_json(p_bop)
        free6d_coco_segm[ds] = _load_json(p_segm)
        free6drefine_bop19[ds] = _load_json(p_ref)

    return {
        "files_loaded": files_loaded,
        "free6d_bop19": free6d_bop19,
        "free6d_coco_segm": free6d_coco_segm,
        "free6drefine_bop19": free6drefine_bop19,
    }


def _clean_md_cell(cell: str) -> str:
    s = cell.strip()
    if s.startswith("**") and s.endswith("**") and len(s) >= 4:
        s = s[2:-2].strip()
    return s


def _parse_md_num(cell: str) -> Tuple[Optional[float], Optional[str]]:
    s = _clean_md_cell(cell)
    if s in ("--", "-", "N/A"):
        return None, None
    foot = None
    if s.endswith("*"):
        foot = "*"
        s = s[:-1].strip()
    return float(s), foot


def _parse_md_training_free(cell: str) -> Any:
    s = _clean_md_cell(cell)
    if s == "Yes":
        return True
    if s == "No":
        return False
    return s


def _norm_refinement(val: str) -> str:
    return _clean_md_cell(val).replace("$", "").strip()


def parse_baselines_literature_md(md_path: str) -> Dict[str, List[Dict[str, Any]]]:
    """Parse Tables A, B, C from `BASELINES_LITERATURE.md` for optional cross-check."""
    with open(md_path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    sections: Dict[str, List[Dict[str, Any]]] = {"table_a": [], "table_b": [], "table_c": []}
    cur_sec: Optional[str] = None
    headers: List[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## Table A"):
            cur_sec = "table_a"
            headers = []
            continue
        if stripped.startswith("## Table B"):
            cur_sec = "table_b"
            headers = []
            continue
        if stripped.startswith("## Table C"):
            cur_sec = "table_c"
            headers = []
            continue
        if stripped.startswith("## ") and not stripped.startswith("## Table "):
            cur_sec = None
            headers = []
            continue
        if cur_sec is None or not stripped.startswith("|"):
            continue
        parts = [p.strip() for p in stripped.strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", p) for p in parts):
            continue
        if not headers:
            headers = parts
            continue
        if len(parts) != len(headers):
            raise ValueError(
                f"Malformed markdown row in {cur_sec}: expected {len(headers)} columns, got {len(parts)} ({parts!r})"
            )
        row_map = dict(zip(headers, parts))
        ds_vals: Dict[str, Optional[float]] = {}
        for ds in DATASETS_7DS:
            val, ds_foot = _parse_md_num(row_map[DATASET_DISPLAY_NAMES[ds]])
            if ds_foot is not None:
                raise ValueError(
                    f"Unexpected footnote {ds_foot!r} on dataset cell {DATASET_DISPLAY_NAMES[ds]} in {cur_sec}"
                )
            ds_vals[ds] = val
        m5, m5_foot = _parse_md_num(row_map["5-ds Mean"])
        if m5_foot is not None:
            raise ValueError(f"Unexpected footnote {m5_foot!r} on 5-ds Mean in {cur_sec}")
        m7, f7 = _parse_md_num(row_map["7-ds Mean"])
        entry: Dict[str, Any] = {
            "method": _clean_md_cell(row_map["Method"]),
            "datasets_pct": ds_vals,
            "mean_5ds_gt_pct": m5,
            "mean_7ds_reported_pct": m7,
            "mean_7ds_footnote": f7,
            "time_s_per_img": _clean_md_cell(row_map["Time (s/img)"]),
            "source": _clean_md_cell(row_map["Source"]),
        }
        if cur_sec == "table_a":
            entry["modality"] = _clean_md_cell(row_map["Modality"])
            entry["templates"] = _clean_md_cell(row_map["Templates"])
        else:
            ref_col = "Refinement" if "Refinement" in row_map else "Refinement / Depth Use"
            entry["detections"] = _clean_md_cell(row_map["Detections"])
            entry["refinement"] = _clean_md_cell(row_map[ref_col])
            entry["training_free"] = _parse_md_training_free(row_map["Training-free?"])
        sections[cur_sec].append(entry)
    return sections


def _cross_check_against_baselines_md(
    md_path: str,
    table_a: Dict[str, Any],
    table_b: Dict[str, Any],
    table_c: Dict[str, Any],
) -> None:
    parsed = parse_baselines_literature_md(md_path)
    a_rows = [
        r for r in (table_a["rgb_rows"] + table_a["rgbd_reference_rows"])
        if not str(r.get("method_id") or "").startswith("streamsym")
    ]
    b_rows = [
        r for r in table_b["single_view_rows"]
        if not str(r.get("method_id") or "").startswith("streamsym")
    ]
    c_rows = [
        r for r in table_c["single_view_rows"]
        if not str(r.get("method_id") or "").startswith("streamsym")
    ]

    def _row_key(row: Dict[str, Any], is_table_a: bool) -> Tuple[str, ...]:
        if is_table_a:
            return (row["method"], row["templates"], row["source"])
        return (
            row["method"],
            row["detections"],
            _norm_refinement(row["refinement"]),
            row["source"],
        )

    def _check_group(
        parsed_rows: List[Dict[str, Any]],
        our_rows: List[Dict[str, Any]],
        label: str,
        *,
        is_table_a: bool,
    ) -> None:
        if len(parsed_rows) != len(our_rows):
            raise ValueError(
                f"baselines_md row-count mismatch ({label}): "
                f"markdown has {len(parsed_rows)} rows vs expected {len(our_rows)} non-StreamSym rows"
            )
        by_key: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        for r in our_rows:
            key = _row_key(r, is_table_a=is_table_a)
            if key in by_key:
                raise ValueError(f"Duplicate composite key in expected {label} rows: {key}")
            by_key[key] = r

        seen_keys: set[Tuple[str, ...]] = set()
        for pr in parsed_rows:
            pkey = _row_key(pr, is_table_a=is_table_a)
            if pkey in seen_keys:
                raise ValueError(f"baselines_md duplicate row ({label}): {pkey}")
            seen_keys.add(pkey)
            match = by_key.get(pkey)
            if match is None:
                raise ValueError(f"baselines_md cross-check ({label}): missing or unexpected row {pkey}")

            if is_table_a:
                if pr["modality"] != match["modality"]:
                    raise ValueError(
                        f"baselines_md mismatch ({label} / {pkey} / modality): {match['modality']!r} vs {pr['modality']!r}"
                    )
                if pr["templates"] != match["templates"]:
                    raise ValueError(
                        f"baselines_md mismatch ({label} / {pkey} / templates): {match['templates']!r} vs {pr['templates']!r}"
                    )
            else:
                if (
                    type(pr["training_free"]) is not type(match["training_free"])
                    or pr["training_free"] != match["training_free"]
                ):
                    raise ValueError(
                        f"baselines_md mismatch ({label} / {pkey} / training_free): "
                        f"{match['training_free']!r} vs {pr['training_free']!r}"
                    )

            if pr["time_s_per_img"] != match["time_s_per_img"]:
                raise ValueError(
                    f"baselines_md mismatch ({label} / {pkey} / time_s_per_img): "
                    f"{match['time_s_per_img']!r} vs {pr['time_s_per_img']!r}"
                )
            if pr["mean_7ds_footnote"] != match.get("mean_7ds_footnote"):
                raise ValueError(
                    f"baselines_md mismatch ({label} / {pkey} / mean_7ds_footnote): "
                    f"{match.get('mean_7ds_footnote')!r} vs {pr['mean_7ds_footnote']!r}"
                )

            for ds in DATASETS_7DS:
                pv = pr["datasets_pct"][ds]
                ov = match["datasets_pct"][ds]
                if pv is None and ov is None:
                    continue
                if pv is None or ov is None or abs(round(float(ov), 1) - float(pv)) > 1e-12:
                    raise ValueError(
                        f"baselines_md mismatch ({label} / {pkey} / {ds}): {ov} vs {pv}"
                    )
            for mk in ("mean_5ds_gt_pct", "mean_7ds_reported_pct"):
                pv = pr[mk]
                ov = match[mk]
                if pv is None and ov is None:
                    continue
                if pv is None or ov is None or abs(round(float(ov), 1) - float(pv)) > 1e-12:
                    raise ValueError(
                        f"baselines_md mismatch ({label} / {pkey} / {mk}): {ov} vs {pv}"
                    )

        if seen_keys != set(by_key.keys()):
            raise ValueError(
                f"baselines_md key set mismatch ({label}): missing={sorted(set(by_key.keys()) - seen_keys)}"
            )

    _check_group(parsed["table_a"], a_rows, "Table A", is_table_a=True)
    _check_group(parsed["table_b"], b_rows, "Table B", is_table_a=False)
    _check_group(parsed["table_c"], c_rows, "Table C", is_table_a=False)


# ---------------------------------------------------------------------------
# Cross-artifact verification & Free6D 7-ds reconstruction
# ---------------------------------------------------------------------------

def verify_cross_artifact_integrity(
    *,
    raw_m22: Dict[str, Any],
    raw_m23: Dict[str, Any],
    disk_m22: Optional[Dict[str, Any]],
    disk_m23: Optional[Dict[str, Any]],
    web_scores: Dict[str, Any],
    m21: Dict[str, Any],
    m1_m4: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify full completeness, <= 1e-12 parity, and zero external-sequence leakage."""
    if raw_m22.get("complete") is not True:
        raise ValueError(f"raw_m22 is incomplete: missing={raw_m22.get('missing_entries')}")
    if raw_m23.get("complete") is not True:
        raise ValueError(f"raw_m23 is incomplete: missing={raw_m23.get('missing_entries')}")

    raw_vs_m22_diff = 0.0
    if disk_m22 is not None:
        if disk_m22.get("complete") is not True:
            raise ValueError(f"On-disk m2_2_5gt_dual_track.json complete != True: {disk_m22.get('complete')}")
        raw_vs_m22_diff = _max_abs_tree_diff(raw_m22, disk_m22, "m2_2")
        if raw_vs_m22_diff > 1e-12:
            raise ValueError(f"On-disk m2_2 differs from raw disk aggregation: max_abs_diff={raw_vs_m22_diff}")

    raw_vs_m23_diff = 0.0
    if disk_m23 is not None:
        if disk_m23.get("complete") is not True:
            raise ValueError(f"On-disk m2_3_diag_dirdmv_ablations.json complete != True: {disk_m23.get('complete')}")
        raw_vs_m23_diff = _max_abs_tree_diff(raw_m23, disk_m23, "m2_3")
        if raw_vs_m23_diff > 1e-12:
            raise ValueError(f"On-disk m2_3 differs from raw disk aggregation: max_abs_diff={raw_vs_m23_diff}")

    # Website vs local 5-GT parity
    web_max_diff = 0.0
    for ds in DATASETS_5GT:
        for method, web_key in (("free6d", "free6d_bop19"), ("free6drefine", "free6drefine_bop19")):
            loc_bop = raw_m22["results"][method][ds]["bop19"]
            wb = web_scores[web_key][ds]
            pairs = (
                (loc_bop["AR"], wb["bop19_average_recall"]),
                (loc_bop["AR_VSD"], wb["bop19_average_recall_vsd"]),
                (loc_bop["AR_MSSD"], wb["bop19_average_recall_mssd"]),
                (loc_bop["AR_MSPD"], wb["bop19_average_recall_mspd"]),
                (loc_bop["average_time_per_image"], wb["bop19_average_time_per_image"]),
            )
            for la, wa in pairs:
                d = abs(float(la) - float(wa))
                if d > web_max_diff:
                    web_max_diff = d
                if d > 1e-12:
                    raise ValueError(
                        f"BOP website vs local 5-GT mismatch ({method}/{ds}): local={la} vs web={wa} (diff={d})"
                    )

        loc_segm = raw_m22["results"]["free6d"][ds]["coco"]["segm"]
        ws = web_scores["free6d_coco_segm"][ds]
        for k in ("AP", "AP50", "AP75", "AR100", "average_time_per_image"):
            d = abs(float(loc_segm[k]) - float(ws[k]))
            if d > web_max_diff:
                web_max_diff = d
            if d > 1e-12:
                raise ValueError(
                    f"BOP website vs local COCO segm mismatch (free6d/{ds}/{k}): local={loc_segm[k]} vs web={ws[k]}"
                )

    # Shared Stage-1 invariant across all raw_m22 entries (independent of m2_3 overlap or require_m2_intermediates)
    for m, ds_map in raw_m22["results"].items():
        for ds, e22 in ds_map.items():
            if e22["coco"]["shared_from"] is not None:
                if e22["coco"]["segm"] is not None or e22["coco"]["bbox"] is not None:
                    raise ValueError(
                        f"Shared Stage-1 method {m}/{ds} in raw_m22 must have null coco blocks"
                    )

    # Overlapping (method, ds) parity between m2_2 and m2_3
    overlap_max_diff = 0.0
    m23_sections = (
        ("dirdmv_multiview", ("streamsymrgb", "streamsymrgbd"), DIRDMV_DATASETS),
        ("ablations_ycbv_tless", ("free6d", "free6drefine", "streamsymrgb", "streamsymrgbd"), ABLATION_DATASETS),
    )
    for sec_name, methods, dss in m23_sections:
        sec_res = raw_m23[sec_name]["results"]
        for m in methods:
            for ds in dss:
                e22 = raw_m22["results"][m][ds]
                e23 = sec_res[m][ds]
                for k in ("AR", "AR_VSD", "AR_MSSD", "AR_MSPD", "average_time_per_image"):
                    d = abs(float(e22["bop19"][k]) - float(e23["bop19"][k]))
                    if d > overlap_max_diff:
                        overlap_max_diff = d
                    if d > 1e-12:
                        raise ValueError(f"m2_2 vs m2_3 ({sec_name}/{m}/{ds}/bop19.{k}) mismatch: diff={d}")
                if e22["coco"]["shared_from"] != e23["coco"]["shared_from"]:
                    raise ValueError(f"m2_2 vs m2_3 ({sec_name}/{m}/{ds}) coco.shared_from mismatch")
                if e22["coco"]["shared_from"] is None:
                    for block in ("segm", "bbox"):
                        for k in ("AP", "AP50", "AP75", "AR100", "average_time_per_image"):
                            d = abs(float(e22["coco"][block][k]) - float(e23["coco"][block][k]))
                            if d > overlap_max_diff:
                                overlap_max_diff = d
                            if d > 1e-12:
                                raise ValueError(f"m2_2 vs m2_3 ({sec_name}/{m}/{ds}/coco.{block}.{k}) mismatch")
                else:
                    if (
                        e22["coco"]["segm"] is not None
                        or e22["coco"]["bbox"] is not None
                        or e23["coco"]["segm"] is not None
                        or e23["coco"]["bbox"] is not None
                    ):
                        raise ValueError(f"Shared Stage-1 method {m}/{ds} in {sec_name} must have null coco blocks")

    # Forbidden tokens check on all inputs
    _assert_no_forbidden_tokens(raw_m22, "raw_m22")
    _assert_no_forbidden_tokens(raw_m23, "raw_m23")
    _assert_no_forbidden_tokens(web_scores, "web_scores")
    _assert_no_forbidden_tokens(m21, "m2_1")
    if m1_m4 is not None:
        _assert_no_forbidden_tokens(m1_m4, "m1_m4")

    return {
        "bop_website_vs_m2_2_max_abs_diff": web_max_diff,
        "raw_vs_m2_2_disk_max_abs_diff": raw_vs_m22_diff,
        "raw_vs_m2_3_disk_max_abs_diff": raw_vs_m23_diff,
        "m2_2_vs_m2_3_overlap_max_abs_diff": overlap_max_diff,
    }


def _build_free6d_7ds_baseline(
    *,
    raw_m22: Dict[str, Any],
    raw_m23: Dict[str, Any],
    web_scores: Dict[str, Any],
) -> Dict[str, Any]:
    methods_out: Dict[str, Any] = {}
    for method in ("free6d", "free6drefine"):
        web_bop_map = web_scores["free6d_bop19" if method == "free6d" else "free6drefine_bop19"]
        per_ds: Dict[str, Any] = {}
        for ds in DATASETS_7DS:
            if ds in DATASETS_5GT:
                entry = raw_m22["results"][method][ds]
                bop19 = dict(entry["bop19"])
                stats = dict(entry["stats"])
                coco = entry["coco"]
                provenance = "local_bop_eval_and_website_verified"
            else:
                wb = web_bop_map[ds]
                bop19 = {
                    "AR": float(wb["bop19_average_recall"]),
                    "AR_VSD": float(wb["bop19_average_recall_vsd"]),
                    "AR_MSSD": float(wb["bop19_average_recall_mssd"]),
                    "AR_MSPD": float(wb["bop19_average_recall_mspd"]),
                    "average_time_per_image": float(wb["bop19_average_time_per_image"]),
                    "source": wb.get("_source", "BOP website"),
                }
                entry_23 = raw_m23["hb_itodd_diagnostics"]["results"][method][ds]
                stats = dict(entry_23["stats"])
                if method == "free6d":
                    ws = web_scores["free6d_coco_segm"][ds]
                    coco = {
                        "shared_from": None,
                        "segm": {
                            "AP": float(ws["AP"]),
                            "AP50": float(ws["AP50"]),
                            "AP75": float(ws["AP75"]),
                            "AR100": float(ws["AR100"]),
                            "average_time_per_image": float(ws["average_time_per_image"]),
                            "source": ws.get("_source", "BOP website"),
                        },
                        "bbox": None,
                    }
                else:
                    coco = {"shared_from": "free6d", "segm": None, "bbox": None}
                provenance = "bop_website_scores_plus_local_stats"

            per_ds[ds] = {
                "dataset": ds,
                "split": split_dashed(ds),
                "provenance": provenance,
                "bop19": bop19,
                "coco": coco,
                "stats": {
                    "images": stats["images"],
                    "targets": stats["targets"],
                    "instances": stats["instances"],
                    "estimates": stats["estimates"],
                    "fallbacks": stats["fallbacks"],
                    "mean_stage1_time_per_image_s": stats["mean_stage1_time_per_image_s"],
                    "mean_pose_time_per_image_s": stats["mean_pose_time_per_image_s"],
                    "mean_total_time_per_image_s": stats["mean_total_time_per_image_s"],
                    "fps_total": stats["fps_total"],
                },
            }

        def _agg(ds_list: Tuple[str, ...]) -> Dict[str, Any]:
            n = len(ds_list)
            b_mean = {
                "AR": _round6(sum(per_ds[d]["bop19"]["AR"] for d in ds_list) / n),
                "AR_VSD": _round6(sum(per_ds[d]["bop19"]["AR_VSD"] for d in ds_list) / n),
                "AR_MSSD": _round6(sum(per_ds[d]["bop19"]["AR_MSSD"] for d in ds_list) / n),
                "AR_MSPD": _round6(sum(per_ds[d]["bop19"]["AR_MSPD"] for d in ds_list) / n),
                "average_time_per_image": _round6(sum(per_ds[d]["bop19"]["average_time_per_image"] for d in ds_list) / n),
            }
            if method == "free6d":
                segm_ap = _round6(sum(per_ds[d]["coco"]["segm"]["AP"] for d in ds_list) / n)
                segm_t = _round6(sum(per_ds[d]["coco"]["segm"]["average_time_per_image"] for d in ds_list) / n)
                bbox_vals = [per_ds[d]["coco"]["bbox"]["AP"] for d in ds_list if per_ds[d]["coco"]["bbox"] is not None]
                bbox_ap = _round6(sum(bbox_vals) / len(bbox_vals)) if len(bbox_vals) == n else None
                coco_m = {
                    "segm_AP": segm_ap,
                    "segm_average_time_per_image": segm_t,
                    "bbox_AP": bbox_ap,
                }
            else:
                coco_m = {"shared_from": "free6d", "segm_AP": None, "bbox_AP": None}

            s1_m = _round6(sum(per_ds[d]["stats"]["mean_stage1_time_per_image_s"] for d in ds_list) / n)
            pose_m = _round6(sum(per_ds[d]["stats"]["mean_pose_time_per_image_s"] for d in ds_list) / n)
            tot_m = _round6(sum(per_ds[d]["stats"]["mean_total_time_per_image_s"] for d in ds_list) / n)
            valid_fps = [per_ds[d]["stats"]["fps_total"] for d in ds_list if per_ds[d]["stats"]["fps_total"] is not None]
            return {
                "n_datasets": n,
                "bop19": b_mean,
                "coco": coco_m,
                "stats": {
                    "total_images": sum(per_ds[d]["stats"]["images"] for d in ds_list),
                    "total_targets": sum(per_ds[d]["stats"]["targets"] for d in ds_list),
                    "total_instances": sum(per_ds[d]["stats"]["instances"] for d in ds_list),
                    "total_estimates": sum(per_ds[d]["stats"]["estimates"] for d in ds_list),
                    "total_fallbacks": sum(per_ds[d]["stats"]["fallbacks"] for d in ds_list),
                    "mean_stage1_time_per_image_s": s1_m,
                    "mean_pose_time_per_image_s": pose_m,
                    "mean_total_time_per_image_s": tot_m,
                    "fps_from_mean_total_time": _round6(1.0 / tot_m) if tot_m and tot_m > 0 else None,
                    "mean_per_dataset_fps": _round6(sum(valid_fps) / len(valid_fps)) if valid_fps else None,
                },
            }

        methods_out[method] = {
            "bop_method_url": BOP_METHOD_URLS["free6d_1830" if method == "free6d" else "free6drefine_1831"],
            "per_dataset": per_ds,
            "mean_5gt": _agg(DATASETS_5GT),
            "mean_7ds": _agg(DATASETS_7DS),
        }

    return {"methods": methods_out}


def _build_ours_7ds_latency_and_fps(
    *,
    raw_m22: Dict[str, Any],
    raw_m23: Dict[str, Any],
    free6d_7ds: Dict[str, Any],
) -> Dict[str, Any]:
    methods_order = ("free6d", "free6drefine", "streamsymrgb", "streamsymrgbd")
    out_methods: Dict[str, Any] = {}

    for method in methods_order:
        per_ds: Dict[str, Any] = {}
        for ds in DATASETS_7DS:
            if ds in DATASETS_5GT:
                st = raw_m22["results"][method][ds]["stats"]
                bop19_t = raw_m22["results"][method][ds]["bop19"]["average_time_per_image"]
            else:
                st = raw_m23["hb_itodd_diagnostics"]["results"][method][ds]["stats"]
                bop19_t = (
                    free6d_7ds["methods"][method]["per_dataset"][ds]["bop19"]["average_time_per_image"]
                    if method in free6d_7ds["methods"]
                    else None
                )
            per_ds[ds] = {
                "images": st["images"],
                "mean_stage1_time_per_image_s": st["mean_stage1_time_per_image_s"],
                "mean_pose_time_per_image_s": st["mean_pose_time_per_image_s"],
                "mean_total_time_per_image_s": st["mean_total_time_per_image_s"],
                "fps_total": st["fps_total"],
                "bop19_average_time_per_image_s": bop19_t,
            }

        def _agg_lat(ds_list: Tuple[str, ...]) -> Dict[str, Any]:
            n = len(ds_list)
            s1 = _round6(sum(per_ds[d]["mean_stage1_time_per_image_s"] for d in ds_list) / n)
            pose = _round6(sum(per_ds[d]["mean_pose_time_per_image_s"] for d in ds_list) / n)
            tot = _round6(sum(per_ds[d]["mean_total_time_per_image_s"] for d in ds_list) / n)
            valid_fps = [per_ds[d]["fps_total"] for d in ds_list if per_ds[d]["fps_total"] is not None]
            bop19_vals = [per_ds[d]["bop19_average_time_per_image_s"] for d in ds_list]
            bop19_mean = (
                _round6(sum(float(v) for v in bop19_vals if v is not None) / n)
                if all(v is not None for v in bop19_vals)
                else None
            )
            return {
                "n_datasets": n,
                "total_images": sum(per_ds[d]["images"] for d in ds_list),
                "mean_stage1_time_per_image_s": s1,
                "mean_pose_time_per_image_s": pose,
                "mean_total_time_per_image_s": tot,
                "fps_from_mean_total_time": _round6(1.0 / tot) if tot and tot > 0 else None,
                "mean_per_dataset_fps": _round6(sum(valid_fps) / len(valid_fps)) if valid_fps else None,
                "bop19_average_time_per_image_s": bop19_mean,
            }

        out_methods[method] = {
            "per_dataset": per_ds,
            "mean_5gt": _agg_lat(DATASETS_5GT),
            "mean_7ds": _agg_lat(DATASETS_7DS),
        }

    # Add speedups relative to free6drefine local stats
    ref_5 = out_methods["free6drefine"]["mean_5gt"]["mean_total_time_per_image_s"]
    ref_7 = out_methods["free6drefine"]["mean_7ds"]["mean_total_time_per_image_s"]
    ref_s1_5 = out_methods["free6drefine"]["mean_5gt"]["mean_stage1_time_per_image_s"]
    ref_s1_7 = out_methods["free6drefine"]["mean_7ds"]["mean_stage1_time_per_image_s"]
    for m in methods_order:
        m5 = out_methods[m]["mean_5gt"]
        m7 = out_methods[m]["mean_7ds"]
        m5["speedup_total_vs_free6drefine"] = _ratio(ref_5, m5["mean_total_time_per_image_s"])
        m7["speedup_total_vs_free6drefine"] = _ratio(ref_7, m7["mean_total_time_per_image_s"])
        m5["speedup_stage1_vs_free6drefine"] = _ratio(ref_s1_5, m5["mean_stage1_time_per_image_s"])
        m7["speedup_stage1_vs_free6drefine"] = _ratio(ref_s1_7, m7["mean_stage1_time_per_image_s"])

    return {
        "datasets_order": list(DATASETS_7DS),
        "note": (
            "7-ds latency and FPS are computed strictly from full-coverage pose_exps/*_stats.json "
            "(plus bop19.average_time_per_image where available for Free6D). HB and ITODD pose/segm "
            "GT metrics remain null / N/A (no public GT) for StreamSym-6D."
        ),
        "methods": out_methods,
    }


# ---------------------------------------------------------------------------
# Comparative Tables A, B, C
# ---------------------------------------------------------------------------

def _build_table_a(
    *,
    raw_m22: Dict[str, Any],
    free6d_7ds: Dict[str, Any],
    latency_7ds: Dict[str, Any],
) -> Dict[str, Any]:
    f6d = free6d_7ds["methods"]["free6d"]
    f6d_ds_pct = {
        ds: _round6(f6d["per_dataset"][ds]["coco"]["segm"]["AP"] * 100.0)
        for ds in DATASETS_7DS
    }
    f6d_t7 = f6d["mean_7ds"]["coco"]["segm_average_time_per_image"]
    f6d_t5 = f6d["mean_5gt"]["coco"]["segm_average_time_per_image"]
    ours_free6d_row = {
        "method": "Free6D (SAM 2.1 + DINOv3)",
        "method_id": "free6d",
        "is_ours": True,
        "is_multiview": False,
        "track": "rgb",
        "modality": "RGB",
        "templates": "Pyrender",
        "training_free": True,
        "datasets_pct": f6d_ds_pct,
        "mean_5ds_gt_pct": _round6(f6d["mean_5gt"]["coco"]["segm_AP"] * 100.0),
        "mean_7ds_bop_pct": _round6(f6d["mean_7ds"]["coco"]["segm_AP"] * 100.0),
        "mean_7ds_reported_pct": _round6(f6d["mean_7ds"]["coco"]["segm_AP"] * 100.0),
        "mean_7ds_footnote": None,
        "mean_7ds_note": None,
        "time_s_per_img": f"{f6d_t7:.2f} / {f6d_t5:.2f}",
        "time_7ds_s": f6d_t7,
        "time_5ds_s": f6d_t5,
        "source": "BOP #1830",
        "cite_key": "free6d",
    }

    ss_ds_pct: Dict[str, Optional[float]] = {
        ds: (
            _round6(raw_m22["results"]["streamsymrgb"][ds]["coco"]["segm"]["AP"] * 100.0)
            if ds in DATASETS_5GT
            else None
        )
        for ds in DATASETS_7DS
    }
    ss_s1_7 = latency_7ds["methods"]["streamsymrgb"]["mean_7ds"]["mean_stage1_time_per_image_s"]
    ss_s1_5 = latency_7ds["methods"]["streamsymrgb"]["mean_5gt"]["mean_stage1_time_per_image_s"]
    ours_ss_row = {
        "method": "StreamSym-6D (Pure-RGB, Stage-1)",
        "method_id": "streamsymrgb",
        "is_ours": True,
        "is_multiview": False,
        "track": "rgb",
        "modality": "RGB",
        "templates": "Pyrender",
        "training_free": True,
        "datasets_pct": ss_ds_pct,
        "mean_5ds_gt_pct": _round6(raw_m22["means_5gt"]["streamsymrgb"]["coco"]["segm_AP"] * 100.0),
        "mean_7ds_bop_pct": None,
        "mean_7ds_reported_pct": None,
        "mean_7ds_footnote": None,
        "mean_7ds_note": "HB & ITODD have no public GT; 7-ds GT mean is intentionally null.",
        "time_s_per_img": f"{ss_s1_7:.2f} / {ss_s1_5:.2f}",
        "time_7ds_s": ss_s1_7,
        "time_5ds_s": ss_s1_5,
        "source": "Local M2.2 (5-GT) + M2.3 (7-ds runtime)",
        "cite_key": "streamsym6d",
    }

    bbox_rows = []
    for method, label in (
        ("free6d", "Free6D (SAM 2.1 + DINOv3)"),
        ("streamsymrgb", "StreamSym-6D (Pure-RGB, Stage-1)"),
    ):
        bbox_rows.append(
            {
                "method": label,
                "method_id": method,
                "datasets_pct": {
                    ds: _round6(raw_m22["results"][method][ds]["coco"]["bbox"]["AP"] * 100.0)
                    for ds in DATASETS_5GT
                },
                "mean_5ds_gt_pct": _round6(raw_m22["means_5gt"][method]["coco"]["bbox_AP"] * 100.0),
            }
        )

    return {
        "metric": "COCO Segm AP (%)",
        "rgb_rows": [dict(r) for r in LITERATURE_TABLE_A_RGB] + [ours_free6d_row, ours_ss_row],
        "rgbd_reference_rows": [dict(r) for r in LITERATURE_TABLE_A_RGBD_REF],
        "ours_5gt_bbox_summary": {
            "metric": "COCO BBox AP (%)",
            "note": "5-GT datasets only (BOP website scores for Free6D HB/ITODD evaluate 2D segm only).",
            "rows": bbox_rows,
        },
    }


def _build_table_b(
    *,
    raw_m22: Dict[str, Any],
    raw_m23: Dict[str, Any],
    free6d_7ds: Dict[str, Any],
    latency_7ds: Dict[str, Any],
) -> Dict[str, Any]:
    ours_rows: List[Dict[str, Any]] = []
    for method, label, det_label, ref_label, src, cite in (
        ("free6d", "Free6D (coarse, #1830)", "Free6D (Pyrender)", "--", "BOP #1830", "free6d"),
        ("free6drefine", "Free6D (refined, #1831)", "Free6D (Pyrender)", "Free6D (TF)", "BOP #1831", "free6d"),
    ):
        m_data = free6d_7ds["methods"][method]
        t7_web = m_data["mean_7ds"]["bop19"]["average_time_per_image"]
        t5_web = m_data["mean_5gt"]["bop19"]["average_time_per_image"]
        t7_stats = m_data["mean_7ds"]["stats"]["mean_total_time_per_image_s"]
        t5_stats = m_data["mean_5gt"]["stats"]["mean_total_time_per_image_s"]
        ours_rows.append(
            {
                "method": label,
                "method_id": method,
                "is_ours": True,
                "is_multiview": False,
                "track": "rgb",
                "modality": "RGB",
                "detections": det_label,
                "refinement": ref_label,
                "training_free": True,
                "datasets_pct": {
                    ds: _round6(m_data["per_dataset"][ds]["bop19"]["AR"] * 100.0)
                    for ds in DATASETS_7DS
                },
                "mean_5ds_gt_pct": _round6(m_data["mean_5gt"]["bop19"]["AR"] * 100.0),
                "mean_7ds_bop_pct": _round6(m_data["mean_7ds"]["bop19"]["AR"] * 100.0),
                "mean_7ds_reported_pct": _round6(m_data["mean_7ds"]["bop19"]["AR"] * 100.0),
                "mean_7ds_footnote": None,
                "mean_7ds_note": None,
                "time_s_per_img": f"{t7_web:.2f} / {t5_web:.2f}",
                "time_bop19_7ds_s": t7_web,
                "time_bop19_5ds_s": t5_web,
                "time_local_stats_7ds_s": t7_stats,
                "time_local_stats_5ds_s": t5_stats,
                "source": src,
                "cite_key": cite,
            }
        )

    ss_rgb_t5 = raw_m22["means_5gt"]["streamsymrgb"]["stats"]["mean_total_time_per_image_s"]
    ss_rgb_t7 = latency_7ds["methods"]["streamsymrgb"]["mean_7ds"]["mean_total_time_per_image_s"]
    ours_rows.append(
        {
            "method": "StreamSym-6D (Pure-RGB)",
            "method_id": "streamsymrgb",
            "is_ours": True,
            "is_multiview": False,
            "track": "rgb",
            "modality": "RGB",
            "detections": "FastGPUAMG+ToneGate",
            "refinement": "Batched+SymDecoupled",
            "training_free": True,
            "datasets_pct": {
                ds: (
                    _round6(raw_m22["results"]["streamsymrgb"][ds]["bop19"]["AR"] * 100.0)
                    if ds in DATASETS_5GT
                    else None
                )
                for ds in DATASETS_7DS
            },
            "mean_5ds_gt_pct": _round6(raw_m22["means_5gt"]["streamsymrgb"]["bop19"]["AR"] * 100.0),
            "mean_7ds_bop_pct": None,
            "mean_7ds_reported_pct": None,
            "mean_7ds_footnote": None,
            "mean_7ds_note": "HB & ITODD have no public GT; 7-ds GT mean is null (7-ds mean runtime in ours_7ds_latency_and_fps).",
            "time_s_per_img": f"{ss_rgb_t5:.2f} (5-ds) / {ss_rgb_t7:.2f} (7-ds runtime)",
            "time_local_stats_5ds_s": ss_rgb_t5,
            "time_local_stats_7ds_s": ss_rgb_t7,
            "source": "Local M2.2 (dirabcrgb)",
            "cite_key": "streamsym6d",
        }
    )

    lit = [dict(r) for r in LITERATURE_TABLE_B_PURE_RGB]
    # Preserve BASELINES_LITERATURE.md ordering: coarse/TF (indices 0..6) -> Free6D + StreamSym -> Learned 5-hyp (7..13)
    single_view_rows = lit[:7] + ours_rows + lit[7:]

    # Multi-View Pure-RGB section (strictly separated)
    dmv_sec = raw_m23["dirdmv_multiview"]
    mv_rows = []
    for method, label, is_mv in (
        ("streamsymrgb", "StreamSym-6D (Pure-RGB, Single-View ref)", False),
        ("dirdmvrgb", "StreamSym-6D + Dir-D Multi-View (Pure-RGB)", True),
    ):
        m_mean = dmv_sec["means_2ds"][method]
        mv_rows.append(
            {
                "method": label,
                "method_id": method,
                "is_ours": True,
                "is_multiview": is_mv,
                "track": "rgb",
                "datasets_pct": {
                    ds: _round6(dmv_sec["results"][method][ds]["bop19"]["AR"] * 100.0)
                    for ds in DIRDMV_DATASETS
                },
                "mean_2ds_pct": _round6(m_mean["bop19"]["AR"] * 100.0),
                "mean_2ds_vsd_pct": _round6(m_mean["bop19"]["AR_VSD"] * 100.0),
                "mean_2ds_mssd_pct": _round6(m_mean["bop19"]["AR_MSSD"] * 100.0),
                "mean_2ds_mspd_pct": _round6(m_mean["bop19"]["AR_MSPD"] * 100.0),
                "mean_total_time_per_image_s": m_mean["stats"]["mean_total_time_per_image_s"],
                "fps_from_mean_total_time": m_mean["stats"]["fps_from_mean_total_time"],
                "total_mv_fused_count": m_mean["stats"]["total_mv_fused_count"],
                "mean_mv_fused_rate": m_mean["stats"]["mean_mv_fused_rate"],
            }
        )

    return {
        "metric": "BOP19 AR (%)",
        "track": "rgb",
        "single_view_rows": single_view_rows,
        "multiview_section": {
            "is_multiview": True,
            "track": "rgb",
            "datasets": list(DIRDMV_DATASETS),
            "note": dmv_sec["label"],
            "rows": mv_rows,
            "comparison_dirdmvrgb_minus_streamsymrgb": dmv_sec["comparisons"]["dirdmvrgb_minus_streamsymrgb"],
        },
    }


def _build_table_c(
    *,
    raw_m22: Dict[str, Any],
    raw_m23: Dict[str, Any],
    latency_7ds: Dict[str, Any],
) -> Dict[str, Any]:
    ss_rgbd_t5 = raw_m22["means_5gt"]["streamsymrgbd"]["stats"]["mean_total_time_per_image_s"]
    ss_rgbd_t7 = latency_7ds["methods"]["streamsymrgbd"]["mean_7ds"]["mean_total_time_per_image_s"]
    ours_rgbd_row = {
        "method": "StreamSym-6D (RGB-D)",
        "method_id": "streamsymrgbd",
        "is_ours": True,
        "is_multiview": False,
        "track": "rgbd",
        "modality": "RGB-D",
        "detections": "FastGPUAMG+ToneGate",
        "refinement": "MAD Z-Lock + Depth-Sil",
        "training_free": True,
        "datasets_pct": {
            ds: (
                _round6(raw_m22["results"]["streamsymrgbd"][ds]["bop19"]["AR"] * 100.0)
                if ds in DATASETS_5GT
                else None
            )
            for ds in DATASETS_7DS
        },
        "mean_5ds_gt_pct": _round6(raw_m22["means_5gt"]["streamsymrgbd"]["bop19"]["AR"] * 100.0),
        "mean_7ds_bop_pct": None,
        "mean_7ds_reported_pct": None,
        "mean_7ds_footnote": None,
        "mean_7ds_note": "HB & ITODD have no public GT; 7-ds GT mean is null (7-ds mean runtime in ours_7ds_latency_and_fps).",
        "time_s_per_img": f"{ss_rgbd_t5:.2f} (5-ds) / {ss_rgbd_t7:.2f} (7-ds runtime)",
        "time_local_stats_5ds_s": ss_rgbd_t5,
        "time_local_stats_7ds_s": ss_rgbd_t7,
        "source": "Local M2.2 (dirabcrgbd)",
        "cite_key": "streamsym6d",
    }

    single_view_rows = [dict(r) for r in LITERATURE_TABLE_C_RGBD] + [ours_rgbd_row]

    dmv_sec = raw_m23["dirdmv_multiview"]
    mv_rows = []
    for method, label, is_mv in (
        ("streamsymrgbd", "StreamSym-6D (RGB-D, Single-View ref)", False),
        ("dirdmvrgbd", "StreamSym-6D + Dir-D Multi-View (RGB-D)", True),
    ):
        m_mean = dmv_sec["means_2ds"][method]
        mv_rows.append(
            {
                "method": label,
                "method_id": method,
                "is_ours": True,
                "is_multiview": is_mv,
                "track": "rgbd",
                "datasets_pct": {
                    ds: _round6(dmv_sec["results"][method][ds]["bop19"]["AR"] * 100.0)
                    for ds in DIRDMV_DATASETS
                },
                "mean_2ds_pct": _round6(m_mean["bop19"]["AR"] * 100.0),
                "mean_2ds_vsd_pct": _round6(m_mean["bop19"]["AR_VSD"] * 100.0),
                "mean_2ds_mssd_pct": _round6(m_mean["bop19"]["AR_MSSD"] * 100.0),
                "mean_2ds_mspd_pct": _round6(m_mean["bop19"]["AR_MSPD"] * 100.0),
                "mean_total_time_per_image_s": m_mean["stats"]["mean_total_time_per_image_s"],
                "fps_from_mean_total_time": m_mean["stats"]["fps_from_mean_total_time"],
                "total_mv_fused_count": m_mean["stats"]["total_mv_fused_count"],
                "mean_mv_fused_rate": m_mean["stats"]["mean_mv_fused_rate"],
            }
        )

    return {
        "metric": "BOP19 AR (%)",
        "track": "rgbd",
        "single_view_rows": single_view_rows,
        "multiview_section": {
            "is_multiview": True,
            "track": "rgbd",
            "datasets": list(DIRDMV_DATASETS),
            "note": dmv_sec["label"],
            "rows": mv_rows,
            "comparison_dirdmvrgbd_minus_streamsymrgbd": dmv_sec["comparisons"]["dirdmvrgbd_minus_streamsymrgbd"],
        },
    }


# ---------------------------------------------------------------------------
# Master builder
# ---------------------------------------------------------------------------

def build_master_results(
    *,
    bop_root: str = "./datasets/bop23_challenge",
    next_bop23_dir: str = "./outputs/next_bop23",
    m1_m4_dir: str = "./outputs/next_m1_m4",
    website_dir: str = "./docs/bop_website_scores",
    baselines_md: Optional[str] = None,
    require_m1_m4: bool = True,
    require_m2_intermediates: bool = True,
) -> Dict[str, Any]:
    """Aggregate and cross-verify all M1–M2.3 artifacts into the master dict."""
    raw_m22 = aggregate_m2_2(root=bop_root, out_diag_dir=next_bop23_dir, allow_incomplete=False)
    raw_m23 = aggregate_m2_3(root=bop_root, out_diag_dir=next_bop23_dir, allow_incomplete=False)
    web_scores = load_bop_website_scores(website_dir)

    disk_m22_path = osp.join(next_bop23_dir, "m2_2_5gt_dual_track.json")
    disk_m23_path = osp.join(next_bop23_dir, "m2_3_diag_dirdmv_ablations.json")
    m21_path = osp.join(next_bop23_dir, "m2_1_dirabrgb_vs_dirabcrgb_cmp.json")

    disk_m22 = _load_json(disk_m22_path)
    disk_m23 = _load_json(disk_m23_path)
    if require_m2_intermediates and disk_m22 is None:
        raise FileNotFoundError(f"Missing M2.2 summary JSON: {disk_m22_path}")
    if require_m2_intermediates and disk_m23 is None:
        raise FileNotFoundError(f"Missing M2.3 summary JSON: {disk_m23_path}")
    m21 = _load_json(m21_path)
    if m21 is None:
        raise FileNotFoundError(f"Missing M2.1 controlled comparison JSON: {m21_path}")

    m1_m4_files = {
        "bench_direction_ab": osp.join(m1_m4_dir, "bench_direction_ab.json"),
        "bench_direction_c": osp.join(m1_m4_dir, "bench_direction_c.json"),
        "bench_direction_d": osp.join(m1_m4_dir, "bench_direction_d.json"),
        "closed_loop_sim_results": osp.join(m1_m4_dir, "closed_loop_sim_results.json"),
    }
    m1_m4_loaded: Dict[str, Any] = {}
    for k, p in m1_m4_files.items():
        data = _load_json(p)
        if data is None:
            if require_m1_m4:
                raise FileNotFoundError(f"Missing M1/M4 benchmark JSON: {p}")
            m1_m4_loaded[k] = None
        else:
            m1_m4_loaded[k] = data

    parity = verify_cross_artifact_integrity(
        raw_m22=raw_m22,
        raw_m23=raw_m23,
        disk_m22=disk_m22,
        disk_m23=disk_m23,
        web_scores=web_scores,
        m21=m21,
        m1_m4=m1_m4_loaded if any(v is not None for v in m1_m4_loaded.values()) else None,
    )

    denoms_7ds = {ds: load_dataset_denominator(bop_root, ds) for ds in DATASETS_7DS}
    totals = {
        "5gt": {
            k: sum(denoms_7ds[d][k] for d in DATASETS_5GT)
            for k in ("images", "targets", "instances")
        },
        "diag_2": {
            k: sum(denoms_7ds[d][k] for d in DATASETS_DIAG_2)
            for k in ("images", "targets", "instances")
        },
        "7ds": {
            k: sum(denoms_7ds[d][k] for d in DATASETS_7DS)
            for k in ("images", "targets", "instances")
        },
    }

    free6d_7ds = _build_free6d_7ds_baseline(
        raw_m22=raw_m22,
        raw_m23=raw_m23,
        web_scores=web_scores,
    )
    latency_7ds = _build_ours_7ds_latency_and_fps(
        raw_m22=raw_m22,
        raw_m23=raw_m23,
        free6d_7ds=free6d_7ds,
    )

    table_a = _build_table_a(raw_m22=raw_m22, free6d_7ds=free6d_7ds, latency_7ds=latency_7ds)
    table_b = _build_table_b(raw_m22=raw_m22, raw_m23=raw_m23, free6d_7ds=free6d_7ds, latency_7ds=latency_7ds)
    table_c = _build_table_c(raw_m22=raw_m22, raw_m23=raw_m23, latency_7ds=latency_7ds)

    if baselines_md is not None:
        _cross_check_against_baselines_md(baselines_md, table_a, table_b, table_c)

    # Strict no-conflation structural checks before returning
    for r in table_a["rgb_rows"]:
        if r["method_id"] == "streamsymrgb":
            if r["datasets_pct"]["hb"] is not None or r["datasets_pct"]["itodd"] is not None or r["mean_7ds_bop_pct"] is not None:
                raise ValueError("Conflation violation: streamsymrgb Table A must have null hb/itodd/7-ds mean")
    for r in table_a["rgbd_reference_rows"]:
        if r["track"] != "rgbd":
            raise ValueError("Conflation violation: Table A rgbd_reference_rows must have track=='rgbd'")
    for r in table_b["single_view_rows"]:
        if r["track"] != "rgb" or r["is_multiview"]:
            raise ValueError("Conflation violation: Table B single_view_rows must be RGB single-view only")
        if r["method_id"] == "streamsymrgb" and (
            r["datasets_pct"]["hb"] is not None or r["datasets_pct"]["itodd"] is not None or r["mean_7ds_bop_pct"] is not None
        ):
            raise ValueError("Conflation violation: streamsymrgb Table B must have null hb/itodd/7-ds mean")
    for r in table_c["single_view_rows"]:
        if r["track"] != "rgbd" or r["is_multiview"]:
            raise ValueError("Conflation violation: Table C single_view_rows must be RGB-D single-view only")
        if r["method_id"] == "streamsymrgbd" and (
            r["datasets_pct"]["hb"] is not None or r["datasets_pct"]["itodd"] is not None or r["mean_7ds_bop_pct"] is not None
        ):
            raise ValueError("Conflation violation: streamsymrgbd Table C must have null hb/itodd/7-ds mean")
    if not table_b["multiview_section"]["is_multiview"] or not table_c["multiview_section"]["is_multiview"]:
        raise ValueError("Conflation violation: multiview sections must be tagged is_multiview=True")

    report: Dict[str, Any] = {
        "schema_version": "1.0",
        "milestone": "M2.4",
        "complete": True,
        "integrity": {
            "external_continuous_demo_excluded": True,
            "forbidden_tokens_checked": True,
            **parity,
            "baselines_md_cross_checked": baselines_md is not None,
            "datasets_7ds": list(DATASETS_7DS),
            "datasets_5gt": list(DATASETS_5GT),
            "datasets_diag_2": list(DATASETS_DIAG_2),
            "dataset_denominators_7ds": denoms_7ds,
            "totals": totals,
            "provenance_files": {
                "m2_2_5gt_dual_track": disk_m22_path if disk_m22 is not None else None,
                "m2_3_diag_dirdmv_ablations": disk_m23_path if disk_m23 is not None else None,
                "m2_1_controlled_cmp": m21_path,
                "website_scores_count": len(web_scores["files_loaded"]),
                "m1_m4_files": {k: (v if m1_m4_loaded[k] is not None else None) for k, v in m1_m4_files.items()},
            },
        },
        "table_a_2d_segm": table_a,
        "table_b_pure_rgb_pose": table_b,
        "table_c_rgbd_pose": table_c,
        "free6d_7ds_official_baseline": free6d_7ds,
        "ours_5gt_detailed": {
            "datasets_order": raw_m22["datasets_order"],
            "dataset_denominators": raw_m22["dataset_denominators"],
            "means_5gt": raw_m22["means_5gt"],
            "per_dataset": raw_m22["results"],
            "comparisons": raw_m22["comparisons"],
        },
        "ours_7ds_latency_and_fps": latency_7ds,
        "hb_itodd_diagnostics": raw_m23["hb_itodd_diagnostics"],
        "ablations_ycbv_tless": raw_m23["ablations_ycbv_tless"],
        "m2_1_controlled_comparison": {
            "is_strided_subset": True,
            **m21,
        },
        "m1_micro_benchmarks_and_closed_loop": {
            "source_policy": "Loaded strictly from outputs/next_m1_m4/*.json.",
            **m1_m4_loaded,
        },
        "references_and_bibtex": {
            "bop_method_urls": BOP_METHOD_URLS,
            "citation_keys_map": CITATION_KEYS_MAP,
            "new_bibtex_entries": NEW_BIBTEX_ENTRIES,
        },
    }

    _assert_no_forbidden_tokens(report, "master_report")
    return report


# ---------------------------------------------------------------------------
# Pure deterministic Markdown renderer (NO disk reads, NO hardcoded literals)
# ---------------------------------------------------------------------------

def _fmt_pct_cell(val: Optional[float], *, is_ours: bool, is_diag_ds_or_7ds: bool, foot: Optional[str] = None) -> str:
    if val is None:
        if is_ours and is_diag_ds_or_7ds:
            return "N/A (no public GT)"
        return "--"
    s = f"{float(val):.1f}"
    if foot:
        s += foot
    return s


def _fmt_bool_tf(val: Any) -> str:
    if val is True:
        return "Yes"
    if val is False:
        return "No"
    return str(val)


def _fmt_opt(val: Optional[float], fmt: str = ".4f", scale: float = 1.0) -> str:
    if val is None:
        return "--"
    return format(float(val) * scale, fmt)


def render_master_markdown(report: Dict[str, Any]) -> str:
    """
    Pure deterministic Markdown renderer taking ONLY `report`.
    Contains zero disk reads and zero hardcoded empirical numbers.
    """
    integ = report["integrity"]
    ds7: List[str] = list(integ["datasets_7ds"])
    ds5: List[str] = list(integ["datasets_5gt"])
    ds2: List[str] = list(integ["datasets_diag_2"])
    denoms = integ["dataset_denominators_7ds"]
    totals = integ["totals"]

    lines: List[str] = []
    lines.append("# Master Consolidated BOP'23 Benchmark Summary (M2.4)")
    lines.append("")
    lines.append("## 0. Integrity, Parity & Isolation Summary")
    lines.append("")
    lines.append(f"- **Schema / Milestone**: `{report['schema_version']}` / `{report['milestone']}` (`complete={report['complete']}`)")
    lines.append(f"- **External Continuous Video Sequence Excluded**: `{integ['external_continuous_demo_excluded']}` (`forbidden_tokens_checked={integ['forbidden_tokens_checked']}`)")
    lines.append(f"- **BOP Website vs Local 5-GT Max Abs Diff**: `{integ['bop_website_vs_m2_2_max_abs_diff']:.3e}`")
    lines.append(f"- **Raw Disk vs `m2_2_5gt_dual_track.json` Max Abs Diff**: `{integ['raw_vs_m2_2_disk_max_abs_diff']:.3e}`")
    lines.append(f"- **Raw Disk vs `m2_3_diag_dirdmv_ablations.json` Max Abs Diff**: `{integ['raw_vs_m2_3_disk_max_abs_diff']:.3e}`")
    lines.append(f"- **`m2_2` vs `m2_3` Overlapping Entries Max Abs Diff**: `{integ['m2_2_vs_m2_3_overlap_max_abs_diff']:.3e}`")
    lines.append("")
    lines.append("### Dataset Denominators (`test_targets_bop19.json`)")
    lines.append("")
    lines.append("| Dataset | Split | Public Pose GT? | Images | Targets | Instances |")
    lines.append("|---|---|---|---:|---:|---:|")
    for d in ds7:
        dn = denoms[d]
        has_gt = "Yes (5-GT)" if d in ds5 else "No (Diag-only)"
        lines.append(
            f"| {DATASET_DISPLAY_NAMES[d]} (`{d}`) | `{dn['split']}` | {has_gt} | "
            f"{dn['images']} | {dn['targets']} | {dn['instances']} |"
        )
    for grp_key, grp_label in (
        ("5gt", "**5-GT Total**"),
        ("diag_2", "**2-Diag (HB+ITODD) Total**"),
        ("7ds", "**7-Dataset Total**"),
    ):
        t = totals[grp_key]
        lines.append(f"| {grp_label} | -- | -- | {t['images']} | {t['targets']} | {t['instances']} |")
    lines.append("")

    # ---- Table A ----
    ta = report["table_a_2d_segm"]
    lines.append("## 1. Table A: 2D Unseen Object Instance Segmentation (COCO Segm AP, %)")
    lines.append("")
    lines.append("### 1.1 Pure-RGB Methods")
    lines.append("")
    hdr_a = "| Method | Modality | Templates | " + " | ".join(DATASET_DISPLAY_NAMES[d] for d in ds7) + " | 5-ds GT Mean | 7-ds BOP Mean | Time (s/img) | Source |"
    sep_a = "|---|---|---|" + "---:|" * (len(ds7) + 2) + "---|---|"
    lines.append(hdr_a)
    lines.append(sep_a)
    for row in ta["rgb_rows"]:
        ds_cells = [
            _fmt_pct_cell(row["datasets_pct"][d], is_ours=row["is_ours"], is_diag_ds_or_7ds=(d in ds2))
            for d in ds7
        ]
        m5 = _fmt_pct_cell(row["mean_5ds_gt_pct"], is_ours=row["is_ours"], is_diag_ds_or_7ds=False)
        m7 = _fmt_pct_cell(
            row["mean_7ds_reported_pct"],
            is_ours=row["is_ours"],
            is_diag_ds_or_7ds=True,
            foot=row.get("mean_7ds_footnote"),
        )
        mname = f"**{row['method']}**" if row["is_ours"] else row["method"]
        lines.append(
            f"| {mname} | {row['modality']} | {row['templates']} | "
            + " | ".join(ds_cells)
            + f" | {m5} | {m7} | {row['time_s_per_img']} | {row['source']} |"
        )
    lines.append("")
    lines.append("### 1.2 RGB-D Reference Baseline (Not Directly Comparable to Pure-RGB)")
    lines.append("")
    lines.append(hdr_a)
    lines.append(sep_a)
    for row in ta["rgbd_reference_rows"]:
        ds_cells = [_fmt_pct_cell(row["datasets_pct"][d], is_ours=False, is_diag_ds_or_7ds=(d in ds2)) for d in ds7]
        m5 = _fmt_pct_cell(row["mean_5ds_gt_pct"], is_ours=False, is_diag_ds_or_7ds=False)
        m7 = _fmt_pct_cell(row["mean_7ds_reported_pct"], is_ours=False, is_diag_ds_or_7ds=True, foot=row.get("mean_7ds_footnote"))
        lines.append(
            f"| {row['method']} | {row['modality']} | {row['templates']} | "
            + " | ".join(ds_cells)
            + f" | {m5} | {m7} | {row['time_s_per_img']} | {row['source']} |"
        )
    lines.append("")
    bbox_sum = ta["ours_5gt_bbox_summary"]
    lines.append(f"### 1.3 Ours 2D BBox AP (%, 5-GT Only)")
    lines.append("")
    lines.append(f"_{bbox_sum['note']}_")
    lines.append("")
    lines.append("| Method | " + " | ".join(DATASET_DISPLAY_NAMES[d] for d in ds5) + " | 5-ds GT Mean |")
    lines.append("|---|" + "---:|" * (len(ds5) + 1))
    for r in bbox_sum["rows"]:
        cells = [f"{r['datasets_pct'][d]:.2f}" for d in ds5]
        lines.append(f"| {r['method']} | " + " | ".join(cells) + f" | {r['mean_5ds_gt_pct']:.2f} |")
    lines.append("")

    # ---- Helper for Tables B & C ----
    def _render_pose_table(sec: Dict[str, Any], sec_num: str, title: str, depth_col: str, mv_title: str, cmp_key: str) -> None:
        lines.append(f"## {sec_num}. {title}")
        lines.append("")
        lines.append(f"### {sec_num}.1 Single-View Methods")
        lines.append("")
        hdr = (
            f"| Method | Detections | {depth_col} | Training-free? | "
            + " | ".join(DATASET_DISPLAY_NAMES[d] for d in ds7)
            + " | 5-ds GT Mean | 7-ds BOP Mean | Time (s/img) | Source |"
        )
        sep = "|---|---|---|---|" + "---:|" * (len(ds7) + 2) + "---|---|"
        lines.append(hdr)
        lines.append(sep)
        notes: List[str] = []
        for row in sec["single_view_rows"]:
            ds_cells = [
                _fmt_pct_cell(row["datasets_pct"][d], is_ours=row["is_ours"], is_diag_ds_or_7ds=(d in ds2))
                for d in ds7
            ]
            m5 = _fmt_pct_cell(row["mean_5ds_gt_pct"], is_ours=row["is_ours"], is_diag_ds_or_7ds=False)
            m7 = _fmt_pct_cell(
                row["mean_7ds_reported_pct"],
                is_ours=row["is_ours"],
                is_diag_ds_or_7ds=True,
                foot=row.get("mean_7ds_footnote"),
            )
            mname = f"**{row['method']}**" if row["is_ours"] else row["method"]
            lines.append(
                f"| {mname} | {row['detections']} | {row['refinement']} | {_fmt_bool_tf(row['training_free'])} | "
                + " | ".join(ds_cells)
                + f" | {m5} | {m7} | {row['time_s_per_img']} | {row['source']} |"
            )
            if row.get("mean_7ds_note"):
                notes.append(f"- **{row['method']}**: {row['mean_7ds_note']}")
            if row.get("time_bop19_7ds_s") is not None and row.get("time_local_stats_7ds_s") is not None:
                notes.append(
                    f"- **{row['method']} (Timing)**: `7-ds / 5-ds` from BOP19 website JSONs is "
                    f"`{row['time_bop19_7ds_s']:.4f} s / {row['time_bop19_5ds_s']:.4f} s` "
                    f"(vs local `stats.json` `{row['time_local_stats_7ds_s']:.4f} s / {row['time_local_stats_5ds_s']:.4f} s`)."
                )
        if notes:
            lines.append("")
            lines.append("**Table Notes**:")
            lines.extend(notes)
        lines.append("")

        mv = sec["multiview_section"]
        mv_ds = mv["datasets"]
        lines.append(f"### {sec_num}.2 {mv_title} (`is_multiview={mv['is_multiview']}`)")
        lines.append("")
        lines.append(f"_{mv['note']}_")
        lines.append("")
        lines.append(
            "| Method | Multi-View? | "
            + " | ".join(DATASET_DISPLAY_NAMES[d] for d in mv_ds)
            + " | 2-ds Mean AR | VSD | MSSD | MSPD | Time (s/img) | FPS | MV Fused Rate |"
        )
        lines.append("|---|---|" + "---:|" * (len(mv_ds) + 7))
        for r in mv["rows"]:
            ds_cells = [f"{r['datasets_pct'][d]:.2f}" for d in mv_ds]
            mv_rate = _fmt_opt(r["mean_mv_fused_rate"], ".2f", 100.0)
            if mv_rate != "--":
                mv_rate += "%"
            lines.append(
                f"| {r['method']} | {r['is_multiview']} | "
                + " | ".join(ds_cells)
                + f" | {r['mean_2ds_pct']:.2f} | {r['mean_2ds_vsd_pct']:.2f} | {r['mean_2ds_mssd_pct']:.2f} | "
                f"{r['mean_2ds_mspd_pct']:.2f} | {r['mean_total_time_per_image_s']:.4f} | "
                f"{r['fps_from_mean_total_time']:.4f} | {mv_rate} |"
            )
        cmp_block = mv[cmp_key]["mean_2ds"]
        lines.append("")
        lines.append(
            f"- **2-ds Delta (`{mv[cmp_key]['definition']}`)**: "
            f"AR `{cmp_block['bop19']['AR']*100.0:+.2f} pp` "
            f"(VSD `{cmp_block['bop19']['AR_VSD']*100.0:+.2f} pp`, "
            f"MSSD `{cmp_block['bop19']['AR_MSSD']*100.0:+.2f} pp`, "
            f"MSPD `{cmp_block['bop19']['AR_MSPD']*100.0:+.2f} pp`), "
            f"total time `{cmp_block['timings']['mean_total_time_per_image_s']:+.4f} s/img`."
        )
        lines.append("")

    _render_pose_table(
        report["table_b_pure_rgb_pose"],
        "2",
        "Table B: Pure-RGB Track — 6D Pose Estimation (BOP19 AR, %)",
        "Refinement",
        "Multi-View Pure-RGB (`dirdmvrgb`, YCB-V & T-LESS only)",
        "comparison_dirdmvrgb_minus_streamsymrgb",
    )

    _render_pose_table(
        report["table_c_rgbd_pose"],
        "3",
        "Table C: RGB-D Track — 6D Pose Estimation (BOP19 AR, %)",
        "Refinement / Depth Use",
        "Multi-View RGB-D (`dirdmvrgbd`, YCB-V & T-LESS only)",
        "comparison_dirdmvrgbd_minus_streamsymrgbd",
    )

    # ---- Section 4: Detailed 5-GT & Comparisons ----
    d5 = report["ours_5gt_detailed"]
    lines.append("## 4. Detailed Full-Coverage 5-GT Dual-Track Results (`m2_2_5gt_dual_track`)")
    lines.append("")
    lines.append("| Method | Track | AR (%) | VSD (%) | MSSD (%) | MSPD (%) | Eff. Segm AP (%) | Eff. BBox AP (%) | Stage-1 (s) | Pose (s) | Total (s) | FPS (mean-tot) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m, m_data in d5["means_5gt"].items():
        track = "rgb" if m != "streamsymrgbd" else "rgbd"
        b = m_data["bop19"]
        c = m_data["coco"]
        s = m_data["stats"]
        lines.append(
            f"| `{m}` | {track} | {b['AR']*100:.2f} | {b['AR_VSD']*100:.2f} | {b['AR_MSSD']*100:.2f} | {b['AR_MSPD']*100:.2f} | "
            f"{c['effective_segm_AP']*100:.2f} | {c['effective_bbox_AP']*100:.2f} | "
            f"{s['mean_stage1_time_per_image_s']:.4f} | {s['mean_pose_time_per_image_s']:.4f} | "
            f"{s['mean_total_time_per_image_s']:.4f} | {s['fps_from_mean_total_time']:.4f} |"
        )
    lines.append("")
    lines.append("### 4.1 Per-Dataset 5-GT Breakdown")
    lines.append("")
    lines.append("| Dataset | Method | AR (%) | VSD (%) | MSSD (%) | MSPD (%) | Segm AP (%) | Stage-1 (s) | Pose (s) | Total (s) | Coverage |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds in ds5:
        for m in d5["means_5gt"]:
            e = d5["per_dataset"][m][ds]
            b = e["bop19"]
            s = e["stats"]
            segm_str = "--" if e["coco"]["segm"] is None else f"{e['coco']['segm']['AP']*100:.2f}"
            lines.append(
                f"| {DATASET_DISPLAY_NAMES[ds]} | `{m}` | {b['AR']*100:.2f} | {b['AR_VSD']*100:.2f} | "
                f"{b['AR_MSSD']*100:.2f} | {b['AR_MSPD']*100:.2f} | {segm_str} | "
                f"{s['mean_stage1_time_per_image_s']:.4f} | {s['mean_pose_time_per_image_s']:.4f} | "
                f"{s['mean_total_time_per_image_s']:.4f} | {s['estimate_coverage']*100:.2f}% |"
            )
    lines.append("")
    lines.append("### 4.2 Pairwise 5-GT Mean Comparisons")
    lines.append("")
    lines.append("| Comparison | Delta AR (pp) | Delta VSD (pp) | Delta MSSD (pp) | Delta MSPD (pp) | Delta Segm AP (pp) | Delta Total (s/img) | Speedup |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for pair_name, c_data in d5["comparisons"].items():
        md = c_data["mean_5gt"]
        lines.append(
            f"| `{pair_name}` | {md['bop19']['AR']*100:+.2f} | {md['bop19']['AR_VSD']*100:+.2f} | "
            f"{md['bop19']['AR_MSSD']*100:+.2f} | {md['bop19']['AR_MSPD']*100:+.2f} | "
            f"{md['coco']['effective_segm_AP']*100:+.2f} | {md['timings']['mean_total_time_per_image_s']:+.4f} | "
            f"{md['timings']['speedup_total']:.3f}x |"
        )
    lines.append("")

    # ---- Section 5: 7-ds Latency & FPS + Free6D Website vs Local Timing ----
    lat = report["ours_7ds_latency_and_fps"]
    lines.append("## 5. 7-Dataset Runtime, Latency & FPS Summary")
    lines.append("")
    lines.append(f"_{lat['note']}_")
    lines.append("")
    lines.append("| Method | 5-ds Stage-1 (s) | 5-ds Pose (s) | 5-ds Total (s) | 5-ds FPS | 5-ds Speedup vs `free6drefine` | 7-ds Stage-1 (s) | 7-ds Pose (s) | 7-ds Total (s) | 7-ds BOP19 Time (s) | 7-ds FPS | 7-ds Speedup vs `free6drefine` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m, m_data in lat["methods"].items():
        m5 = m_data["mean_5gt"]
        m7 = m_data["mean_7ds"]
        bop_t7 = _fmt_opt(m7["bop19_average_time_per_image_s"], ".4f")
        lines.append(
            f"| `{m}` | {m5['mean_stage1_time_per_image_s']:.4f} | {m5['mean_pose_time_per_image_s']:.4f} | "
            f"{m5['mean_total_time_per_image_s']:.4f} | {m5['fps_from_mean_total_time']:.4f} | {m5['speedup_total_vs_free6drefine']:.3f}x | "
            f"{m7['mean_stage1_time_per_image_s']:.4f} | {m7['mean_pose_time_per_image_s']:.4f} | "
            f"{m7['mean_total_time_per_image_s']:.4f} | {bop_t7} | {m7['fps_from_mean_total_time']:.4f} | "
            f"{m7['speedup_total_vs_free6drefine']:.3f}x |"
        )
    lines.append("")

    # ---- Section 6: HB & ITODD Diagnostics ----
    diag = report["hb_itodd_diagnostics"]
    lines.append("## 6. HB & ITODD Full Inference Diagnostics (No Public Pose GT)")
    lines.append("")
    lines.append("| Dataset | Method | Track | Eff. Stage-1 Recall@0.5 | BG-Slab Raw | BG-Slab FP | High-Glare Recall@0.5 | Est/Inst | Fallbacks | Stage-1 (s) | Pose (s) | Total (s) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds in diag["datasets_order"]:
        for m in diag["methods"]:
            e = diag["results"][m][ds]
            dg = e["diagnostics"]
            st = e["stats"]
            lines.append(
                f"| {DATASET_DISPLAY_NAMES[ds]} | `{m}` | {e['track']} | "
                f"{dg['effective_stage1_recall_at_05']*100:.2f}% | {dg['effective_bg_slab_raw_count']} | "
                f"{dg['effective_bg_slab_fp_count']} | {dg['effective_high_glare_recall_at_05']*100:.2f}% | "
                f"{dg['estimates_over_instances']*100:.2f}% | {dg['fallbacks']} | "
                f"{st['mean_stage1_time_per_image_s']:.4f} | {st['mean_pose_time_per_image_s']:.4f} | "
                f"{st['mean_total_time_per_image_s']:.4f} |"
            )
    lines.append("")
    lines.append("### 6.1 HB + ITODD 2-Dataset Means & FP Reduction")
    lines.append("")
    lines.append("| Method | Mean Stage-1 Recall@0.5 | Total BG-Slab FP | Mean Glare Recall@0.5 | Total Fallbacks | Stage-1 (s) | Total (s) | FPS |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m, m_data in diag["means_2ds"].items():
        dg = m_data["diagnostics"]
        st = m_data["stats"]
        lines.append(
            f"| `{m}` | {dg['effective_stage1_recall_at_05']*100:.2f}% | {dg['total_bg_slab_fp_count']} | "
            f"{dg['effective_high_glare_recall_at_05']*100:.2f}% | {dg['total_fallbacks']} | "
            f"{st['mean_stage1_time_per_image_s']:.4f} | {st['mean_total_time_per_image_s']:.4f} | {st['fps_from_mean_total_time']:.4f} |"
        )
    lines.append("")

    # ---- Section 7: Step-by-Step Ablations (tless & ycbv) ----
    abl = report["ablations_ycbv_tless"]
    lines.append("## 7. Step-by-Step Full-Dataset Ablations (`tless` & `ycbv`)")
    lines.append("")
    lines.append("| Method | Description | T-LESS AR (%) | YCB-V AR (%) | 2-ds Mean AR (%) | VSD (%) | MSSD (%) | MSPD (%) | Stage-1 (s) | Pose (s) | Total (s) | FPS |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in abl["ablation_chain"]:
        m_mean = abl["means_2ds"][m]
        ar_tl = abl["results"][m]["tless"]["bop19"]["AR"] * 100.0
        ar_yc = abl["results"][m]["ycbv"]["bop19"]["AR"] * 100.0
        b = m_mean["bop19"]
        s = m_mean["stats"]
        lbl = abl["methods"][m]["label"]
        lines.append(
            f"| `{m}` | {lbl} | {ar_tl:.2f} | {ar_yc:.2f} | {b['AR']*100:.2f} | "
            f"{b['AR_VSD']*100:.2f} | {b['AR_MSSD']*100:.2f} | {b['AR_MSPD']*100:.2f} | "
            f"{s['mean_stage1_time_per_image_s']:.4f} | {s['mean_pose_time_per_image_s']:.4f} | "
            f"{s['mean_total_time_per_image_s']:.4f} | {s['fps_from_mean_total_time']:.4f} |"
        )
    lines.append("")

    # ---- Section 8: M2.1 Controlled Strided Comparison ----
    m21 = report["m2_1_controlled_comparison"]
    lines.append(f"## 8. M2.1 Controlled `dirabrgb` vs `dirabcrgb` Strided Comparison (`is_strided_subset={m21['is_strided_subset']}`)")
    lines.append("")
    lines.append(f"_{m21['notes']['bop_toolkit_denominator']}_")
    lines.append("")
    lines.append("| Dataset | Stride | Images | Delta Stage-1 Recall@0.5 (pp) | Delta Glare Recall@0.5 (pp) | Delta BG-Slab FP | Delta Quick AR_mean2 (pp) | Delta BOP19 AR (pp) | Delta Total (s/img) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds, ds_data in m21["datasets"].items():
        d_blk = ds_data["delta_dirabcrgb_minus_dirabrgb"]
        n_img = ds_data["dirabrgb"]["counts"]["images"]
        stride = ds_data["expected_image_stride"]
        qe_str = "--" if d_blk.get("quick_eval") is None else f"{d_blk['quick_eval']['AR_mean2']*100:+.2f}"
        bop_str = "--" if d_blk.get("bop_toolkit") is None else f"{d_blk['bop_toolkit']['pose_AR']*100:+.2f}"
        lines.append(
            f"| {DATASET_DISPLAY_NAMES[ds]} | {stride} | {n_img} | "
            f"{d_blk['diag']['stage1_recall_at_05']*100:+.2f} | "
            f"{d_blk['diag']['high_glare_recall_at_05']*100:+.2f} | "
            f"{d_blk['diag']['bg_slab_fp_count']:+d} | "
            f"{qe_str} | {bop_str} | {d_blk['timings_s']['total_per_img']:+.4f} |"
        )
    lines.append("")

    # ---- Section 9: M1 Micro-Benchmarks & Closed-Loop Simulation ----
    m1 = report["m1_micro_benchmarks_and_closed_loop"]
    lines.append("## 9. M1 Micro-Benchmarks & Closed-Loop Simulation (`outputs/next_m1_m4/*.json`)")
    lines.append("")
    ab = m1.get("bench_direction_ab")
    if ab is not None:
        lines.append("### 9.1 Direction A Stage-1 Speed (`exp_a1_stage1_speed`)")
        lines.append("")
        lines.append("| Dataset | Variant | Seg (ms) | Desc (ms) | Total (ms) | FPS | Mean Props | GT Mask Recall@0.5 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for ds, variants in ab["exp_a1_stage1_speed"].items():
            for vname, v in variants.items():
                lines.append(
                    f"| {DATASET_DISPLAY_NAMES.get(ds, ds)} | `{vname}` | {v['seg_ms']:.2f} | {v['desc_ms']:.2f} | "
                    f"{v['total_ms']:.2f} | {v['fps']:.2f} | {v['mean_props']:.1f} | {v['gt_mask_recall_0.5']*100:.2f}% |"
                )
        lines.append("")

        lines.append("### 9.2 Direction A+B Streaming (`exp_a2_streaming_ycbv48`)")
        lines.append("")
        lines.append("| Config | Objs | Keyframe (ms) | Track Total (ms) | Track FPS | Warm Total (ms) | Warm FPS | Mask IoU | AR_mssd | AR_mspd | AR_mean2 | Z Med Err (%) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cname, v in ab["exp_a2_streaming_ycbv48"].items():
            lines.append(
                f"| `{cname}` | {v['n_objects']} | {v['keyframe_pose_ms']:.1f} | {v['track_total_ms']:.2f} | "
                f"{v['track_fps']:.2f} | {v['pure_warm_total_ms']:.2f} | {v['pure_warm_fps']:.2f} | "
                f"{v['mean_mask_iou']:.4f} | {v['AR_mssd']*100:.2f}% | {v['AR_mspd']*100:.2f}% | "
                f"{v['AR_mean2']*100:.2f}% | {v['z_err_abs_med_pct']:.2f}% |"
            )
        lines.append("")

        lines.append("### 9.3 Direction A+B Stage-2 Subset Benchmark (`exp_a3_b1_stage2_bop`)")
        lines.append("")
        lines.append("| Dataset | Variant | Images | Estimates | Pose (ms) | AR_mssd (%) | AR_mspd (%) | AR_mean2 (%) | Recall MSSD@0.1 (%) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for ds, variants in ab["exp_a3_b1_stage2_bop"].items():
            for vname, v in variants.items():
                lines.append(
                    f"| {DATASET_DISPLAY_NAMES.get(ds, ds)} | `{vname}` | {v['n_images']} | {v['n_estimates']} | "
                    f"{v['pose_ms']:.1f} | {v['AR_mssd']*100:.2f} | {v['AR_mspd']*100:.2f} | "
                    f"{v['AR_mean2']*100:.2f} | {v['recall_mssd_0.1']*100:.2f} |"
                )
        lines.append("")

    dc = m1.get("bench_direction_c")
    if dc is not None:
        lines.append("### 9.4 Direction C Specular & ITODD Tone-Gate Micro-Benchmarks (`bench_direction_c.json`)")
        lines.append("")
        c1 = dc["exp_c1_ycbv_specular_group"]
        lines.append(f"- **C1 YCB-V Specular Group** (`n_images={c1['n_images']}`, `onboard_3rig_s={c1['onboard_3rig_s']:.2f}s`):")
        for mname, mv in c1["modes"].items():
            lines.append(
                f"  - `{mname}`: overall AR_mean2 `{mv['AR_mean2']*100:.2f}%`, "
                f"non-metallic AR_mean2 `{mv['non_metallic_1_4_9_14']['AR_mean2']*100:.2f}%`, "
                f"obj17_scissors AR_mssd `{mv['obj17_scissors']['AR_mssd']*100:.2f}%` / AR_mspd `{mv['obj17_scissors']['AR_mspd']*100:.2f}%`"
            )
        c2 = dc["exp_c2_itodd_metallic_stage1"]
        lines.append(
            f"- **C2 ITODD Metallic Stage-1** (`n_images={c2['baseline_raw_itodd']['n_images']}`, `total_gt_masks={c2['baseline_raw_itodd']['total_gt_masks']}`): "
            f"BG-slab FP `{c2['baseline_raw_itodd']['bg_slab_fp_count']} -> {c2['dirC_tone_clahe_gate']['bg_slab_fp_count']}`, "
            f"overall recall@0.5 `{c2['dirC_tone_clahe_gate']['overall_recall_0.5']*100:.2f}%`, "
            f"glare recall@0.5 `{c2['dirC_tone_clahe_gate']['high_glare_recall_0.5']*100:.2f}%`."
        )
        c3 = dc["exp_c3_tless_shape_rerank"]
        lines.append(
            f"- **C3 T-LESS Shape Rerank** (`n_gt={c3['n_gt_instances']}`): "
            f"`cls_only_top1={c3['cls_only_top1']*100:.2f}%`, `default_rerank_top1={c3['default_rerank_top1']*100:.2f}%`, "
            f"`cls_plus_shape_top1={c3['cls_plus_shape_top1']*100:.2f}%` (shape rerank remains disabled by default)."
        )
        lines.append("")

    dd = m1.get("bench_direction_d")
    if dd is not None:
        lines.append("### 9.5 Direction D Uncertainty, NBV & Custom Complex Objects (`bench_direction_d.json`)")
        lines.append("")
        for key in ("exp_d1_d2_tless", "exp_d1_d2_ycbv"):
            sub = dd[key]
            uc = sub["uncertainty_calibration"]
            mv = sub["multiview_nbv_fusion"]
            lines.append(
                f"- **{DATASET_DISPLAY_NAMES.get(sub['dataset'], sub['dataset'])}** (`n={uc['n_instances']}`): "
                f"AUROC `{uc['auroc_failure_mssd0.15']:.4f}`, Spearman `{uc['spearman_u_vs_mssd']:.4f}`, "
                f"NBV AR_mssd `1-view {mv['single_view']['AR_mssd']*100:.2f}% -> 2-view {mv['nbv_2view']['AR_mssd']*100:.2f}% -> 3-view {mv['nbv_3view']['AR_mssd']*100:.2f}%`, "
                f"recovery `{mv['uncertain_failures_recovered_by_nbv']}/{mv['uncertain_failures_seen']} ({mv['recovery_rate']*100:.2f}%)`."
            )
        d3 = dd["exp_d3_custom_complex_and_tolerant"]
        lines.append(f"- **D3 Custom Complex & Tolerant CADs** (`onboard_5obj_s={d3['onboard_5obj_s']:.2f}s`):")
        for oname, ov in d3["objects"].items():
            lines.append(
                f"  - `{oname}`: detected `{ov['detected_views']}/{ov['n_views']}`, "
                f"sym_rot `{ov['sym_rot_med_deg']:.2f} deg`, trans `{ov['trans_err_med_mm']:.2f} mm`, "
                f"z `{ov['z_err_med_mm']:.2f} mm`, e2e `{ov['mean_e2e_ms']:.1f} ms`."
            )
        lines.append("")

    cl = m1.get("closed_loop_sim_results")
    if cl is not None:
        lines.append("### 9.6 Closed-Loop Simulation (`closed_loop_sim_results.json`)")
        lines.append("")
        v1 = cl["video1_ycbv_split_screen"]
        lines.append(
            f"- **Split-Screen Benchmark (`{v1['video_path']}`)**: `{v1['n_frames']}` frames, "
            f"baseline `{v1['baseline_mean_ms']:.1f} ms` (`{v1['baseline_fps']:.2f} FPS`) vs "
            f"StreamSym `{v1['streamsym_track_mean_ms']:.1f} ms` (`{v1['streamsym_track_fps']:.2f} FPS`), "
            f"speedup `{v1['speedup_x']:.1f}x`."
        )
        sc = cl["closed_loop_complex_scenarios"]
        s1 = sc["scenario1_dirA_dynamic_push"]
        s2 = sc["scenario2_dirB_symmetry_flange"]
        s3 = sc["scenario3_dirC_specular_sweep"]
        s4 = sc["scenario4_dirD_active_nbv_tolerant"]
        lines.append(
            f"- **Scenario 1 (`{s1['object']}`)**: open-loop `{s1['open_loop_success_rate']*100:.1f}%` (`{s1['open_loop_pos_err_mm']:.2f} mm`) "
            f"vs closed-loop `{s1['closed_loop_success_rate']*100:.1f}%` (`{s1['closed_loop_pos_err_mm']:.2f} mm`, `{s1['closed_loop_mean_perc_ms']:.1f} ms`)."
        )
        lines.append(
            f"- **Scenario 2 (`{s2['object']}`)**: wrist rotation `{s2['mean_wrist_rot_no_sym_deg']:.1f} -> {s2['mean_wrist_rot_with_sym_deg']:.1f} deg` "
            f"(reduction `{s2['wrist_rot_reduction_deg']:.1f} deg`), precision `{s2['precision_z_le_6mm_rate']*100:.2f}%`."
        )
        lines.append(
            f"- **Scenario 3 (`{s3['object']}`)**: detected `{s3['detected_rate']*100:.1f}%` across `{s3['n_light_angles']}` light angles, "
            f"sym_rot `{s3['sym_rot_med_deg']:.1f} deg`, trans `{s3['trans_err_med_mm']:.2f} mm`."
        )
        lines.append(
            f"- **Scenario 4 (`{s4['object']}`)**: `success={s4['success']}`, pos_err `{s4['pos_err_mm']:.2f} mm`, "
            f"z_err `{s4['z_err_mm']:.2f} mm`, rot_err `{s4['rot_err_deg']:.1f} deg`, perc `{s4['mean_perc_ms']:.1f} ms`."
        )
        lines.append("")

    # ---- Section 10: References & BibTeX ----
    refs = report["references_and_bibtex"]
    lines.append("## 10. Official BOP URLs & New BibTeX Entries")
    lines.append("")
    for k, url in refs["bop_method_urls"].items():
        lines.append(f"- `{k}`: {url}")
    lines.append("")
    lines.append("```bibtex")
    for idx, (_k, bib) in enumerate(refs["new_bibtex_entries"].items()):
        if idx > 0:
            lines.append("")
        lines.append(bib)
    lines.append("```")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Build or verify the consolidated M2.4 master BOP'23 benchmark summary."
    )
    ap.add_argument("--bop_root", default="./datasets/bop23_challenge")
    ap.add_argument("--next_bop23_dir", default="./outputs/next_bop23")
    ap.add_argument("--m1_m4_dir", default="./outputs/next_m1_m4")
    ap.add_argument("--website_dir", default="./docs/bop_website_scores")
    ap.add_argument("--baselines_md", default=None, help="Optional path to BASELINES_LITERATURE.md for cross-check.")
    ap.add_argument("--out_json", default="./outputs/next_bop23/master_bop23_results.json")
    ap.add_argument("--out_md", default="./outputs/next_bop23/master_bop23_results.md")
    ap.add_argument(
        "--no-require-m1-m4",
        action="store_true",
        help="Allow missing M1/M4 benchmark JSONs (useful in isolated BOP-only tests).",
    )
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="Recompute report and verify on-disk JSON and Markdown match with zero drift.",
    )
    args = ap.parse_args(argv)

    report = build_master_results(
        bop_root=args.bop_root,
        next_bop23_dir=args.next_bop23_dir,
        m1_m4_dir=args.m1_m4_dir,
        website_dir=args.website_dir,
        baselines_md=args.baselines_md,
        require_m1_m4=not args.no_require_m1_m4,
    )
    md_text = render_master_markdown(report)
    _assert_no_forbidden_tokens(md_text, "rendered_markdown")

    if args.check_only:
        if not osp.isfile(args.out_json):
            raise FileNotFoundError(f"--check-only missing JSON: {args.out_json}")
        if not osp.isfile(args.out_md):
            raise FileNotFoundError(f"--check-only missing Markdown: {args.out_md}")
        with open(args.out_json, "r", encoding="utf-8") as f:
            on_disk_json = json.load(f)
        with open(args.out_md, "r", encoding="utf-8") as f:
            on_disk_md = f.read()

        if not isinstance(on_disk_json.get("integrity", {}).get("baselines_md_cross_checked"), bool):
            raise ValueError("--check-only invalid on-disk integrity.baselines_md_cross_checked")
        report_for_diff = dict(report)
        report_for_diff["integrity"] = dict(report["integrity"])
        report_for_diff["integrity"]["baselines_md_cross_checked"] = on_disk_json["integrity"]["baselines_md_cross_checked"]
        diff = _max_abs_tree_diff(on_disk_json, report_for_diff, "on_disk_vs_recomputed")
        if diff > 1e-12:
            raise ValueError(f"--check-only JSON drift detected: max_abs_diff={diff}")
        re_rendered = render_master_markdown(on_disk_json)
        if re_rendered != on_disk_md:
            raise ValueError("--check-only Markdown drift detected: render_master_markdown(on_disk_json) != on_disk_md")
        _assert_no_forbidden_tokens(on_disk_json, "on_disk_json")
        _assert_no_forbidden_tokens(on_disk_md, "on_disk_md")
        print(
            f"CHECK-ONLY PASSED: {args.out_json} and {args.out_md} match recomputed report "
            f"(max_abs_diff={diff:.3e}, bytes={len(on_disk_md.encode('utf-8'))})."
        )
        return

    os.makedirs(osp.dirname(osp.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    os.makedirs(osp.dirname(osp.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(
        f"Wrote {args.out_json} and {args.out_md} "
        f"(complete={report['complete']}, web_diff={report['integrity']['bop_website_vs_m2_2_max_abs_diff']:.3e})"
    )


if __name__ == "__main__":
    main()
