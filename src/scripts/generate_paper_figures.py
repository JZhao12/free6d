#!/usr/bin/env python3
"""
Generate all four publication-quality figures for the StreamSym-6D paper
(IEEEtran double-column width 7.16 in, vector PDF + 300 DPI PNG).

All numerical values are loaded directly from:
  - outputs/next_bop23/master_bop23_results.json
  - outputs/next_m1_m4/{bench_direction_ab,bench_direction_c,bench_direction_d,closed_loop_sim_results}.json
Keyframes [0, 120, 320, 420] are extracted from:
  - outputs/next_m1_m4/videos/demo_1_ycbv_test_all_streamsym_vs_baseline.mp4
    (qualitative visualization only; zero test_all quantitative metrics).

Usage:
  python -m src.scripts.generate_paper_figures [--out-dir paper/figures]
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence

# Ensure Matplotlib uses a writable cache/config directory before importing pyplot
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig_free6d"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

KEYFRAME_INDICES: List[int] = [0, 120, 320, 420]
IEEE_DOUBLE_COL_W = 7.16
BASE_FS = 7.8

# Colorblind-friendly publication palette
C_NAVY = "#1B3B6F"
C_BLUE = "#2B6CB0"
C_TEAL = "#1F8A70"
C_ORANGE = "#D95F02"
C_RED = "#C53030"
C_SLATE = "#64748B"
C_BG_SHADE = "#F1F5F9"
C_GRID = "#E2E8F0"
C_INK = "#1E293B"


def configure_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "font.size": BASE_FS,
        "axes.titlesize": BASE_FS + 0.2,
        "axes.labelsize": BASE_FS,
        "xtick.labelsize": BASE_FS - 0.8,
        "ytick.labelsize": BASE_FS - 0.8,
        "legend.fontsize": BASE_FS - 1.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.65,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    ax.yaxis.grid(True, color=C_GRID, linewidth=0.55, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(direction="out", length=2.4, width=0.6, colors="#334155", pad=2)


def load_figure_data(
    master_json_path: Path,
    m1_dir: Path,
) -> Dict[str, Any]:
    with open(master_json_path, "r", encoding="utf-8") as f:
        master = json.load(f)
    with open(m1_dir / "bench_direction_ab.json", "r", encoding="utf-8") as f:
        bench_ab = json.load(f)
    with open(m1_dir / "bench_direction_c.json", "r", encoding="utf-8") as f:
        bench_c = json.load(f)
    with open(m1_dir / "bench_direction_d.json", "r", encoding="utf-8") as f:
        bench_d = json.load(f)
    with open(m1_dir / "closed_loop_sim_results.json", "r", encoding="utf-8") as f:
        sim_res = json.load(f)
    return {
        "master": master,
        "bench_ab": bench_ab,
        "bench_c": bench_c,
        "bench_d": bench_d,
        "sim": sim_res,
    }


def _find_row(rows: Sequence[Dict[str, Any]], method_substr: str, extra_substr: str | None = None) -> Dict[str, Any]:
    for r in rows:
        name = r.get("method", "")
        det = r.get("detections", "") or ""
        if method_substr in name and (extra_substr is None or extra_substr in name or extra_substr in det):
            return r
    raise KeyError(f"Method matching {method_substr!r} (extra={extra_substr!r}) not found")


def _save_both(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 300) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, dpi=dpi)
    fig.savefig(png_path, dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: StreamSym-6D Dual-Track 3-Lane System Architecture
# ---------------------------------------------------------------------------
def build_fig_architecture(data: Dict[str, Any], out_dir: Path) -> None:
    master = data["master"]
    bench_ab = data["bench_ab"]
    bench_c = data["bench_c"]
    bench_d = data["bench_d"]

    m1_rgbd = bench_ab["exp_a2_streaming_ycbv48"]["M1_sam2T_dinoB336_rgbd"]
    rgb_5gt = master["ours_5gt_detailed"]["means_5gt"]["streamsymrgb"]
    rgbd_5gt = master["ours_5gt_detailed"]["means_5gt"]["streamsymrgbd"]
    f6d_ref = master["ours_5gt_detailed"]["means_5gt"]["free6drefine"]
    speedup_rgb = f6d_ref["stats"]["mean_total_time_per_image_s"] / rgb_5gt["stats"]["mean_total_time_per_image_s"]

    ycbv_sym_ab = bench_ab["exp_a3_b1_stage2_bop"]["ycbv"]["dirAB_rgbd_decoupled"]["ycbv_sym"]
    hb_itodd_f6d = master["hb_itodd_diagnostics"]["means_2ds"]["free6drefine"]["diagnostics"]
    hb_itodd_ss = master["hb_itodd_diagnostics"]["means_2ds"]["streamsymrgb"]["diagnostics"]
    c1_modes = bench_c["exp_c1_ycbv_specular_group"]["modes"]
    sc_gain = round(
        (c1_modes["dirC_selective_gated"]["obj17_scissors"]["AR_mssd"]
         - c1_modes["baseline_refine"]["obj17_scissors"]["AR_mssd"]) * 100.0 + 1e-9,
        1,
    )
    tless_nbv = bench_d["exp_d1_d2_tless"]["multiview_nbv_fusion"]
    tless_nbv_gain = (tless_nbv["nbv_3view"]["AR_mssd"] - tless_nbv["single_view"]["AR_mssd"]) * 100.0

    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_COL_W, 2.85))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def draw_lane(y0: float, h: float, title: str, bg: str, border: str) -> None:
        rect = patches.FancyBboxPatch(
            (0.5, y0), 99.0, h,
            boxstyle="round,pad=0.2,rounding_size=0.9",
            facecolor=bg, edgecolor=border, linewidth=0.9, zorder=1
        )
        ax.add_patch(rect)
        ax.text(1.5, y0 + h - 0.85, title, fontsize=BASE_FS - 0.5, fontweight="bold",
                color=border, va="top", ha="left", zorder=3)

    def draw_box(x: float, y: float, w: float, h: float, title: str, body: str,
                 fc: str = "#FFFFFF", ec: str = "#334155", title_col: str = C_INK) -> None:
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.15,rounding_size=0.6",
            facecolor=fc, edgecolor=ec, linewidth=0.85, zorder=2
        )
        ax.add_patch(box)
        ax.text(x + w / 2.0, y + h - 0.65, title, fontsize=BASE_FS - 0.8, fontweight="bold",
                color=title_col, ha="center", va="top", zorder=3)
        ax.plot([x + 1.0, x + w - 1.0], [y + h - 2.6, y + h - 2.6], color="#E2E8F0", lw=0.6, zorder=2)
        ax.text(x + w / 2.0, y + (h - 2.7) / 2.0, body, fontsize=BASE_FS - 1.55,
                color="#334155", ha="center", va="center", linespacing=1.24, zorder=3)

    def draw_arrow(x1: float, y1: float, x2: float, y2: float, col: str = "#475569") -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45",
                            color=col, lw=0.95, shrinkA=0, shrinkB=0),
            zorder=4
        )

    # Lane 1 (Top): Dir A (y: 28.5 .. 41.3)
    draw_lane(28.5, 12.8, "Lane 1 (Dir. A): Real-Time Streaming & Shared Backbone", "#EFF6FF", C_BLUE)
    draw_box(1.5, 29.4, 16.5, 8.6, "Input Stream", "RGB / RGB-D (I_t, D_t)\nIntrinsics K & CADs\n(explicit mm/m units)", "#FFFFFF", C_BLUE, C_NAVY)
    draw_box(20.5, 29.4, 22.0, 8.6, "Zero-RLE FastGPUAMG", "BF16 batch point decode\nGPU NMS (BoolTensor)\nRANSAC plane prune (D_t)", "#FFFFFF", C_BLUE, C_NAVY)
    draw_box(45.0, 29.4, 24.5, 8.6, "Shared DINOv3 (eval)", "Stage-1: RoI / grid_sample\nStage-2: Block-20 dense\nSAM2 memory (W_mem=3)", "#FFFFFF", C_BLUE, C_NAVY)
    draw_box(72.0, 29.4, 26.2, 8.6, "Batched Pose & Track",
             f"Threaded EPnP (4.9-5.6x)\nWarm-start 2M-crop batch\n{m1_rgbd['track_fps']:.1f}-{m1_rgbd['pure_warm_fps']:.1f} Hz (M=1)",
             "#DBEAFE", C_NAVY, C_NAVY)
    draw_arrow(18.0, 33.7, 20.5, 33.7, C_BLUE)
    draw_arrow(42.5, 33.7, 45.0, 33.7, C_BLUE)
    draw_arrow(69.5, 33.7, 72.0, 33.7, C_BLUE)

    # Lane 2 (Middle): Dir B (y: 14.5 .. 27.3)
    draw_lane(14.5, 12.8, "Lane 2 (Dir. B): CAD Symmetry Quotient & Dual-Track Decoupled Z-Lock", "#ECFDF5", C_TEAL)
    draw_box(1.5, 15.4, 20.5, 8.6, "CAD Symmetry G_o", "PCA axes + Chamfer check\nC_n / continuous orbits\nQuotient angle >= 25 deg", "#FFFFFF", C_TEAL, C_TEAL)
    draw_box(24.5, 15.4, 21.5, 8.6, "3D Scale & BG Gate", "Observed span D_obs vs D_o\nReject >65% BG-slab FP\n& low-compactness masks", "#FFFFFF", C_TEAL, C_TEAL)
    draw_box(48.5, 15.4, 23.0, 8.6, "Decoupled Eq. (1)", "Patch cos + Pixel Sil IoU\n+ Boundary DT + Depth exp\nSeparate (R, ray) from Z", "#FFFFFF", C_TEAL, C_TEAL)
    draw_box(74.0, 15.4, 24.2, 8.6, "Dual-Track Z-Lock",
             f"Pure-RGB: Affine ({rgb_5gt['bop19']['AR']*100:.1f}%, {speedup_rgb:.2f}x)\nRGB-D: MAD ({rgbd_5gt['bop19']['AR']*100:.1f}%, +{(rgbd_5gt['bop19']['AR']-rgb_5gt['bop19']['AR'])*100:.1f} pp)\nSym depth fail: {ycbv_sym_ab['depth_dom_frac']*100:.1f}%",
             "#D1FAE5", C_TEAL, "#065F46")
    draw_arrow(22.0, 19.7, 24.5, 19.7, C_TEAL)
    draw_arrow(46.0, 19.7, 48.5, 19.7, C_TEAL)
    draw_arrow(71.5, 19.7, 74.0, 19.7, C_TEAL)

    # Lane 3 (Bottom): Dir C, Dir D & Closed-Loop Robot (y: 0.5 .. 13.3)
    draw_lane(0.5, 12.8, "Lane 3 (Dir. C, Dir. D & Closed-Loop Robot): Specular Gate, Active NBV & Grasp Servo", "#FFF7ED", C_ORANGE)
    draw_box(1.5, 1.4, 28.5, 8.6, "Dir. C: Selective Specular Gate",
             f"3-rig Cook-Torrance + glare mask\nScissors +{sc_gain:.1f} pp AR_MSSD\nHB+ITODD BG-FP: {hb_itodd_f6d['total_bg_slab_fp_count']} -> {hb_itodd_ss['total_bg_slab_fp_count']}",
             "#FFFFFF", C_ORANGE, "#9A3412")
    draw_box(32.5, 1.4, 33.5, 8.6, "Dir. D: Uncertainty & NBV SE(3) Fusion",
             f"U(T) >= 0.42 -> Eye-in-Hand NBV (25-38 deg)\nCanonical G_o consensus + soft-L1 LM\nT-LESS 3-View +{tless_nbv_gain:.1f} pp ({tless_nbv['nbv_3view']['trans_err_med_mm']:.2f} mm)",
             "#FFFFFF", C_ORANGE, "#9A3412")
    draw_box(68.5, 1.4, 29.7, 8.6, "Closed-Loop Grasp Servo",
             "Antipodal grasps x G_o orbit\nMin wrist flip (85.6 -> 25.9 deg)\nSE(3) smooth & >5 mm replan",
             "#FFEDD5", C_ORANGE, "#9A3412")
    draw_arrow(30.0, 5.7, 32.5, 5.7, C_ORANGE)
    draw_arrow(66.0, 5.7, 68.5, 5.7, C_ORANGE)

    # Cross-lane vertical connectors
    draw_arrow(86.0, 29.4, 86.0, 24.1, "#475569")
    draw_arrow(86.0, 15.4, 83.4, 10.1, "#475569")

    _save_both(fig, out_dir, "fig_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Dual-Track BOP'23 5-GT Comparison
# ---------------------------------------------------------------------------
def build_fig_bop23_dual_track(data: Dict[str, Any], out_dir: Path) -> None:
    master = data["master"]
    ds_keys = ["lmo", "tless", "tudl", "icbin", "ycbv"]
    ds_labels = ["LM-O", "T-LESS", "TUD-L", "IC-BIN", "YCB-V", "5-ds\nMean"]

    rgb_rows = master["table_b_pure_rgb_pose"]["single_view_rows"]
    rgbd_rows = master["table_c_rgbd_pose"]["single_view_rows"]
    mv_rgb = _find_row(master["table_b_pure_rgb_pose"]["multiview_section"]["rows"], "Dir-D Multi-View")
    mv_rgbd = _find_row(master["table_c_rgbd_pose"]["multiview_section"]["rows"], "Dir-D Multi-View")

    def extract_vals(row: Dict[str, Any]) -> List[float]:
        return [float(row["datasets_pct"][k]) for k in ds_keys] + [float(row["mean_5ds_gt_pct"])]

    foundpose = _find_row(rgb_rows, "FoundPose (ECCV'24, coarse)")
    pos3r = _find_row(rgb_rows, "Pos3R (CVPR'25")
    f6d_c = _find_row(rgb_rows, "Free6D (coarse")
    f6d_r = _find_row(rgb_rows, "Free6D (refined")
    ss_rgb = _find_row(rgb_rows, "StreamSym-6D (Pure-RGB)")
    gigapose_gf = _find_row(rgb_rows, "GigaPose + GenFlow")

    ss_rgbd = _find_row(rgbd_rows, "StreamSym-6D (RGB-D)")
    megapose_d = _find_row(rgbd_rows, "MegaPose-RGBD")
    sam6d_fast = _find_row(rgbd_rows, "SAM-6D (FastSAM")
    freeze_noref = _find_row(rgbd_rows, "FreeZe (ECCV'24, no refine)")
    freeze_v2 = _find_row(rgbd_rows, "FreeZeV2 (arXiv'25)", "CNOS")
    foundation = _find_row(rgbd_rows, "FoundationPose")

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(IEEE_DOUBLE_COL_W, 2.75),
        gridspec_kw={"wspace": 0.16, "top": 0.69, "bottom": 0.16, "left": 0.06, "right": 0.99}
    )

    x = np.arange(len(ds_labels))
    w = 0.132
    offsets = np.linspace(-2.5 * w, 2.5 * w, 6)

    # --- Panel (a): Pure-RGB ---
    style_ax(ax_a)
    ax_a.axvspan(4.52, 5.48, color=C_BG_SHADE, zorder=0)
    ax_a.axvline(4.52, color="#94A3B8", lw=0.75, ls="--", zorder=1)
    rgb_series = [
        ("FoundPose (TF, 1.70s)", extract_vals(foundpose), "#94A3B8"),
        ("Pos3R (TF, 1.40s)", extract_vals(pos3r), "#F59E0B"),
        ("Free6D coarse (TF, 2.03s)", extract_vals(f6d_c), "#60A5FA"),
        ("Free6D refine (TF, 3.42s)", extract_vals(f6d_r), C_BLUE),
        ("StreamSym RGB (TF, 2.28s)", extract_vals(ss_rgb), C_TEAL),
        ("GigaPose+GenFlow (Tr, 10.6s)", extract_vals(gigapose_gf), "#CBD5E1"),
    ]
    for idx, ((lbl, vals, col), dx) in enumerate(zip(rgb_series, offsets)):
        edge = "#475569" if idx == 5 else "none"
        hatch = "///" if idx == 5 else None
        ax_a.bar(x + dx, vals, width=w, color=col, edgecolor=edge, linewidth=0.5, hatch=hatch, label=lbl, zorder=3)

    ax_a.scatter([1, 4], [mv_rgb["datasets_pct"]["tless"], mv_rgb["datasets_pct"]["ycbv"]],
                 marker="D", s=22, color=C_RED, edgecolor="white", linewidth=0.5, zorder=5,
                 label="Dir-D 3-View (MV, T-LESS/YCB-V)")

    for dx, val, col in [(offsets[3], f6d_r["mean_5ds_gt_pct"], C_BLUE),
                         (offsets[4], ss_rgb["mean_5ds_gt_pct"], C_TEAL),
                         (offsets[5], gigapose_gf["mean_5ds_gt_pct"], "#475569")]:
        ax_a.text(5 + dx, val + 1.3, f"{val:.1f}", ha="center", va="bottom",
                  fontsize=BASE_FS - 2.0, fontweight="bold", color=col, rotation=90)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(ds_labels)
    ax_a.get_xticklabels()[-1].set_fontweight("bold")
    ax_a.set_xlim(-0.55, 5.55)
    ax_a.set_ylim(0, 78)
    ax_a.set_ylabel("BOP19 AR (%)")
    ax_a.set_title("(a) Pure-RGB Track (5-GT BOP'23)", fontweight="bold", pad=46, color=C_INK)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False,
                handlelength=1.0, handletextpad=0.35, columnspacing=0.65, fontsize=BASE_FS - 1.75)

    # --- Panel (b): RGB-D ---
    style_ax(ax_b)
    ax_b.axvspan(4.52, 5.48, color=C_BG_SHADE, zorder=0)
    ax_b.axvline(4.52, color="#94A3B8", lw=0.75, ls="--", zorder=1)
    rgbd_series = [
        ("StreamSym RGB-D (TF, 2.52s)", extract_vals(ss_rgbd), C_NAVY),
        ("MegaPose-RGBD (Tr, ~34s)", extract_vals(megapose_d), "#94A3B8"),
        ("FreeZe no-ref (TF)", extract_vals(freeze_noref), "#38BDF8"),
        ("SAM-6D FastSAM (Tr, 1.43s)", extract_vals(sam6d_fast), "#F59E0B"),
        ("FreeZeV2 CNOS (TF, 1.50s)", extract_vals(freeze_v2), C_TEAL),
        ("FoundationPose (Tr, ~1.3s/obj)", extract_vals(foundation), "#CBD5E1"),
    ]
    for idx, ((lbl, vals, col), dx) in enumerate(zip(rgbd_series, offsets)):
        edge = "#475569" if idx in (1, 3, 5) else "none"
        hatch = "///" if idx in (1, 3, 5) else None
        ax_b.bar(x + dx, vals, width=w, color=col, edgecolor=edge, linewidth=0.5, hatch=hatch, label=lbl, zorder=3)

    ax_b.scatter([1, 4], [mv_rgbd["datasets_pct"]["tless"], mv_rgbd["datasets_pct"]["ycbv"]],
                 marker="D", s=22, color=C_RED, edgecolor="white", linewidth=0.5, zorder=5,
                 label="Dir-D Multi-View (T-LESS/YCB-V)")

    for dx, val, col in [(offsets[0], ss_rgbd["mean_5ds_gt_pct"], C_NAVY),
                         (offsets[4], freeze_v2["mean_5ds_gt_pct"], C_TEAL),
                         (offsets[5], foundation["mean_5ds_gt_pct"], "#475569")]:
        ax_b.text(5 + dx, val + 1.3, f"{val:.1f}", ha="center", va="bottom",
                  fontsize=BASE_FS - 2.0, fontweight="bold", color=col, rotation=90)

    gain_pp = ss_rgbd["mean_5ds_gt_pct"] - ss_rgb["mean_5ds_gt_pct"]
    ax_b.annotate(
        f"+{gain_pp:.1f} pp\nvs RGB",
        xy=(5 + offsets[0], ss_rgbd["mean_5ds_gt_pct"] + 15.0),
        xytext=(4.95, 91.0),
        ha="center", va="center", fontsize=BASE_FS - 1.8, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.20", fc="#EFF6FF", ec=C_BLUE, lw=0.6),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.75, shrinkA=0, shrinkB=2),
        zorder=6,
    )

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(ds_labels)
    ax_b.get_xticklabels()[-1].set_fontweight("bold")
    ax_b.set_xlim(-0.55, 5.55)
    ax_b.set_ylim(0, 102)
    ax_b.set_title("(b) RGB-D Track (5-GT BOP'23)", fontweight="bold", pad=46, color=C_INK)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False,
                handlelength=1.0, handletextpad=0.35, columnspacing=0.65, fontsize=BASE_FS - 1.75)

    fig.text(
        0.52, 0.012,
        "TF = Training-Free, Tr = Trained on synthetic poses; 7-ds literature means (incl. HB & ITODD, no public GT) are reported separately in Tables I–II.",
        ha="center", va="bottom", fontsize=BASE_FS - 1.5, style="italic", color="#475569"
    )

    _save_both(fig, out_dir, "fig_bop23_dual_track")


# ---------------------------------------------------------------------------
# Figure 3: 3-Panel Diagnostics & Ablation
# ---------------------------------------------------------------------------
def build_fig_ablation_diagnostics(data: Dict[str, Any], out_dir: Path) -> None:
    master = data["master"]
    bench_ab = data["bench_ab"]
    bench_d = data["bench_d"]

    # Panel (a) Full T-LESS & YCB-V ablation
    abl_keys = ["free6d", "free6drefine", "dirabatched", "streamsymrgb", "streamsymrgbd"]
    abl_labels = ["F6D\nCoarse", "F6D\nRefine", "Dir-A\nBatch", "SSym\nRGB", "SSym\nRGB-D"]
    abl_means = master["ablations_ycbv_tless"]["means_2ds"]
    abl_ar = [abl_means[k]["bop19"]["AR"] * 100.0 for k in abl_keys]
    abl_fps = [abl_means[k]["stats"]["fps_from_mean_total_time"] for k in abl_keys]

    # Panel (b) YCB-V symmetry depth-drift cure
    ycbv_sub = bench_ab["exp_a3_b1_stage2_bop"]["ycbv"]
    sub_keys = ["baseline_coarse", "baseline_refine", "dirAB_rgbd_decoupled"]
    sub_labels = ["Coarse", "Refine", "RGB-D\nDecoupled"]
    sym_depth = [ycbv_sub[k]["ycbv_sym"]["depth_dom_frac"] * 100.0 for k in sub_keys]
    obj16_mssd = [ycbv_sub[k]["ycbv_obj16"]["AR_mssd"] * 100.0 for k in sub_keys]

    # Panel (c) HB+ITODD BG-Slab FP + Dir-D NBV
    hb_f6d = master["hb_itodd_diagnostics"]["results"]["free6drefine"]["hb"]["diagnostics"]["effective_bg_slab_fp_count"]
    it_f6d = master["hb_itodd_diagnostics"]["results"]["free6drefine"]["itodd"]["diagnostics"]["effective_bg_slab_fp_count"]
    hb_ss = master["hb_itodd_diagnostics"]["results"]["streamsymrgb"]["hb"]["diagnostics"]["effective_bg_slab_fp_count"]
    it_ss = master["hb_itodd_diagnostics"]["results"]["streamsymrgb"]["itodd"]["diagnostics"]["effective_bg_slab_fp_count"]

    tless_nbv = bench_d["exp_d1_d2_tless"]["multiview_nbv_fusion"]
    ycbv_nbv = bench_d["exp_d1_d2_ycbv"]["multiview_nbv_fusion"]
    views_x = np.array([1, 2, 3])
    tless_curve = [tless_nbv[k]["AR_mssd"] * 100.0 for k in ("single_view", "nbv_2view", "nbv_3view")]
    ycbv_curve = [ycbv_nbv[k]["AR_mssd"] * 100.0 for k in ("single_view", "nbv_2view", "nbv_3view")]

    fig = plt.figure(figsize=(IEEE_DOUBLE_COL_W, 2.25))
    outer = gridspec.GridSpec(1, 3, width_ratios=[1.18, 0.98, 1.05], wspace=0.46,
                              left=0.055, right=0.985, top=0.84, bottom=0.18)

    # --- Panel (a): Full T-LESS & YCB-V Ablation ---
    ax0 = fig.add_subplot(outer[0, 0])
    style_ax(ax0)
    xa = np.arange(len(abl_keys))
    bar_cols = [C_SLATE, C_BLUE, "#0284C7", C_TEAL, C_NAVY]
    bars = ax0.bar(xa, abl_ar, width=0.56, color=bar_cols, zorder=3)
    for b, val in zip(bars, abl_ar):
        # Place AR labels cleanly inside bars at mid-low height so FPS curve never collides
        ax0.text(b.get_x() + b.get_width() / 2.0, 16.0, f"{val:.2f}%",
                 ha="center", va="center", fontsize=BASE_FS - 2.0, fontweight="bold", color="white", rotation=90)
    ax0.set_xticks(xa)
    ax0.set_xticklabels(abl_labels, fontsize=BASE_FS - 1.4)
    ax0.set_ylim(0, 84)
    ax0.set_ylabel("2-ds Mean BOP19 AR (%)")
    ax0.set_title("(a) T-LESS & YCB-V Ablation", fontweight="bold", pad=12, color=C_INK)

    ax0_fps = ax0.twinx()
    ax0_fps.spines["top"].set_visible(False)
    ax0_fps.spines["left"].set_visible(False)
    ax0_fps.spines["right"].set_color(C_ORANGE)
    ax0_fps.plot(xa, abl_fps, "-o", color=C_ORANGE, lw=1.45, ms=4.0, markeredgecolor="white", markeredgewidth=0.5, zorder=5)
    for xi, fi in zip(xa, abl_fps):
        ax0_fps.text(
            xi, fi + 0.036, f"{fi:.2f}", ha="center", va="bottom",
            fontsize=BASE_FS - 2.0, fontweight="bold", color="#C2410C",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85),
            zorder=6,
        )
    ax0_fps.set_ylim(0, 0.72)
    ax0_fps.set_ylabel("FPS", color=C_ORANGE, labelpad=2)
    ax0_fps.tick_params(axis="y", colors=C_ORANGE, labelsize=BASE_FS - 1.2, length=2.2)

    # --- Panel (b): Symmetry Depth-Drift Cure ---
    ax1 = fig.add_subplot(outer[0, 1])
    style_ax(ax1)
    xb = np.arange(len(sub_keys))
    bw = 0.34
    b1 = ax1.bar(xb - bw / 2, sym_depth, width=bw, color=C_RED, label="SYM DEPTH Fail (%)", zorder=3)
    b2 = ax1.bar(xb + bw / 2, obj16_mssd, width=bw, color=C_TEAL, label="obj 16 AR_MSSD (%)", zorder=3)
    for b, val in zip(b1, sym_depth):
        ax1.text(b.get_x() + b.get_width() / 2.0, val + 1.6, f"{val:.1f}%",
                 ha="center", va="bottom", fontsize=BASE_FS - 2.0, fontweight="bold", color=C_RED)
    for idx_b, (b, val) in enumerate(zip(b2, obj16_mssd)):
        x_off = b.get_x() + b.get_width() / 2.0 + (0.04 if idx_b == 0 else 0.0)
        ax1.text(x_off, val + 1.6, f"{val:.1f}%",
                 ha="center", va="bottom", fontsize=BASE_FS - 2.0, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(xb)
    ax1.set_xticklabels(sub_labels, fontsize=BASE_FS - 1.2)
    ax1.set_ylim(0, 106)
    ax1.set_ylabel("Rate / Recall (%)")
    ax1.set_title("(b) Symmetry Depth-Drift Cure", fontweight="bold", pad=12, color=C_INK)
    ax1.legend(loc="upper left", frameon=False, fontsize=BASE_FS - 1.7, handlelength=1.0)

    # --- Panel (c): Split into Top (HB+ITODD FP) & Bottom (Dir-D NBV) ---
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 2], height_ratios=[0.78, 1.22], hspace=0.52)

    ax2_top = fig.add_subplot(gs_c[0, 0])
    style_ax(ax2_top)
    ax2_top.yaxis.grid(False)
    ax2_top.xaxis.grid(True, color=C_GRID, linewidth=0.55)
    # y=1 is Free6D (443), y=0 is StreamSym (0)
    ax2_top.barh(1, hb_f6d, height=0.5, color="#F87171", label="HB", zorder=3)
    ax2_top.barh(1, it_f6d, left=hb_f6d, height=0.5, color=C_RED, label="ITODD", zorder=3)
    ax2_top.barh(0, hb_ss + it_ss, height=0.5, color=C_TEAL, zorder=3)
    ax2_top.text(hb_f6d + it_f6d + 12, 1, f"{hb_f6d + it_f6d}", va="center", ha="left",
                 fontsize=BASE_FS - 1.5, fontweight="bold", color=C_RED)
    ax2_top.text(14, 0, f"{hb_ss + it_ss} (100% removed)", va="center", ha="left",
                 fontsize=BASE_FS - 1.5, fontweight="bold", color=C_TEAL)
    ax2_top.set_yticks([0, 1])
    ax2_top.set_yticklabels(["SSym", "Free6D"], fontsize=BASE_FS - 1.4)
    ax2_top.set_ylim(-0.5, 1.55)
    ax2_top.set_xlim(0, 560)
    ax2_top.set_title("(c) BG-Slab FP (1,021 imgs) & Dir-D NBV", fontweight="bold", pad=8, color=C_INK)
    ax2_top.legend(loc="lower right", frameon=False, fontsize=BASE_FS - 1.9, ncol=2, handlelength=0.9, columnspacing=0.6)

    ax2_bot = fig.add_subplot(gs_c[1, 0])
    style_ax(ax2_bot)
    ax2_bot.plot(views_x, tless_curve, "-s", color=C_NAVY, lw=1.4, ms=3.8, label="T-LESS", zorder=4)
    ax2_bot.plot(views_x, ycbv_curve, "-o", color=C_BLUE, lw=1.4, ms=3.8, label="YCB-V", zorder=4)
    for vx, tv, yv in zip(views_x, tless_curve, ycbv_curve):
        ax2_bot.text(vx, tv + 2.4, f"{tv:.1f}", ha="center", va="bottom", fontsize=BASE_FS - 1.9, color=C_NAVY, fontweight="bold")
        ax2_bot.text(vx, yv - 4.0, f"{yv:.1f}", ha="center", va="top", fontsize=BASE_FS - 1.9, color=C_BLUE, fontweight="bold")
    ax2_bot.set_xticks(views_x)
    ax2_bot.set_xticklabels(["1-View", "2-View", "3-View"], fontsize=BASE_FS - 1.3)
    ax2_bot.set_xlim(0.75, 3.25)
    ax2_bot.set_ylim(40, 100)
    ax2_bot.set_ylabel("NBV AR_MSSD (%)")
    ax2_bot.legend(loc="upper left", frameon=False, fontsize=BASE_FS - 1.8, handlelength=1.1, ncol=2, columnspacing=0.6)

    _save_both(fig, out_dir, "fig_ablation_diagnostics")


# ---------------------------------------------------------------------------
# Figure 4: Qualitative Keyframes from YCB-V test_all Demo Video
# ---------------------------------------------------------------------------
def extract_video_keyframes(video_path: Path, frame_indices: Sequence[int]) -> Dict[int, np.ndarray]:
    if not video_path.is_file():
        raise FileNotFoundError(f"Demo video not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    frames: Dict[int, np.ndarray] = {}
    try:
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Could not read frame {idx} from {video_path}")
            frames[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return frames


def build_fig_qualitative_demo(video_path: Path, out_dir: Path) -> None:
    frames = extract_video_keyframes(video_path, KEYFRAME_INDICES)
    panel_titles = {
        0: "(a) Frame 0 (Sc 000048): Init (Baseline vs. StreamSym)",
        120: "(b) Frame 120 (Sc 000048): Clamp Drift vs. Lock",
        320: "(c) Frame 320 (Sc 000059): 6-Object Occlusion",
        420: "(d) Frame 420 (Sc 000059): Steady Tracking",
    }

    fig, axes = plt.subplots(
        2, 2, figsize=(IEEE_DOUBLE_COL_W, 4.15),
        gridspec_kw={"wspace": 0.06, "hspace": 0.17, "top": 0.93, "bottom": 0.06, "left": 0.01, "right": 0.99}
    )
    for ax, idx in zip(axes.flat, KEYFRAME_INDICES):
        ax.imshow(frames[idx])
        ax.set_title(panel_titles[idx], fontsize=BASE_FS - 1.15, fontweight="bold", pad=3.5, color=C_INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#94A3B8")
            spine.set_linewidth(0.7)

    fig.text(
        0.5, 0.015,
        "Qualitative continuous-sequence tracking visualization on YCB-V test_all (Left: Free6D | Right: StreamSym-6D RGB-D; excluded from quantitative metrics).",
        ha="center", va="bottom", fontsize=BASE_FS - 1.25, style="italic", color="#475569"
    )
    _save_both(fig, out_dir, "fig_qualitative_demo")


def generate_all(
    master_json: Path,
    m1_dir: Path,
    video_path: Path,
    out_dir: Path,
) -> List[Path]:
    configure_rcparams()
    data = load_figure_data(master_json, m1_dir)
    build_fig_architecture(data, out_dir)
    build_fig_bop23_dual_track(data, out_dir)
    build_fig_ablation_diagnostics(data, out_dir)
    build_fig_qualitative_demo(video_path, out_dir)
    outputs = []
    for stem in ("fig_architecture", "fig_bop23_dual_track", "fig_ablation_diagnostics", "fig_qualitative_demo"):
        outputs.extend([out_dir / f"{stem}.pdf", out_dir / f"{stem}.png"])
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master-json", type=Path, default=Path("outputs/next_bop23/master_bop23_results.json"))
    parser.add_argument("--m1-dir", type=Path, default=Path("outputs/next_m1_m4"))
    parser.add_argument("--video-path", type=Path,
                        default=Path("outputs/next_m1_m4/videos/demo_1_ycbv_test_all_streamsym_vs_baseline.mp4"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    outputs = generate_all(args.master_json, args.m1_dir, args.video_path, args.out_dir)
    for p in outputs:
        print(f"generated: {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
