# Master Consolidated BOP'23 Benchmark Summary (M2.4)

## 0. Integrity, Parity & Isolation Summary

- **Schema / Milestone**: `1.0` / `M2.4` (`complete=True`)
- **External Continuous Video Sequence Excluded**: `True` (`forbidden_tokens_checked=True`)
- **BOP Website vs Local 5-GT Max Abs Diff**: `0.000e+00`
- **Raw Disk vs `m2_2_5gt_dual_track.json` Max Abs Diff**: `0.000e+00`
- **Raw Disk vs `m2_3_diag_dirdmv_ablations.json` Max Abs Diff**: `0.000e+00`
- **`m2_2` vs `m2_3` Overlapping Entries Max Abs Diff**: `0.000e+00`

### Dataset Denominators (`test_targets_bop19.json`)

| Dataset | Split | Public Pose GT? | Images | Targets | Instances |
|---|---|---|---:|---:|---:|
| LM-O (`lmo`) | `test` | Yes (5-GT) | 200 | 1445 | 1445 |
| T-LESS (`tless`) | `test-primesense` | Yes (5-GT) | 1000 | 4904 | 6423 |
| TUD-L (`tudl`) | `test` | Yes (5-GT) | 600 | 600 | 600 |
| IC-BIN (`icbin`) | `test` | Yes (5-GT) | 150 | 200 | 1786 |
| ITODD (`itodd`) | `test` | No (Diag-only) | 721 | 733 | 3041 |
| HB (`hb`) | `test-primesense` | No (Diag-only) | 300 | 1630 | 1630 |
| YCB-V (`ycbv`) | `test` | Yes (5-GT) | 900 | 4123 | 4123 |
| **5-GT Total** | -- | -- | 2850 | 11272 | 14377 |
| **2-Diag (HB+ITODD) Total** | -- | -- | 1021 | 2363 | 4671 |
| **7-Dataset Total** | -- | -- | 3871 | 13635 | 19048 |

## 1. Table A: 2D Unseen Object Instance Segmentation (COCO Segm AP, %)

### 1.1 Pure-RGB Methods

| Method | Modality | Templates | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V | 5-ds GT Mean | 7-ds BOP Mean | Time (s/img) | Source |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| CNOS (SAM + DINOv2) | RGB | Pyrender | 33.3 | 38.3 | 35.8 | 27.2 | 14.8 | 45.9 | 57.6 | 38.4 | 36.1 | 1.71 (V100) | ICCVW'23 T1/T4 |
| CNOS (SAM + DINOv2) | RGB | BlenderProc | 39.6 | 39.7 | 39.1 | 28.4 | 28.2 | 48.0 | 59.5 | 41.3 | 40.4 | -- | ICCVW'23 T1 |
| CNOS (FastSAM + DINOv2) | RGB | BlenderProc | 39.7 | 37.4 | 48.0 | 27.0 | 25.4 | 51.1 | 59.9 | 42.4 | 41.2 | 0.34 (V100) | ICCVW'23 T1/T4 |
| SAM-6D ISM (FastSAM, sem only) | RGB | Pyrender | 39.5 | 37.6 | 48.7 | 25.7 | 25.3 | 51.2 | 60.2 | 42.3 | 41.2 | 0.45 (3090) | CVPR'24 T1/T6 |
| SAM-6D ISM (SAM, sem only) | RGB | Pyrender | 43.4 | 39.1 | 48.2 | 33.3 | 28.8 | 55.1 | 60.3 | 44.9 | 44.0 | 2.80 (3090) | CVPR'24 T1/T6 |
| **Free6D (SAM 2.1 + DINOv3)** | RGB | Pyrender | 39.7 | 46.7 | 45.5 | 37.6 | 26.4 | 59.2 | 66.6 | 47.2 | 46.0 | 1.37 / 1.41 | BOP #1830 |
| **StreamSym-6D (Pure-RGB, Stage-1)** | RGB | Pyrender | 40.7 | 46.4 | 45.8 | 37.7 | N/A (no public GT) | N/A (no public GT) | 65.8 | 47.3 | N/A (no public GT) | 0.90 / 0.90 | Local M2.2 (5-GT) + M2.3 (7-ds runtime) |

### 1.2 RGB-D Reference Baseline (Not Directly Comparable to Pure-RGB)

| Method | Modality | Templates | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V | 5-ds GT Mean | 7-ds BOP Mean | Time (s/img) | Source |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| SAM-6D ISM (SAM, Full) | RGB-D | Pyrender | 46.0 | 45.1 | 56.9 | 35.7 | 33.2 | 59.3 | 60.5 | 48.8 | 48.1 | 2.80 (3090) | CVPR'24 T1/T6 |

### 1.3 Ours 2D BBox AP (%, 5-GT Only)

_5-GT datasets only (BOP website scores for Free6D HB/ITODD evaluate 2D segm only)._

| Method | LM-O | T-LESS | TUD-L | IC-BIN | YCB-V | 5-ds GT Mean |
|---|---:|---:|---:|---:|---:|---:|
| Free6D (SAM 2.1 + DINOv3) | 41.65 | 39.25 | 39.51 | 26.47 | 59.47 | 41.27 |
| StreamSym-6D (Pure-RGB, Stage-1) | 41.72 | 37.87 | 42.17 | 26.51 | 57.79 | 41.21 |

## 2. Table B: Pure-RGB Track — 6D Pose Estimation (BOP19 AR, %)

### 2.1 Single-View Methods

| Method | Detections | Refinement | Training-free? | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V | 5-ds GT Mean | 7-ds BOP Mean | Time (s/img) | Source |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| ZS6D (ICRA'24) | SAM/Custom | -- | Yes | 21.0 | 29.8 | -- | -- | -- | -- | 32.4 | -- | -- | -- | arXiv:2309.11986 |
| MegaPose (CoRL'22, coarse) | CNOS | -- | No | 22.9 | 17.7 | 25.8 | 15.2 | 10.8 | 25.1 | 28.1 | 21.9 | 20.8 | -- | Pos3R'25 T1 |
| GenFlow (CVPR'24, coarse) | CNOS | -- | No | 25.0 | 21.5 | 30.0 | 16.8 | 15.4 | 28.3 | 27.7 | 24.2 | 23.5 | -- | Pos3R'25 T1 |
| GigaPose (CVPR'24, coarse) | CNOS | -- | No | 29.9 | 27.3 | 30.2 | 23.1 | 18.8 | 34.8 | 29.0 | 27.9 | 27.6 | 0.384 (pose) | CVPR'24 T1 / Pos3R T1 |
| FoundPose (ECCV'24, coarse) | CNOS | -- | Yes | 39.6 | 33.8 | 46.7 | 23.9 | 20.4 | 50.8 | 45.2 | 37.8 | 37.2 | 1.70 | Pos3R'25 T1 |
| FoundPose + FM (1-hyp) | CNOS | Featuremetric | Yes | 39.5 | 39.6 | 56.7 | 28.3 | 26.2 | 58.5 | 49.7 | 42.8 | 42.6 | -- | FoundPose arXiv T1 |
| Pos3R (CVPR'25, 40 tpl) | CNOS (FastSAM) | -- | Yes | 32.3 | 31.5 | 47.3 | 33.1 | 25.1 | 53.7 | 53.9 | 39.6 | 39.5* | 1.40 | CVPR'25 T1 |
| **Free6D (coarse, #1830)** | Free6D (Pyrender) | -- | Yes | 42.2 | 45.3 | 50.3 | 34.1 | 25.1 | 58.8 | 56.2 | 45.6 | 44.6 | 1.93 / 2.03 | BOP #1830 |
| **Free6D (refined, #1831)** | Free6D (Pyrender) | Free6D (TF) | Yes | 47.1 | 49.6 | 58.8 | 38.9 | 29.6 | 66.9 | 59.1 | 50.7 | 50.0 | 3.18 / 3.42 | BOP #1831 |
| **StreamSym-6D (Pure-RGB)** | FastGPUAMG+ToneGate | Batched+SymDecoupled | Yes | 48.3 | 49.0 | 56.9 | 38.1 | N/A (no public GT) | N/A (no public GT) | 59.1 | 50.3 | N/A (no public GT) | 2.28 (5-ds) / 2.16 (7-ds runtime) | Local M2.2 (dirabcrgb) |
| MegaPose (5-hyp) | CNOS | MegaPose | No | 56.0 | 50.7 | 68.4 | 41.4 | 33.8 | 70.4 | 62.1 | 55.7 | 54.7 | 47.4 | Pos3R'25 T1 |
| GenFlow (CVPR'24) | CNOS | GenFlow | No | 56.3 | 52.3 | 68.4 | 45.3 | 39.5 | 73.9 | 63.3 | 57.1 | 57.0* | 20.9 | Pos3R'25 T1 |
| FoundPose + MegaPose (5-hyp) | CNOS | MegaPose | No | 58.6 | 54.9 | 65.7 | 44.4 | 36.1 | 70.3 | 67.3 | 58.2 | 56.8 | 11.2 | Pos3R'25 T1 |
| Pos3R + MegaPose (5-hyp) | CNOS (FastSAM) | MegaPose | No | 56.5 | 57.5 | 66.8 | 46.0 | 37.5 | 70.1 | 66.4 | 58.6 | 57.3 | 8.0 | CVPR'25 T1 |
| GigaPose + MegaPose (5-hyp) | CNOS | MegaPose | No | 59.9 | 57.0 | 64.5 | 46.7 | 39.7 | 72.2 | 66.3 | 58.9 | 57.9* | 7.3 | Pos3R'25 T1 |
| FoundPose + FM + MegaPose (5-hyp) | CNOS | FM + MegaPose | No | 61.0 | 57.0 | 69.3 | 47.9 | 40.7 | 72.3 | 69.0 | 60.8 | 59.6 | 20.5 | FoundPose arXiv T1 |
| GigaPose + GenFlow (5-hyp) | CNOS | GenFlow | No | 63.1 | 58.2 | 66.4 | 49.8 | 45.3 | 75.6 | 65.2 | 60.5 | 60.5 | 10.64 | GigaPose CVPR'24 T1 |

**Table Notes**:
- **Pos3R (CVPR'25, 40 tpl)**: Paper-reported 7-ds mean 39.5% from unrounded recalls (arithmetic mean of 1-decimal table values is 39.6%).
- **Free6D (coarse, #1830) (Timing)**: `7-ds / 5-ds` from BOP19 website JSONs is `1.9320 s / 2.0270 s` (vs local `stats.json` `1.9285 s / 2.0271 s`).
- **Free6D (refined, #1831) (Timing)**: `7-ds / 5-ds` from BOP19 website JSONs is `3.1766 s / 3.4184 s` (vs local `stats.json` `3.1655 s / 3.4181 s`).
- **StreamSym-6D (Pure-RGB)**: HB & ITODD have no public GT; 7-ds GT mean is null (7-ds mean runtime in ours_7ds_latency_and_fps).
- **GenFlow (CVPR'24)**: Reported as 57.0* in Pos3R'25 T1 (matches arithmetic mean 57.0%).
- **GigaPose + MegaPose (5-hyp)**: Reported as 57.9% in Pos3R'25 T1 (arithmetic mean of 1-decimal table values is 58.0%).

### 2.2 Multi-View Pure-RGB (`dirdmvrgb`, YCB-V & T-LESS only) (`is_multiview=True`)

_Multi-View (Dir-D Pose-Graph NBV Fusion using BOP scene_camera.json extrinsics; not directly comparable to single-view methods)_

| Method | Multi-View? | YCB-V | T-LESS | 2-ds Mean AR | VSD | MSSD | MSPD | Time (s/img) | FPS | MV Fused Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| StreamSym-6D (Pure-RGB, Single-View ref) | False | 59.06 | 48.99 | 54.02 | 45.68 | 49.31 | 67.08 | 2.0097 | 0.4976 | -- |
| StreamSym-6D + Dir-D Multi-View (Pure-RGB) | True | 61.92 | 52.21 | 57.07 | 48.39 | 54.38 | 68.44 | 2.2912 | 0.4364 | 20.29% |

- **2-ds Delta (`dirdmvrgb minus streamsymrgb`)**: AR `+3.04 pp` (VSD `+2.71 pp`, MSSD `+5.06 pp`, MSPD `+1.36 pp`), total time `+0.2816 s/img`.

## 3. Table C: RGB-D Track — 6D Pose Estimation (BOP19 AR, %)

### 3.1 Single-View Methods

| Method | Detections | Refinement / Depth Use | Training-free? | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V | 5-ds GT Mean | 7-ds BOP Mean | Time (s/img) | Source |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| MegaPose-RGBD (BOP'23 #3) | CNOS | MegaPose + Depth | No | 62.6 | 48.7 | 85.1 | 46.7 | 46.8 | 73.0 | 76.4 | 63.9 | 62.8 | ~34 | SAM-6D T2 / BOP'23 |
| SAM-6D (BOP'23 #5) | CNOS | PEM (no refine) | No | 63.5 | 43.0 | 80.2 | 51.8 | 48.4 | 69.1 | 79.2 | 63.5 | 62.2* | 3.87 | BOP'23 T3 |
| SAM-6D (FastSAM, CVPR'24) | SAM-6D ISM (FastSAM) | PEM (no refine) | No | 66.7 | 48.5 | 82.9 | 51.0 | 57.2 | 73.6 | 83.4 | 66.5 | 66.2 | 1.43 (3090) | CVPR'24 T2/T6 |
| GenFlow-MultiHypo16 (CVPR'24) | CNOS (FastSAM) | GenFlow + Depth | No | 62.9 | 51.7 | 85.8 | 53.3 | 55.9 | 78.2 | 82.5 | 67.2 | 67.2 | ~20–35 | CVPR'24 T1 |
| GenFlow-MultiHypo16 (BOP'23 #1) | CNOS (FastSAM) | GenFlow + Depth | No | 63.5 | 52.1 | 86.2 | 53.4 | 55.4 | 77.9 | 83.3 | 67.7 | 67.4 | 34.58 | BOP'23 T3 |
| SAM-6D (SAM, CVPR'24) | SAM-6D ISM (SAM) | PEM (no refine) | No | 69.9 | 51.5 | 90.4 | 58.8 | 60.2 | 77.6 | 84.5 | 71.0 | 70.4 | 4.37 (3090) | CVPR'24 T2/T6 |
| FoundationPose (CVPR'24) | CNOS | Render-and-compare (RGB-D) | No | 73.3 | 61.7 | 90.6 | 52.8 | 60.9 | 80.9 | 88.2 | 73.3 | 72.6 | ~1.3/obj (+det) | CVPR'24 / NVIDIA |
| FreeZe (ECCV'24, no refine) | CNOS | None (GeDi+DINOv2) | Yes | 67.6 | 50.0 | 88.1 | 48.7 | 52.0 | 76.1 | 77.4 | 66.4 | 65.7 | -- | ECCV'24 T1 |
| FreeZe (ECCV'24, +SAR/ICP) | CNOS | ICP + SAR | Yes | 69.0 | 52.0 | 93.6 | 49.9 | 56.1 | 79.0 | 85.3 | 70.0 | 69.3 | 2.72 | ECCV'24 T1 |
| FreeZe (ECCV'24, +SAR/ICP) | SAM-6D | ICP + SAR | Yes | 71.6 | 53.1 | 94.9 | 54.5 | 58.6 | 79.6 | 84.0 | 71.6 | 70.9 | 4.79 | ECCV'24 T1 |
| FreeZeV2 (arXiv'25) | CNOS | ICP + SAR | Yes | 63.8 | 68.2 | 94.6 | 58.7 | 51.5 | 82.2 | 78.8 | 72.8 | 71.1 | 1.50 | arXiv:2506.09784 T2 |
| FreeZeV2 (arXiv'25, ensemble) | Multi-det Ensemble | ICP + SAR | Yes | -- | -- | -- | -- | -- | -- | -- | -- | 80.1 | 4.40 | arXiv:2506.09784 T2 |
| FreeZeV2.1 (BOP'24 Accurate) | Multi-det Ensemble | ICP + SAR (M=2N) | Yes | 77.7 | 79.9 | 97.5 | 71.1 | 75.4 | 89.5 | 91.8 | 83.6 | 83.3 | 21.71 | BOP'24 Leaderboard |
| ZeroPose (TCSVT'25 / BOP'23) | SAM+ImageBind | Multi-Hypo Refinement | Mixed/TF | -- | -- | -- | -- | -- | -- | -- | -- | 53.8 | 3.82 (det) | BOP'23 T3/T6 |
| **StreamSym-6D (RGB-D)** | FastGPUAMG+ToneGate | MAD Z-Lock + Depth-Sil | Yes | 57.8 | 59.9 | 70.5 | 48.2 | N/A (no public GT) | N/A (no public GT) | 79.4 | 63.2 | N/A (no public GT) | 2.52 (5-ds) / 2.40 (7-ds runtime) | Local M2.2 (dirabcrgbd) |

**Table Notes**:
- **SAM-6D (BOP'23 #5)**: BOP'23 #5 leaderboard 7-ds mean 62.2* (matches arithmetic mean 62.2%).
- **StreamSym-6D (RGB-D)**: HB & ITODD have no public GT; 7-ds GT mean is null (7-ds mean runtime in ours_7ds_latency_and_fps).

### 3.2 Multi-View RGB-D (`dirdmvrgbd`, YCB-V & T-LESS only) (`is_multiview=True`)

_Multi-View (Dir-D Pose-Graph NBV Fusion using BOP scene_camera.json extrinsics; not directly comparable to single-view methods)_

| Method | Multi-View? | YCB-V | T-LESS | 2-ds Mean AR | VSD | MSSD | MSPD | Time (s/img) | FPS | MV Fused Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| StreamSym-6D (RGB-D, Single-View ref) | False | 79.44 | 59.93 | 69.68 | 67.78 | 72.18 | 69.10 | 2.2459 | 0.4453 | -- |
| StreamSym-6D + Dir-D Multi-View (RGB-D) | True | 77.23 | 62.91 | 70.07 | 66.37 | 73.33 | 70.51 | 2.8809 | 0.3471 | 22.90% |

- **2-ds Delta (`dirdmvrgbd minus streamsymrgbd`)**: AR `+0.39 pp` (VSD `-1.40 pp`, MSSD `+1.15 pp`, MSPD `+1.42 pp`), total time `+0.6350 s/img`.

## 4. Detailed Full-Coverage 5-GT Dual-Track Results (`m2_2_5gt_dual_track`)

| Method | Track | AR (%) | VSD (%) | MSSD (%) | MSPD (%) | Eff. Segm AP (%) | Eff. BBox AP (%) | Stage-1 (s) | Pose (s) | Total (s) | FPS (mean-tot) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `free6d` | rgb | 45.62 | 36.26 | 41.78 | 58.82 | 47.22 | 41.27 | 1.4077 | 0.6194 | 2.0271 | 0.4933 |
| `free6drefine` | rgb | 50.70 | 41.84 | 47.28 | 63.02 | 47.22 | 41.27 | 1.4077 | 2.0104 | 3.4181 | 0.2926 |
| `streamsymrgb` | rgb | 50.26 | 41.09 | 46.70 | 62.99 | 47.25 | 41.21 | 0.9039 | 1.3718 | 2.2757 | 0.4394 |
| `streamsymrgbd` | rgbd | 63.17 | 59.15 | 65.57 | 64.80 | 47.25 | 41.21 | 0.9039 | 1.6205 | 2.5244 | 0.3961 |

### 4.1 Per-Dataset 5-GT Breakdown

| Dataset | Method | AR (%) | VSD (%) | MSSD (%) | MSPD (%) | Segm AP (%) | Stage-1 (s) | Pose (s) | Total (s) | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LM-O | `free6d` | 42.20 | 29.70 | 38.30 | 58.60 | 39.70 | 1.5183 | 0.7080 | 2.2263 | 93.08% |
| LM-O | `free6drefine` | 47.10 | 35.20 | 44.50 | 61.70 | -- | 1.5183 | 2.2251 | 3.7434 | 93.08% |
| LM-O | `streamsymrgb` | 48.32 | 35.54 | 45.65 | 63.78 | 40.74 | 0.9698 | 1.5320 | 2.5017 | 94.12% |
| LM-O | `streamsymrgbd` | 57.75 | 46.84 | 61.42 | 65.00 | -- | 0.9698 | 1.8415 | 2.8112 | 94.12% |
| T-LESS | `free6d` | 45.30 | 37.80 | 40.20 | 57.90 | 46.70 | 1.5539 | 0.5248 | 2.0787 | 82.92% |
| T-LESS | `free6drefine` | 49.60 | 43.00 | 44.70 | 61.10 | -- | 1.5539 | 1.6914 | 3.2453 | 82.92% |
| T-LESS | `streamsymrgb` | 48.99 | 42.15 | 43.96 | 60.86 | 46.36 | 0.9206 | 1.2305 | 2.1511 | 82.00% |
| T-LESS | `streamsymrgbd` | 59.93 | 57.73 | 60.19 | 61.87 | -- | 0.9206 | 1.4918 | 2.4124 | 82.00% |
| TUD-L | `free6d` | 50.30 | 37.80 | 48.10 | 65.00 | 45.50 | 1.2562 | 0.1090 | 1.3652 | 100.00% |
| TUD-L | `free6drefine` | 58.80 | 47.40 | 57.50 | 71.50 | -- | 1.2562 | 0.3355 | 1.5917 | 100.00% |
| TUD-L | `streamsymrgb` | 56.87 | 44.66 | 55.17 | 70.80 | 45.77 | 0.8699 | 0.2807 | 1.1506 | 100.00% |
| TUD-L | `streamsymrgbd` | 70.51 | 62.96 | 74.32 | 74.25 | -- | 0.8699 | 0.3285 | 1.1984 | 100.00% |
| IC-BIN | `free6d` | 34.10 | 29.00 | 29.60 | 43.80 | 37.60 | 1.3595 | 1.3334 | 2.6929 | 100.00% |
| IC-BIN | `free6drefine` | 38.90 | 34.50 | 35.30 | 47.10 | -- | 1.3595 | 4.4025 | 5.7620 | 100.00% |
| IC-BIN | `streamsymrgb` | 38.07 | 33.90 | 34.07 | 46.23 | 37.65 | 0.9123 | 2.7946 | 3.7070 | 100.00% |
| IC-BIN | `streamsymrgbd` | 48.23 | 50.40 | 47.73 | 46.56 | -- | 0.9123 | 3.2085 | 4.1208 | 100.00% |
| YCB-V | `free6d` | 56.20 | 47.00 | 52.70 | 68.80 | 66.60 | 1.3505 | 0.4220 | 1.7725 | 97.45% |
| YCB-V | `free6drefine` | 59.10 | 49.10 | 54.40 | 73.70 | -- | 1.3505 | 1.3977 | 2.7481 | 97.45% |
| YCB-V | `streamsymrgb` | 59.06 | 49.22 | 54.67 | 73.30 | 65.76 | 0.8468 | 1.0214 | 1.8682 | 97.62% |
| YCB-V | `streamsymrgbd` | 79.44 | 77.82 | 84.17 | 76.32 | -- | 0.8468 | 1.2325 | 2.0793 | 97.62% |

### 4.2 Pairwise 5-GT Mean Comparisons

| Comparison | Delta AR (pp) | Delta VSD (pp) | Delta MSSD (pp) | Delta MSPD (pp) | Delta Segm AP (pp) | Delta Total (s/img) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `streamsymrgb_minus_free6d` | +4.64 | +4.83 | +4.92 | +4.17 | +0.03 | +0.2486 | 0.891x |
| `streamsymrgb_minus_free6drefine` | -0.44 | -0.75 | -0.58 | -0.03 | +0.03 | -1.1424 | 1.502x |
| `streamsymrgbd_minus_free6drefine` | +12.47 | +17.31 | +18.29 | +1.78 | +0.03 | -0.8937 | 1.354x |
| `streamsymrgbd_minus_streamsymrgb` | +12.91 | +18.06 | +18.86 | +1.81 | +0.00 | +0.2487 | 0.901x |

## 5. 7-Dataset Runtime, Latency & FPS Summary

_7-ds latency and FPS are computed strictly from full-coverage pose_exps/*_stats.json (plus bop19.average_time_per_image where available for Free6D). HB and ITODD pose/segm GT metrics remain null / N/A (no public GT) for StreamSym-6D._

| Method | 5-ds Stage-1 (s) | 5-ds Pose (s) | 5-ds Total (s) | 5-ds FPS | 5-ds Speedup vs `free6drefine` | 7-ds Stage-1 (s) | 7-ds Pose (s) | 7-ds Total (s) | 7-ds BOP19 Time (s) | 7-ds FPS | 7-ds Speedup vs `free6drefine` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `free6d` | 1.4077 | 0.6194 | 2.0271 | 0.4933 | 1.686x | 1.3719 | 0.5566 | 1.9285 | 1.9320 | 0.5185 | 1.641x |
| `free6drefine` | 1.4077 | 2.0104 | 3.4181 | 0.2926 | 1.000x | 1.3719 | 1.7936 | 3.1655 | 3.1766 | 0.3159 | 1.000x |
| `streamsymrgb` | 0.9039 | 1.3718 | 2.2757 | 0.4394 | 1.502x | 0.9007 | 1.2635 | 2.1642 | -- | 0.4621 | 1.463x |
| `streamsymrgbd` | 0.9039 | 1.6205 | 2.5244 | 0.3961 | 1.354x | 0.8916 | 1.5094 | 2.4010 | -- | 0.4165 | 1.318x |

## 6. HB & ITODD Full Inference Diagnostics (No Public Pose GT)

| Dataset | Method | Track | Eff. Stage-1 Recall@0.5 | BG-Slab Raw | BG-Slab FP | High-Glare Recall@0.5 | Est/Inst | Fallbacks | Stage-1 (s) | Pose (s) | Total (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HB | `free6d` | rgb | 81.61% | 23 | 23 | 72.80% | 86.63% | 0 | 1.4147 | 0.5008 | 1.9154 |
| HB | `free6drefine` | rgb | 81.61% | 23 | 23 | 72.80% | 86.63% | 0 | 1.4147 | 1.5747 | 2.9894 |
| HB | `streamsymrgb` | rgb | 81.31% | 25 | 0 | 72.21% | 86.87% | 0 | 0.9631 | 1.2457 | 2.2087 |
| HB | `streamsymrgbd` | rgbd | 81.31% | 25 | 0 | 72.21% | 86.87% | 0 | 0.8862 | 1.4151 | 2.3013 |
| ITODD | `free6d` | rgb | 71.88% | 420 | 420 | 68.39% | 67.28% | 1 | 1.1504 | 0.2980 | 1.4484 |
| ITODD | `free6drefine` | rgb | 71.88% | 420 | 420 | 68.39% | 67.28% | 1 | 1.1504 | 0.9282 | 2.0786 |
| ITODD | `streamsymrgb` | rgb | 69.94% | 241 | 0 | 67.65% | 66.66% | 0 | 0.8226 | 0.7394 | 1.5620 |
| ITODD | `streamsymrgbd` | rgbd | 69.94% | 241 | 0 | 67.65% | 66.66% | 0 | 0.8356 | 1.0482 | 1.8838 |

### 6.1 HB + ITODD 2-Dataset Means & FP Reduction

| Method | Mean Stage-1 Recall@0.5 | Total BG-Slab FP | Mean Glare Recall@0.5 | Total Fallbacks | Stage-1 (s) | Total (s) | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `free6d` | 76.74% | 443 | 70.59% | 1 | 1.2825 | 1.6819 | 0.5946 |
| `free6drefine` | 76.74% | 443 | 70.59% | 1 | 1.2825 | 2.5340 | 0.3946 |
| `streamsymrgb` | 75.62% | 0 | 69.93% | 0 | 0.8928 | 1.8854 | 0.5304 |
| `streamsymrgbd` | 75.62% | 0 | 69.93% | 0 | 0.8609 | 2.0925 | 0.4779 |

## 7. Step-by-Step Full-Dataset Ablations (`tless` & `ycbv`)

| Method | Description | T-LESS AR (%) | YCB-V AR (%) | 2-ds Mean AR (%) | VSD (%) | MSSD (%) | MSPD (%) | Stage-1 (s) | Pose (s) | Total (s) | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `free6d` | Original Free6D (coarse) | 45.30 | 56.20 | 50.75 | 42.40 | 46.45 | 63.35 | 1.4522 | 0.4734 | 1.9256 | 0.5193 |
| `free6drefine` | Original Free6D (refine) | 49.60 | 59.10 | 54.35 | 46.05 | 49.55 | 67.40 | 1.4522 | 1.5445 | 2.9967 | 0.3337 |
| `dirabatched` | Dir-A only (BatchedPoseEstimator) | 49.56 | 59.02 | 54.29 | 45.94 | 49.40 | 67.54 | 0.9389 | 1.2737 | 2.2126 | 0.4520 |
| `dirabrgb` | Dir-A+B (-Dir-C) | 49.56 | 59.02 | 54.29 | 45.94 | 49.40 | 67.54 | 0.9389 | 1.2983 | 2.2372 | 0.4470 |
| `streamsymrgb` | Dir-A+B+C (Pure-RGB) | 48.99 | 59.06 | 54.02 | 45.68 | 49.31 | 67.08 | 0.8837 | 1.1259 | 2.0097 | 0.4976 |
| `streamsymrgbd` | Dir-A+B+C (RGB-D) | 59.93 | 79.44 | 69.68 | 67.78 | 72.18 | 69.10 | 0.8837 | 1.3621 | 2.2459 | 0.4453 |

## 8. M2.1 Controlled `dirabrgb` vs `dirabcrgb` Strided Comparison (`is_strided_subset=True`)

_Evaluated against full test_targets_bop19.json ground truth (so absolute values scale with 1/stride on subsets, while relative ratios/deltas between dirabrgb and dirabcrgb on identical strides remain exact)._

| Dataset | Stride | Images | Delta Stage-1 Recall@0.5 (pp) | Delta Glare Recall@0.5 (pp) | Delta BG-Slab FP | Delta Quick AR_mean2 (pp) | Delta BOP19 AR (pp) | Delta Total (s/img) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T-LESS | 4 | 250 | +0.36 | +2.35 | -51 | -0.71 | -0.15 | +0.0987 |
| YCB-V | 5 | 180 | -1.09 | -0.20 | +0 | +0.15 | +0.03 | +0.0271 |
| ITODD | 7 | 103 | -0.20 | -0.70 | -63 | -- | -- | +0.0371 |

## 9. M1 Micro-Benchmarks & Closed-Loop Simulation (`outputs/next_m1_m4/*.json`)

### 9.1 Direction A Stage-1 Speed (`exp_a1_stage1_speed`)

| Dataset | Variant | Seg (ms) | Desc (ms) | Total (ms) | FPS | Mean Props | GT Mask Recall@0.5 |
|---|---|---:|---:|---:|---:|---:|---:|
| YCB-V | `baseline_amg32_fp32` | 1647.90 | 316.79 | 1964.69 | 0.51 | 38.0 | 100.00% |
| YCB-V | `fast_gpu_amg32_bf16` | 687.90 | 136.34 | 824.24 | 1.21 | 38.0 | 100.00% |
| YCB-V | `fast_gpu_amg16_l_bf16` | 221.83 | 102.50 | 324.34 | 3.08 | 27.6 | 100.00% |
| YCB-V | `fast_gpu_amg16_s_bf16` | 176.70 | 116.44 | 293.15 | 3.41 | 31.5 | 92.73% |
| YCB-V | `fast_gpu_amg16_s_roi` | 176.61 | 28.33 | 204.94 | 4.88 | 31.5 | 92.73% |
| T-LESS | `baseline_amg32_fp32` | 1575.91 | 582.69 | 2158.60 | 0.46 | 69.4 | 93.42% |
| T-LESS | `fast_gpu_amg32_bf16` | 681.80 | 246.71 | 928.51 | 1.08 | 69.5 | 93.42% |
| T-LESS | `fast_gpu_amg16_l_bf16` | 220.84 | 167.61 | 388.45 | 2.57 | 46.8 | 92.11% |
| T-LESS | `fast_gpu_amg16_s_bf16` | 177.21 | 179.72 | 356.93 | 2.80 | 50.5 | 88.16% |
| T-LESS | `fast_gpu_amg16_s_roi` | 177.61 | 28.49 | 206.10 | 4.85 | 50.5 | 88.16% |
| IC-BIN | `baseline_amg32_fp32` | 1589.92 | 380.98 | 1970.90 | 0.51 | 45.1 | 77.92% |
| IC-BIN | `fast_gpu_amg32_bf16` | 683.50 | 170.30 | 853.79 | 1.17 | 46.8 | 77.92% |
| IC-BIN | `fast_gpu_amg16_l_bf16` | 220.12 | 125.11 | 345.22 | 2.90 | 34.1 | 72.08% |
| IC-BIN | `fast_gpu_amg16_s_bf16` | 175.33 | 136.35 | 311.68 | 3.21 | 37.0 | 51.30% |
| IC-BIN | `fast_gpu_amg16_s_roi` | 175.71 | 28.37 | 204.08 | 4.90 | 37.0 | 51.30% |

### 9.2 Direction A+B Streaming (`exp_a2_streaming_ycbv48`)

| Config | Objs | Keyframe (ms) | Track Total (ms) | Track FPS | Warm Total (ms) | Warm FPS | Mask IoU | AR_mssd | AR_mspd | AR_mean2 | Z Med Err (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M5_sam2L_dinoL448_rgb` | 5 | 1111.5 | 476.09 | 2.10 | 312.16 | 3.20 | 0.8291 | 33.04% | 61.44% | 47.24% | 4.91% |
| `M5_sam2S_dinoL448_rgbd` | 5 | 1305.1 | 455.24 | 2.20 | 278.20 | 3.59 | 0.8298 | 73.12% | 67.12% | 70.12% | 0.39% |
| `M5_sam2T_dinoB336_rgbd` | 5 | 473.3 | 206.95 | 4.83 | 140.56 | 7.11 | 0.8245 | 70.56% | 63.84% | 67.20% | 0.30% |
| `M1_sam2T_dinoB336_rgb` | 1 | 81.2 | 57.53 | 17.38 | 45.43 | 22.01 | 0.7139 | 13.60% | 55.60% | 34.60% | 7.91% |
| `M1_sam2T_dinoB336_rgbd` | 1 | 108.6 | 62.35 | 16.04 | 47.20 | 21.19 | 0.7139 | 81.60% | 63.20% | 72.40% | 0.24% |

### 9.3 Direction A+B Stage-2 Subset Benchmark (`exp_a3_b1_stage2_bop`)

| Dataset | Variant | Images | Estimates | Pose (ms) | AR_mssd (%) | AR_mspd (%) | AR_mean2 (%) | Recall MSSD@0.1 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| YCB-V | `baseline_coarse` | 63 | 316 | 477.7 | 45.19 | 65.34 | 55.27 | 12.19 |
| YCB-V | `baseline_refine` | 63 | 316 | 1587.6 | 46.16 | 69.91 | 58.03 | 9.69 |
| YCB-V | `dirA_batched_refine` | 63 | 316 | 1097.0 | 47.47 | 70.31 | 58.89 | 12.19 |
| YCB-V | `dirAB_rgb_decoupled` | 63 | 316 | 1095.5 | 47.47 | 70.31 | 58.89 | 12.19 |
| YCB-V | `dirAB_rgb_decoupled_zlock` | 63 | 316 | 1117.1 | 47.50 | 70.28 | 58.89 | 12.19 |
| YCB-V | `dirAB_rgbd_decoupled` | 63 | 316 | 1320.4 | 85.81 | 77.06 | 81.44 | 82.19 |
| T-LESS | `baseline_coarse` | 35 | 173 | 479.9 | 40.37 | 56.41 | 48.39 | 19.82 |
| T-LESS | `baseline_refine` | 35 | 173 | 1529.9 | 44.38 | 60.88 | 52.63 | 27.19 |
| T-LESS | `dirA_batched_refine` | 35 | 173 | 1058.0 | 46.22 | 61.71 | 53.96 | 25.35 |
| T-LESS | `dirAB_rgb_decoupled` | 35 | 173 | 1057.8 | 46.22 | 61.71 | 53.96 | 25.35 |
| T-LESS | `dirAB_rgb_decoupled_zlock` | 35 | 173 | 1079.8 | 46.04 | 61.71 | 53.87 | 24.88 |
| T-LESS | `dirAB_rgbd_decoupled` | 35 | 173 | 1295.4 | 59.91 | 61.80 | 60.85 | 57.60 |
| T-LESS | `dirAB_rgb_plus_maskgate` | 35 | 173 | 1058.1 | 46.22 | 61.71 | 53.96 | 25.35 |
| IC-BIN | `baseline_coarse` | 20 | 238 | 1336.7 | 29.37 | 44.87 | 37.12 | 5.46 |
| IC-BIN | `baseline_refine` | 20 | 238 | 3987.6 | 35.59 | 48.57 | 42.08 | 10.08 |
| IC-BIN | `dirA_batched_refine` | 20 | 238 | 2497.5 | 37.14 | 51.26 | 44.20 | 13.87 |
| IC-BIN | `dirAB_rgb_decoupled` | 20 | 238 | 2500.3 | 37.14 | 51.26 | 44.20 | 13.87 |
| IC-BIN | `dirAB_rgb_decoupled_zlock` | 20 | 238 | 2547.0 | 37.02 | 51.13 | 44.08 | 14.71 |
| IC-BIN | `dirAB_rgbd_decoupled` | 20 | 238 | 2994.3 | 51.68 | 52.18 | 51.93 | 37.39 |

### 9.4 Direction C Specular & ITODD Tone-Gate Micro-Benchmarks (`bench_direction_c.json`)

- **C1 YCB-V Specular Group** (`n_images=74`, `onboard_3rig_s=10.89s`):
  - `baseline_refine`: overall AR_mean2 `57.62%`, non-metallic AR_mean2 `64.58%`, obj17_scissors AR_mssd `16.90%` / AR_mspd `35.52%`
  - `dirC_highlight_thin`: overall AR_mean2 `56.16%`, non-metallic AR_mean2 `63.44%`, obj17_scissors AR_mssd `14.14%` / AR_mspd `32.41%`
  - `dirC_selective_gated`: overall AR_mean2 `59.06%`, non-metallic AR_mean2 `64.96%`, obj17_scissors AR_mssd `23.45%` / AR_mspd `41.38%`
- **C2 ITODD Metallic Stage-1** (`n_images=30`, `total_gt_masks=132`): BG-slab FP `17 -> 0`, overall recall@0.5 `71.21%`, glare recall@0.5 `60.47%`.
- **C3 T-LESS Shape Rerank** (`n_gt=137`): `cls_only_top1=72.99%`, `default_rerank_top1=72.99%`, `cls_plus_shape_top1=71.53%` (shape rerank remains disabled by default).

### 9.5 Direction D Uncertainty, NBV & Custom Complex Objects (`bench_direction_d.json`)

- **T-LESS** (`n=175`): AUROC `0.8316`, Spearman `0.6190`, NBV AR_mssd `1-view 60.17% -> 2-view 77.66% -> 3-view 84.40%`, recovery `10/31 (32.26%)`.
- **YCB-V** (`n=213`): AUROC `0.7232`, Spearman `0.5469`, NBV AR_mssd `1-view 52.49% -> 2-view 71.03% -> 3-view 75.92%`, recovery `7/20 (35.00%)`.
- **D3 Custom Complex & Tolerant CADs** (`onboard_5obj_s=6.54s`):
  - `trapezoidal_pipe`: detected `3/3`, sym_rot `0.40 deg`, trans `1.47 mm`, z `1.00 mm`, e2e `780.7 ms`.
  - `flange_3dprint`: detected `3/3`, sym_rot `22.33 deg`, trans `1.24 mm`, z `0.53 mm`, e2e `572.4 ms`.
  - `l_bracket_3dprint`: detected `2/3`, sym_rot `1.49 deg`, trans `0.69 mm`, z `0.22 mm`, e2e `442.0 ms`.
  - `specular_coupling`: detected `3/3`, sym_rot `5.14 deg`, trans `0.81 mm`, z `0.47 mm`, e2e `493.8 ms`.
  - `small_precision_block`: detected `1/2`, sym_rot `4.58 deg`, trans `0.36 mm`, z `0.34 mm`, e2e `381.1 ms`.
  - `l_bracket_tolerant_2.5mm`: detected `2/3`, sym_rot `6.11 deg`, trans `1.11 mm`, z `0.48 mm`, e2e `437.2 ms`.

### 9.6 Closed-Loop Simulation (`closed_loop_sim_results.json`)

- **Split-Screen Benchmark (`outputs/next_m1_m4/videos/demo_1_ycbv_streamsym_vs_baseline.mp4`)**: `35` frames, baseline `2453.7 ms` (`0.41 FPS`) vs StreamSym `201.4 ms` (`4.97 FPS`), speedup `12.2x`.
- **Scenario 1 (`trapezoidal_pipe`)**: open-loop `0.0%` (`45.61 mm`) vs closed-loop `50.0%` (`10.21 mm`, `198.9 ms`).
- **Scenario 2 (`flange_3dprint`)**: wrist rotation `85.6 -> 25.9 deg` (reduction `59.7 deg`), precision `16.67%`.
- **Scenario 3 (`specular_coupling`)**: detected `100.0%` across `10` light angles, sym_rot `3.3 deg`, trans `0.45 mm`.
- **Scenario 4 (`l_bracket_3dprint_tolerant_2.5mm`)**: `success=True`, pos_err `1.33 mm`, z_err `0.41 mm`, rot_err `5.0 deg`, perc `544.6 ms`.

## 10. Official BOP URLs & New BibTeX Entries

- `free6d_1830`: https://bop.felk.cvut.cz/method_info/1830/
- `free6drefine_1831`: https://bop.felk.cvut.cz/method_info/1831/

```bibtex
@article{caraffa2025freezev2,
  author  = {Caraffa, Andrea and Boscaini, Davide and Poiesi, Fabio},
  title   = {Accurate and efficient zero-shot {6D} pose estimation with frozen foundation models},
  journal = {arXiv preprint arXiv:2506.09784},
  year    = {2025}
}

@article{chen2025zeropose,
  author  = {Chen, Jianqiu and Sun, Mingshan and Bao, Tianpeng and Zhao, Rui and Wu, Liwei and He, Zhenyu},
  title   = {{ZeroPose}: {CAD}-prompted zero-shot object {6D} pose estimation in cluttered scenes},
  journal = {IEEE Trans. Circuits Syst. Video Technol.},
  volume  = {35},
  number  = {2},
  pages   = {1251--1264},
  year    = {2025}
}
```
