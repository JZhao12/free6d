# Free6D / StreamSym-6D M1–M4 全方向工程落地与 BOP'23 双赛道实证总报告

> **更新日期**：2026-12-01  
> **硬件环境**：NVIDIA GeForce RTX 3090 (24 GB VRAM)，零训练/零微调（完全复用冻结 SAM 2.1 与 DINOv3 权重）  
> **单一权威真值源**：`outputs/next_bop23/master_bop23_results.json`（BOP 官网对比最大绝对误差 `0.000e+00`，本地磁盘重算最大误差 `0.000e+00`）与 `outputs/next_m1_m4/*.json`  
> **基线兼容性**：原始 Free6D 代码与配置零破坏，全量回归单元测试 **`111/111`**（原有 57 项 + M1–M3 新增 51 项 + M4 图表一致性 3 项）全部通过。

---

## 一、交付物全景索引

| 阶段 | 核心模块 / 交付文档 | 精确路径 | 当前状态 |
|---|---|---|---|
| **M1（方向 A：实时流式与批处理）** | GPU-only 无 RLE 提议生成 + SAM 2 原生流式记忆追踪 | [`src/next/fast_sam2.py`](../src/next/fast_sam2.py) | ✅ 已实测（AMG-16-L 提速 `5.56×–6.06×`，AMG-16-S+RoI `9.59×–10.47×`；单目标流式追踪 **`16.04 Hz`** / 热跟踪 **`21.19 Hz`**） |
| **M1（方向 A：共享编码与批处理精炼）** | BF16 共享 DINOv3（CLS + Mask-RoI + Dense）+ 批处理多假设精炼 + 多线程 EPnP | [`src/next/shared_features.py`](../src/next/shared_features.py)、[`src/next/batched_refiner.py`](../src/next/batched_refiner.py) | ✅ 已实测（CPU PnP 提速 **`4.92×–5.56×`**，热跟踪 `47.20 ms/帧`） |
| **M1（方向 B：对称商空间与深度解耦）** | CAD 自动对称群发现 + 对称商空间多样性选优 + 深度-轮廓解耦精炼（纯 RGB & RGB-D）+ 假阳过滤 | [`src/next/symmetry.py`](../src/next/symmetry.py)、[`src/next/decoupled_refine.py`](../src/next/decoupled_refine.py) | ✅ 已实测（YCB-V 子集 `AR_mssd 46.16%→85.81%`，对称组 `DEPTH 59.18%→0.0%`，`obj 16 4.81%→86.67%`） |
| **M1（方向 C：高反光金属与无纹理）** | Cook-Torrance 多光照流形共识模板 + 高光检测/色调压缩 + 高光掩蔽加权匹配 | [`src/next/specular_render.py`](../src/next/specular_render.py)、[`src/next/specular_matching.py`](../src/next/specular_matching.py) | ✅ 已实测（金属剪刀 `obj 17 AR_mssd 16.90%→23.45% (+6.55 pp)`，HB+ITODD 全集 BG-Slab 假阳 **`443→0`**） |
| **M1（方向 D：不确定性与主动多视角）** | 免训练位姿不确定性度量 + 对称一致多视角 `SE(3)` 位姿图融合 + Eye-in-Hand NBV 规划器 | [`src/next/uncertainty.py`](../src/next/uncertainty.py)、[`src/next/multiview_fusion.py`](../src/next/multiview_fusion.py)、[`src/next/nbv_planner.py`](../src/next/nbv_planner.py) | ✅ 已实测（T-LESS `AUROC=0.8316`，纯 RGB 3 视角 `AR_mssd 60.17%→84.40%`，平移中位误差 **`1.70 mm`**） |
| **M1/M2（自定义 6D + 复杂 CAD 套件）** | BOP-Free 多物体 6D 引擎 + 5 件可 3D 打印复杂模型 | [`src/next/custom_6d.py`](../src/next/custom_6d.py)、[`src/next/gl_context.py`](../src/next/gl_context.py)、[`src/scripts/generate_complex_objects.py`](../src/scripts/generate_complex_objects.py)、[`assets/complex_objects/manifest.json`](../assets/complex_objects/manifest.json) | ✅ 已实测（5 件 **`6.54 s`** 全量建库，全员达亚毫米/毫米级定位） |
| **M2（BOP'23 全量双赛道评测器与总表）** | BOP 合规纯 RGB / RGB-D 全量推理、HB/ITODD 诊断与 `master_bop23_results` 汇总 | [`src/scripts/run_next_bop.py`](../src/scripts/run_next_bop.py)、[`src/scripts/run_next_bop_dataset.sh`](../src/scripts/run_next_bop_dataset.sh)、[`src/scripts/build_master_bop23_results.py`](../src/scripts/build_master_bop23_results.py) | ✅ 已完成 5-GT 全量（2,850 图）+ HB/ITODD 全量（1,021 图）+ 文献基线横向对比 |
| **M2/M3（闭环平台与 `test_all` 演示视频）** | 硬件无关机械臂接口、对称抓取合成、闭环控制器、H.264 HUD 录制与 `ycbv/test_all` 连续视频重制 | [`src/robot/`](../src/robot/)、[`src/scripts/run_closed_loop_sim.py`](../src/scripts/run_closed_loop_sim.py)、[`src/scripts/render_ycbv_test_all_demo.py`](../src/scripts/render_ycbv_test_all_demo.py) | ✅ 已生成 `demo_1_ycbv_test_all_streamsym_vs_baseline.mp4`（`512` 帧，`24.1 MiB`，定性演示专用）与 `demo_2_complex_objects_closed_loop.mp4` |
| **M4（图表、文档与 IEEEtran 论文）** | 4 张出版级插图（PDF+PNG）、`README.md` 更新与 `iros2027_streamsym6d.tex` TinyTeX 编译 | [`src/scripts/generate_paper_figures.py`](../src/scripts/generate_paper_figures.py)、[`paper/iros2027_streamsym6d.tex`](../paper/iros2027_streamsym6d.tex)、[`paper/build.py`](../paper/build.py) | ✅ 已完成并保持 `paper/free6d*.tex` 零修改 |

---

## 二、M1 微基准核心实测数据（全部来自 RTX 3090 最新日志）

### 1. 方向 A：Stage 1 加速、流式记忆追踪与 Stage 2 批处理（[`bench_direction_ab.json`](../outputs/next_m1_m4/bench_direction_ab.json)）

- **Stage 1（12 帧/数据集单帧关键帧加速）**：
  - `ycbv`：`1964.69 ms (0.51 FPS)` → `FastGPU-AMG-32 BF16` **`824.24 ms (1.21 FPS, 100.0% 召回)`** → `FastGPU-AMG-16-L BF16` **`324.34 ms (3.08 FPS, 6.06×, 100.0% 召回)`** → `FastGPU-AMG-16-S + RoI` **`204.94 ms (4.88 FPS, 9.59×, DINOv3 描述符 316.79→28.33 ms)`**。
  - `tless`：`2158.60 ms (0.46 FPS)` → `FastGPU-AMG-16-L BF16` **`388.45 ms (2.57 FPS, 5.56×, 92.11% 召回)`** → `FastGPU-AMG-16-S + RoI` **`206.10 ms (4.85 FPS, 10.47×, 描述符 582.69→28.49 ms)`**。
  - `icbin`：`1970.90 ms (0.51 FPS)` → `FastGPU-AMG-16-L BF16` **`345.22 ms (2.90 FPS, 5.71×)`** → `FastGPU-AMG-16-S + RoI` **`204.08 ms (4.90 FPS, 9.66×, 描述符 380.98→28.37 ms)`**。
- **连续视频流追踪（YCB-V Scene 000048，25 帧）**：
  - `M1_sam2T_dinoB336_rgbd`（单目标机械臂抓取伺服）：SAM2 跟踪 `27.79 ms` + 位姿更新 `34.56 ms` = **`62.35 ms`（整体 `16.04 Hz`，热跟踪 `47.20 ms / 21.19 Hz`）**，`AR_mssd = 81.60%`，`AR_mspd = 63.20%`，`|Z| med = 0.24%`。
  - `M1_sam2T_dinoB336_rgb`（单目标纯 RGB）：`27.79 + 29.74 = 57.53 ms`（整体 **`17.38 Hz`**，热跟踪 **`22.01 Hz`**），`AR_mssd = 13.60%`，`|Z| med = 7.91%`。
  - `M5_sam2T_dinoB336_rgbd`（5 物体同时追踪）：`69.82 + 137.13 = 206.95 ms`（整体 **`4.83 Hz`**，热跟踪 `140.56 ms / 7.11 Hz`），`maskIoU = 0.8245`，`AR_mssd = 70.56%`，`AR_mspd = 63.84%`，`|Z| med = 0.30%`。
  - `M5_sam2S_dinoL448_rgbd`：`455.24 ms`（`2.20 Hz` 整体 / `3.59 Hz` 热跟踪），`AR_mssd = 73.12%`，`MSSD@0.1 = 68.80%`，`|Z| med = 0.39%`。
  - `M5_sam2L_dinoL448_rgb`：`476.09 ms`（`2.10 Hz` 整体 / `3.20 Hz` 热跟踪），`AR_mssd = 33.04%`，`AR_mspd = 61.44%`，`|Z| med = 4.91%`。
- **Stage 2 批处理与多线程 EPnP**：
  - CPU EPnP-RANSAC 耗时降低 **`4.92×–5.56×`**（`ycbv 163.8→33.2 ms`、`tless 164.7→33.5 ms`、`icbin 591.3→106.3 ms`）；`dirA_batched_refine` 总位姿耗时降至 `ycbv 1097.0 ms`（原 `1587.6 ms`）、`tless 1058.0 ms`（原 `1529.9 ms`）、`icbin 2497.5 ms`（原 `3987.6 ms`），纯 RGB `AR_mean2` 全面提升（`ycbv 58.03→58.89`、`tless 52.63→53.96`、`icbin 42.08→44.20`）。

### 2. 方向 B：对称物体与深度-轮廓解耦（[`bench_direction_ab.json`](../outputs/next_m1_m4/bench_direction_ab.json)）

- **YCB-V 子集（63 图 / 316 实例，含 27 例 `obj 16`）**：
  - `baseline_coarse`：`477.7 ms`，`AR_mssd = 45.19%`，`MSSD@0.1 = 12.19%`，对称组 `depth_dom_frac = 46.94%`（`z_signed = +8.22%`），`obj 16 AR_mssd = 10.37%`。
  - `baseline_refine`：`1587.6 ms`，`AR_mssd = 46.16%`，`MSSD@0.1 = 9.69%`，对称组 `depth_dom_frac = 59.18%`（`z_signed = +9.45%`, `|Z| = 10.33%`），`obj 16 AR_mssd = 4.81% (z_signed = +11.98%)`。
  - `dirAB_rgb_decoupled_zlock`：`1117.1 ms`，`AR_mssd = 47.50%`，`MSSD@0.1 = 12.19%`，对称组 `depth_dom_frac = 57.14%`（`z_signed = +9.62%`）。
  - **`dirAB_rgbd_decoupled`**：`1320.4 ms`，**`AR_mssd = 85.81% (+39.65 pp)`**，**`MSSD@0.1 = 82.19% (+72.50 pp)`**，对称组 **`depth_dom_frac = 0.0%` (`z_signed = -0.02%`, `|Z| = 0.19%`)**，**`obj 16 AR_mssd = 86.67% (+81.86 pp, z_signed = +0.02%)`**。
- **T-LESS 子集（35 图 / 173 实例）**：`AR_mssd` **`44.38% → 59.91% (+15.53 pp)`**，`MSSD@0.1` **`27.19% → 57.60% (+30.41 pp)`**。
- **IC-BIN 子集（20 图 / 238 实例）**：`AR_mssd` **`35.59% → 51.68% (+16.09 pp)`**，`MSSD@0.1` **`10.08% → 37.39% (+27.31 pp)`**。

### 3. 方向 C：高反光金属与无纹理工业件（[`bench_direction_c.json`](../outputs/next_m1_m4/bench_direction_c.json)）

- **C1 YCB-V 高反光组（`n_images=74`，3 光照建库 `onboard_3rig_s = 10.89 s`）**：
  - `baseline_refine`：总 `AR_mean2 = 57.62%`，非金属 `64.58%`，`obj17_scissors AR_mssd = 16.90%` / `AR_mspd = 35.52%`。
  - `dirC_highlight_thin`（无门控直接启用）：总 `56.16%`，非金属 `63.44%`，`obj17` 降至 `14.14%`。
  - **`dirC_selective_gated`（选择性门控）**：总 `AR_mean2 = 59.06%`，非金属 `64.96%`（无退化），`obj17_scissors` 提升至 **`AR_mssd = 23.45% (+6.55 pp / +38.8% rel)`**、**`AR_mspd = 41.38% (+5.86 pp)`**。
- **C2 ITODD 金属灰度子集（`30` 图 / `132` GT 掩码）**：高光色调压缩与面积上限门控彻底清除全帧背景板假阳（**`17 → 0`**），保持 `71.21%` 总召回率及 `60.47%` 高光召回率。
- **C3 T-LESS 形状重排消融（`n=137`）**：`cls_only_top1 = 72.99%` vs. `cls_plus_shape_top1 = 71.53%`，确认默认禁用形状重排。

### 4. 方向 D：不确定性校准、纯 RGB 多视角 NBV 与复杂 CAD（[`bench_direction_d.json`](../outputs/next_m1_m4/bench_direction_d.json)）

- **免训练不确定性校准**：
  - T-LESS（`n=175`）：**`AUROC = 0.8316`**，Spearman `0.6190`，高置信成功率 `65.03%` vs. 不确定 `3.12%`（**`20.8×` 区分度**）。
  - YCB-V（`n=213`）：**`AUROC = 0.7232`**，Spearman `0.5469`，高置信 `36.98%` vs. 不确定 `4.76%`（`7.8×`）。
- **纯 RGB 多视角 NBV 位姿图融合（真实 BOP 外参，零深度）**：
  - **T-LESS（`n=175`）**：1 视角 `60.17% (11.29 mm)` → 2 视角 **`77.66% (2.29 mm)`** → 3 视角 **`84.40% (+24.23 pp, 1.70 mm)`**，`MSSD@0.1: 43.43%→83.43%`，`Sym<15°: 75.43%→86.86%`，失败恢复率 **`10/31 (32.26%)`**。
  - **YCB-V（`n=213`）**：1 视角 `52.49% (28.66 mm)` → 2 视角 **`71.03% (11.83 mm)`** → 3 视角 **`75.92% (+23.43 pp, 11.83 mm)`**，`MSSD@0.1: 16.90%→44.60%`，`Sym<15°: 84.04%→90.14%`，失败恢复率 **`7/20 (35.00%)`**。
- **5 件自定义复杂 CAD + `+2.5 mm` 翘曲公差件（全量建库 `6.54 s`）**：
  - `trapezoidal_pipe` (`3/3`)：`0.40°` sym rot / `1.47 mm` trans / `1.00 mm` Z / `780.7 ms`
  - `flange_3dprint` (`3/3`)：`22.33°` sym rot / `1.24 mm` trans / `0.53 mm` Z / `572.4 ms`
  - `l_bracket_3dprint` (`2/3`)：`1.49°` sym rot / `0.69 mm` trans / `0.22 mm` Z / `442.0 ms`
  - `l_bracket_tolerant_2.5mm` (`2/3`)：`6.11°` sym rot / `1.11 mm` trans / `0.48 mm` Z / `437.2 ms`
  - `specular_coupling` (`3/3`)：`5.14°` sym rot / `0.81 mm` trans / `0.47 mm` Z / `493.8 ms`
  - `small_precision_block` (`1/2`)：`4.58°` sym rot / `0.36 mm` trans / `0.34 mm` Z / `381.1 ms`

---

## 三、M2 BOP'23 全量双赛道评测与文献基线对比（[`master_bop23_results.md`](../outputs/next_bop23/master_bop23_results.md)）

> **评测口径说明**：BOP'23 7 个核心数据集中，`LM-O`、`T-LESS`、`TUD-L`、`IC-BIN`、`YCB-V`（共 2,850 图 / 14,377 实例）具有公开测试真值，记为 **5-ds GT Mean**；`HB` 与 `ITODD`（共 1,021 图 / 4,671 实例）无公开测试真值（StreamSym 本地记为 `N/A`，文献方法另有 BOP 官方服务器 **7-ds BOP Mean**）。单视角方法与 Dir-D 多视角方法分表报告。

### 1. 5-GT 完整数据集双赛道汇总与逐数据集明细

| 方法 | 赛道 | 5-ds AR (%) | VSD (%) | MSSD (%) | MSPD (%) | Segm AP (%) | Stage-1 (s) | Pose (s) | Total (s) | FPS | 相对 `free6drefine` 加速 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `free6d` | Pure-RGB | 45.62 | 36.26 | 41.78 | 58.82 | 47.22 | 1.4077 | 0.6194 | 2.0271 | 0.4933 | 1.686× |
| `free6drefine` | Pure-RGB | 50.70 | 41.84 | 47.28 | 63.02 | 47.22 | 1.4077 | 2.0104 | 3.4181 | 0.2926 | 1.000× |
| **`streamsymrgb`** | Pure-RGB | **50.26** | 41.09 | 46.70 | 62.99 | **47.25** | **0.9039** | **1.3718** | **2.2757** | **0.4394** | **1.502×** |
| **`streamsymrgbd`** | RGB-D | **63.17** | **59.15** | **65.57** | **64.80** | 47.25 | **0.9039** | 1.6205 | **2.5244** | **0.3961** | **1.354×** |

- **RGB-D 相对 Pure-RGB 增益**：`+12.91 pp` AR（`VSD +18.06 pp`, `MSSD +18.86 pp`, `MSPD +1.81 pp`）；相对 `free6drefine` 提升 **`+12.47 pp`** AR 且提速 **`1.354×`**。
- **逐数据集 BOP19 AR (%)**：
  - `LM-O`：`free6d` 42.20 / `free6drefine` 47.10 / `streamsymrgb` **48.32** / `streamsymrgbd` **57.75**
  - `T-LESS`：`free6d` 45.30 / `free6drefine` 49.60 / `streamsymrgb` 48.99 / `streamsymrgbd` **59.93**
  - `TUD-L`：`free6d` 50.30 / `free6drefine` 58.80 / `streamsymrgb` 56.87 / `streamsymrgbd` **70.51**
  - `IC-BIN`：`free6d` 34.10 / `free6drefine` 38.90 / `streamsymrgb` 38.07 / `streamsymrgbd` **48.23**
  - `YCB-V`：`free6d` 56.20 / `free6drefine` 59.10 / `streamsymrgb` 59.06 / `streamsymrgbd` **79.44**
- 本地 `free6d` / `free6drefine` 复测与 `docs/bop_website_scores/` 官方归档分数（`#1830`, `#1831`）最大绝对差异为 **`0.000e+00`**。

### 2. 主流文献与 BOP 榜单基线横向对比（分赛道）

- **Table A（2D 分割，COCO Segm AP %）**：
  - Pure-RGB：CNOS (SAM+DINOv2, Pyrender `38.4` 5-ds / `36.1` 7-ds；FastSAM+BP `42.4` / `41.2`)、SAM-6D ISM (FastSAM sem `42.3` / `41.2`；SAM sem `44.9` / `44.0`)、Free6D (`47.22` 5-ds / `46.0` 7-ds, `1.41/1.37 s`)、**StreamSym-6D Pure-RGB Stage-1 (`47.25` 5-ds, `0.90 s`)**。
  - RGB-D 参考（非纯 RGB 同条件）：SAM-6D ISM (SAM Full `48.8` 5-ds / `48.1` 7-ds)。
- **Table B（纯 RGB 赛道 6D 位姿 BOP19 AR %，Single-View）**：
  - 免训练方法：ZS6D (`21.0/29.8/--/--/32.4`)、FoundPose coarse (`37.8` 5-ds / `37.2` 7-ds, `1.70 s`)、FoundPose+FM (`42.8` / `42.6`)、Pos3R (`39.6` / `39.5`, `1.40 s`)、Free6D coarse `#1830` (`45.6` / `44.6`, `2.03/1.93 s`)、Free6D refine `#1831` (`50.7` / `50.0`, `3.42/3.18 s`)、**StreamSym-6D Pure-RGB (`50.3` 5-ds, `2.28 s` 5-ds / `2.16 s` 7-ds)**。
  - 合成位姿监督精炼参考（非免训练）：MegaPose 5-hyp (`55.7` / `54.7`, `47.4 s`)、GenFlow (`57.1` / `57.0`, `20.9 s`)、FoundPose+MegaPose (`58.2` / `56.8`, `11.2 s`)、Pos3R+MegaPose (`58.6` / `57.3`, `8.0 s`)、GigaPose+MegaPose (`58.9` / `57.9`, `7.3 s`)、FoundPose+FM+MegaPose (`60.8` / `59.6`, `20.5 s`)、GigaPose+GenFlow (`60.5` / `60.5`, `10.64 s`)。
- **Table C（RGB-D 赛道 6D 位姿 BOP19 AR %，Single-View）**：
  - 监督/混合基线：MegaPose-RGBD (`63.9` / `62.8`, `~34 s`)、SAM-6D FastSAM (`66.5` / `66.2`, `1.43 s`)、SAM-6D SAM (`71.0` / `70.4`, `4.37 s`)、GenFlow-MultiHypo16 (`67.7` / `67.4`, `34.58 s`)、FoundationPose (`73.3` / `72.6`, `~1.3 s/obj`)、ZeroPose (`53.8` 7-ds)。
  - 免训练基线：FreeZe no-ref (`66.4` / `65.7`)、FreeZe +SAR/ICP CNOS (`70.0` / `69.3`, `2.72 s`)、FreeZeV2 CNOS (`72.8` / `71.1`, `1.50 s`)、FreeZeV2.1 Ensemble (`83.6` / `83.3`, `21.71 s`)、**StreamSym-6D RGB-D (`63.2` 5-ds, `YCB-V 79.4`, `T-LESS 59.9`, `2.52 s` 5-ds / `2.40 s` 7-ds)**。

### 3. HB & ITODD 全量推理诊断（1,021 图，无公开 Pose 真值）与 7 数据集耗时汇总

| 数据集 | 方法 | 有效 Stage-1 Recall@0.5 | BG-Slab Raw | BG-Slab FP | High-Glare Recall@0.5 | Est/Inst | Fallbacks | Total (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HB (300 图) | `free6d` / `free6drefine` | 81.61% | 23 | 23 | 72.80% | 86.63% | 0 | 1.92 / 2.99 |
| HB (300 图) | `streamsymrgb` / `streamsymrgbd` | 81.31% | 25 | **0** | 72.21% | 86.87% | 0 | **2.21** / **2.30** |
| ITODD (721 图) | `free6d` / `free6drefine` | 71.88% | 420 | 420 | 68.39% | 67.28% | 1 | 1.45 / 2.08 |
| ITODD (721 图) | `streamsymrgb` / `streamsymrgbd` | 69.94% | 241 | **0** | 67.65% | 66.66% | **0** | **1.56** / **1.88** |
| **HB+ITODD 合计/均值** | `free6drefine` vs `streamsymrgb` / `rgbd` | 76.74% vs 75.62% | 443 vs 266 | **443 → 0** | 70.59% vs 69.93% | -- | 1 → **0** | 2.53 vs **1.89 / 2.09** |

- **7 数据集全量平均耗时 / FPS**：`free6d` (`1.9285 s / 0.5185 FPS`)、`free6drefine` (`3.1655 s / 0.3159 FPS`)、`streamsymrgb` (**`2.1642 s / 0.4621 FPS`**, `1.463×` 提速)、`streamsymrgbd` (**`2.4010 s / 0.4165 FPS`**, `1.318×` 提速)。

### 4. Dir-D 多视角融合（完整 YCB-V & T-LESS，`is_multiview=True`）

- **Pure-RGB (`dirdmvrgb`)**：2-ds Mean AR 从 `54.02% → 57.07%` (**`+3.04 pp`**，`YCB-V 59.06% → 61.92%`, `T-LESS 48.99% → 52.21%`，`MSSD +5.06 pp`)，耗时 `2.29 s/img` (`20.29%` 多视角融合率)。
- **RGB-D (`dirdmvrgbd`)**：2-ds Mean AR 从 `69.68% → 70.07%` (`+0.39 pp`，`T-LESS 59.93% → 62.91%`, `+2.98 pp`，`MSSD +1.15 pp`, `MSPD +1.42 pp`)，耗时 `2.88 s/img` (`22.90%` 融合率)。

### 5. `T-LESS` & `YCB-V` 全量逐步消融链（1,900 图）与 M2.1 步长对照

| 方法 | 说明 | T-LESS AR | YCB-V AR | 2-ds Mean AR | VSD | MSSD | MSPD | Stage-1 (s) | Pose (s) | Total (s) | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `free6d` | 原版 Free6D (coarse) | 45.30 | 56.20 | 50.75 | 42.40 | 46.45 | 63.35 | 1.4522 | 0.4734 | 1.9256 | 0.5193 |
| `free6drefine` | 原版 Free6D (refine) | 49.60 | 59.10 | 54.35 | 46.05 | 49.55 | 67.40 | 1.4522 | 1.5445 | 2.9967 | 0.3337 |
| `dirabatched` | 仅 Dir-A 批处理精炼 | 49.56 | 59.02 | 54.29 | 45.94 | 49.40 | 67.54 | 0.9389 | 1.2737 | 2.2126 | 0.4520 |
| `dirabrgb` | Dir-A+B (-Dir-C) | 49.56 | 59.02 | 54.29 | 45.94 | 49.40 | 67.54 | 0.9389 | 1.2983 | 2.2372 | 0.4470 |
| `streamsymrgb` | Dir-A+B+C (Pure-RGB) | 48.99 | 59.06 | 54.02 | 45.68 | 49.31 | 67.08 | 0.8837 | 1.1259 | 2.0097 | 0.4976 |
| **`streamsymrgbd`** | **Dir-A+B+C (RGB-D)** | **59.93** | **79.44** | **69.68** | **67.78** | **72.18** | **69.10** | 0.8837 | 1.3621 | 2.2459 | 0.4453 |

- **M2.1 步长对照（`dirabcrgb` 相对 `dirabrgb`，`is_strided_subset=True`）**：
  - `T-LESS (stride=4, 250 图)`：Stage-1 Recall@0.5 `+0.36 pp`，高光召回 **`+2.35 pp`**，BG-Slab FP **`-51`**，AR `-0.15 pp`。
  - `YCB-V (stride=5, 180 图)`：BOP19 AR `+0.03 pp`，高光 `-0.20 pp`。
  - `ITODD (stride=7, 103 图)`：BG-Slab FP **`-63`**。

---

## 四、闭环仿真场景 1–4 与 M3 `ycbv/test_all` 演示视频重制

### 1. 闭环机械臂仿真场景 1–4（[`closed_loop_sim_results.json`](../outputs/next_m1_m4/closed_loop_sim_results.json)）

- **场景 1（`trapezoidal_pipe` ±42 mm 动态推扰）**：开环 `0.0%` 成功（`45.61 mm` 误差） vs. 闭环 **`50.0%`** 成功（`10.21 mm` 位置误差、`7.44 mm` Z 误差、平均 `4.5` 次重规划、感知 `198.9 ms`）。
- **场景 2（`flange_3dprint` 对称轨道抓取）**：引入 `C_6` 对称轨道选优后腕部平均旋转从 **`85.6° → 25.9°`**（降幅 `59.7°`），`Z <= 6 mm` 精准率 `16.67%`。
- **场景 3（`specular_coupling` 10 角度强光扫射）**：检出率 **`100.0%`**，中位对称旋转误差 **`3.30°`**，平移误差 **`0.45 mm`**。
- **场景 4（`l_bracket_3dprint_tolerant_2.5mm` 主动 NBV）**：`success=True`（`0` 次 NBV 移动），位置误差 **`1.33 mm`**，Z 误差 **`0.41 mm`**，旋转误差 **`5.0°`**，感知 `544.6 ms`。
- *说明：实物真机实验不在本次执行范围内，未填入任何伪造真机表格。*

### 2. M3 `ycbv/test_all` 演示视频重制（仅定性可视化，严禁计入定量评测）

- **输出文件**：[`outputs/next_m1_m4/videos/demo_1_ycbv_test_all_streamsym_vs_baseline.mp4`](../outputs/next_m1_m4/videos/demo_1_ycbv_test_all_streamsym_vs_baseline.mp4)
- **视频规格**：`512` 帧，`1280×616`（52 px 顶栏 + 480 px 双画面 + 84 px HUD 底栏），`25 fps`，H.264 `yuv420p`，`24.1 MiB`（`20.48 s`），涵盖连续片段 `000048:1601..1850`（4 物体）与 `000059:151..400`（6 物体遮挡杂乱场景）。
- **严格隔离声明**：`/home/work/jianyu/Pose-Pipeline/datasets/ycbv/test_all` 仅用于连续帧定性可视化对比与论文定性插图 `fig_qualitative_demo.{pdf,png}`（抽取关键帧 `[0, 120, 320, 420]`），其帧内任何 HUD 遥测数字不作为任何 BOP 定量对比指标。

---

## 五、全部实验一键复现命令

```bash
# 1. 全量纯 CPU 单元测试（111 项）与脚本语法检查
/home/work/miniforge3/envs/free6d/bin/python -m unittest discover -s tests -v
bash -n src/scripts/*.sh

# 2. 生成 5 件复杂 CAD（.ply + 可 3D 打印 .stl）及 +2.5 mm 公差变形件
/home/work/miniforge3/envs/free6d/bin/python -m src.scripts.generate_complex_objects --out_dir assets/complex_objects

# 3. 运行方向 A+B / C / D 真实 GPU 微基准
/home/work/miniforge3/envs/free6d/bin/python -m src.scripts.bench_direction_ab --out outputs/next_m1_m4/bench_direction_ab.json
/home/work/miniforge3/envs/free6d/bin/python -m src.scripts.bench_direction_c  --out outputs/next_m1_m4/bench_direction_c.json
/home/work/miniforge3/envs/free6d/bin/python -m src.scripts.bench_direction_d  --out outputs/next_m1_m4/bench_direction_d.json

# 4. 运行 BOP'23 双赛道全量推理与评测（示例：ycbv；GPU 任务经 flock 串行）
TRACK=rgb  MODE=dirabcrgb  METHOD=streamsymrgb  bash src/scripts/run_next_bop_dataset.sh ycbv
TRACK=rgbd MODE=dirabcrgbd METHOD=streamsymrgbd bash src/scripts/run_next_bop_dataset.sh ycbv

# 5. 校验 BOP'23 权威汇总真值（0.000e+00 偏差）
/home/work/miniforge3/envs/free6d/bin/python -m src.scripts.build_master_bop23_results --check-only

# 6. 运行闭环仿真并生成视频 2
/home/work/miniforge3/envs/free6d/bin/python -m src.scripts.run_closed_loop_sim --out_dir outputs/next_m1_m4

# 7. 重制 YCB-V test_all 连续帧对比视频（需要 GPU + EGL）
unset DISPLAY && PYOPENGL_PLATFORM=egl flock /tmp/free6d_gpu.lock \
  /home/work/miniforge3/envs/free6d/bin/python -m src.scripts.render_ycbv_test_all_demo

# 8. 生成论文 4 张插图并编译 IEEEtran PDF
/home/work/miniforge3/envs/free6d/bin/python -m src.scripts.generate_paper_figures --out-dir paper/figures
/home/work/miniforge3/envs/free6d/bin/python paper/build.py --streamsym
```
