<div align="center">

<h1>Free6D: Training-Free Object Localisation and 6D Pose Estimation with Vision Foundation Models</h1>

<p><b>Author:</b> <a href="https://scholar.google.com/citations?user=b6qSMLwAAAAJ&hl=en">Jianyu Zhao</a></p>

<p>
<img alt="training-free" src="https://img.shields.io/badge/training--free-zero--shot-2ea44f">
<img alt="SAM 2.1" src="https://img.shields.io/badge/SAM-2.1-0467DF">
<img alt="DINOv3 ViT-L/16" src="https://img.shields.io/badge/DINOv3-ViT--L%2F16-7B61FF">
<img alt="PyTorch 2.8" src="https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white">
<img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow">
</p>

<p>
<img src="media/free6d_teaser.jpg" width="100%" alt="Free6D on a BOP test image: RGB image, localisation, 6D pose"><br>
<sub>A YCB-V test image, its SAM 2.1 masks labelled by DINOv3, and the CAD models rendered at the estimated 6D poses with their 3D boxes.</sub>
</p>

</div>

Free6D localises unseen objects in a single RGB image and estimates their 6D pose from a CAD model
alone. It runs on two frozen vision foundation models, **SAM 2.1** (Hiera-L) and **DINOv3**
(ViT-L/16): nothing is trained or fine-tuned, no depth image is used, and a new object is onboarded
by rendering 42 views of its CAD model.

| Stage | Output | How |
|---|---|---|
| Onboarding (once per object) | 42 templates | pyrender views of the CAD model; DINOv3 class token and patch features of every view |
| Localisation | instance masks, boxes, object identities | SAM 2.1 mask proposals, matched to the templates with the DINOv3 class token |
| 6D pose | rotation and translation of every instance | DINOv3 patch features matched to the same templates, 2D-3D correspondences, PnP-RANSAC |
| Refinement (optional) | refined poses, still training-free | render-and-compare with DINOv3 features |

One DINOv3 backbone tells which object a mask shows (class token) and how it is posed (patch tokens),
and both stages share the same 42 templates.

## 📊 Results

Evaluated on the seven BOP'23 core datasets (LM-O, T-LESS, TUD-L, IC-BIN, ITODD, HB, YCB-V), BOP'19
test targets, and verified on the official BOP evaluation server
([`free6d`](https://bop.felk.cvut.cz/method_info/1830/),
[`free6d(refine)`](https://bop.felk.cvut.cz/method_info/1831/); single RTX 3090). All 21 official
score files are archived in `docs/bop_website_scores/`.

- **Localisation.** Mean 2D segmentation AP **46.0** over the seven datasets with pyrender templates
  (local amodal bbox AP **41.3** over the five datasets with public GT), against 36.1 (pyrender
  templates) and 40.4–41.2 (BlenderProc templates) for CNOS; see
  [Localisation results](#localisation-results).
- **6D pose.** Mean average recall (BOP AR) over the seven datasets: **44.6** with PnP alone and
  **50.0** with the training-free refinement, against 37.2 for FoundPose and 39.5 for Pos3R
  (both training-free, without refinement); see [Pose results](#pose-results).
- **Speed.** About 1.4 s per image for the localisation, plus about 0.1 s per object for the pose
  (0.3 s with refinement).

## 🧩 Method

Input: an RGB image, the camera intrinsics and the CAD models of the objects to find. Output: for
every instance a mask, a box, the object identity, a confidence and the 6D pose.

```
CAD model ──pyrender──▶ 42 templates ──DINOv3──▶ class tokens + patch features with 3D coords
                                                     │
RGB image ──SAM 2.1──▶ mask proposals ──DINOv3 class token──▶ matching ──▶ masks + identities
                                                     │
masked crop (4 rotations) ──DINOv3 patch tokens──▶ mutual nearest neighbours ──▶ 2D-3D matches
                                                     │
              EPnP-RANSAC ──▶ pose ──(optional)──▶ render, compare DINOv3 features, re-match
```

<details><summary>Click to expand</summary>

### Stage 0: onboarding (once per object)

1. **Templates.** The CAD model is rendered with pyrender from 42 viewpoints (level-0 icosphere, about
   32 degrees between neighbours, camera at 0.4 m, black background, one in-plane orientation per
   viewpoint).
2. **Descriptors for localisation.** Each template is cropped to its foreground, padded to a square and
   resized to 224x224; the DINOv3 class token (1024-d) is its descriptor.
3. **Template bank for pose**, from the same templates. Each one is cropped to a square (1.1 x the
   longer side of its foreground box) and resized to 448x448 with the background zeroed; the patch
   tokens of block 19 (0-based, of 24) of DINOv3 ViT-L/16 give 28x28 = 784 L2-normalised features. A
   depth map rendered at the template pose is back-projected to model coordinates and averaged over the
   foreground pixels of each patch, so every patch carries a 3D model coordinate. Patches with less
   than half of their pixels on the object are not used.
4. **Sharing rule.** The pose stage reuses the localisation templates. It renders its own (the same 42
   viewpoints, camera fitted to the object) only for objects whose templates are cut by the image
   border (objects too large for the fixed 0.4 m distance) or do not agree with a re-rendering of the
   CAD model (mean mask IoU below 0.9). On the BOP'23 core datasets 104 of the 108 objects share
   their templates.

### Stage 1: localisation

1. **Proposals.** The image is resized to 640 px width and SAM 2.1 generates class-agnostic masks
   (32x32 point grid, `pred_iou_thresh` 0.8, `stability_score_thresh` 0.85, box NMS 0.7); proposals
   with bounding-box area at most 0.25% of the image area (`0.05**2`) or mask area at most 0.03% of
   the image area are dropped.
2. **Descriptors.** Each proposal is masked, cropped, padded to a square and resized to 224x224; its
   DINOv3 class token is compared with those of the templates.
3. **Matching.** Cosine similarity with the 42 templates of every object, aggregated as the mean of the
   5 best templates (the scoring rule of CNOS). A proposal is assigned to the object with the
   highest score and rejected below 0.15; per-object NMS at IoU 0.25, at most 100 instances per image.

### Stage 2: 6D pose (per detected instance)

1. **Query features.** The mask is cropped to a square (1.1 x the longer box side), resized to 448x448
   with the background zeroed, and fed to DINOv3 in four orientations (0, 90, 180 and 270 degrees):
   DINOv3 patch features are not invariant to in-plane rotation and the templates hold a single
   in-plane orientation per viewpoint. Patches with at least half of their pixels on the mask are kept.
2. **Matching.** For each of the 4 orientations and each of the 42 templates, mutual nearest neighbours
   (cosine similarity) between query and template patches. An (orientation, template) pair is scored
   by the sum of the similarities of its mutual matches; the 5 best pairs are kept.
3. **PnP.** Each kept pair gives 2D-3D correspondences (query patch centre mapped back to the
   un-rotated crop, model coordinate of the matched template patch): EPnP + RANSAC (400 iterations,
   20 px reprojection threshold in the 448 px crop), then Levenberg-Marquardt on the inliers. The
   hypothesis with the most inliers is kept. With fewer than 8 inliers the pose falls back to the
   rotation of the best template, placed from the size and position of the crop.
4. **Optional refinement, still training-free** (`--n_hyp 3 --refine_iters 2`). The 3 hypotheses with
   the most inliers are rendered in the camera of the query crop and scored by the agreement of the
   DINOv3 features of rendering and query at identical patch positions. Each hypothesis is refined up
   to twice: query and rendering are re-matched (mutual nearest neighbours within 0.35 of the crop
   size), PnP is solved with the 3D coordinates of the rendering, and an update is kept only if the
   score increases. The best-scoring pose is returned.

The confidence of a pose is the localisation score of its mask; the reported time per image is the
localisation time plus the pose time.

Three design choices matter most (see [Ablations](#ablations-ycb-v-subset)): the query is fed in four
orientations instead of adding in-plane rotated templates, the patch features come from an
intermediate block (19) instead of the last one, and both stages share the 42 templates.

</details>

## 📁 Layout

Two entry points, `run_inference.py` (localisation) and `run_pose.py` (6D pose); the Hydra configs are in
`configs/`, the code in `src/`. SAM 2, DINOv3 and `bop_toolkit` are cloned next to them during setup.

<details><summary>Click to expand</summary>

```
configs/
  inference_custom.yaml            # custom inference entry point: composes `user` and `model`
  run_inference.yaml               # BOP inference entry point (+ machine, data)
  render.yaml                      # BOP template rendering
  user/default.yaml                # paths to sam2_repo / dinov3_repo / BOP root dir
  machine/local.yaml, machine/trainer/local.yaml  # pytorch-lightning 2.x Trainer (bf16-mixed)
  data/bop.yaml                    # BOP datasets table, query / template dataloaders
  model/free6d.yaml                # stage composition, post-processing, onboarding (templates)
  model/segmentor_model/sam2.yaml  # SAM2 config, checkpoint, proposal thresholds
  model/descriptor_model/dinov3.yaml
run_inference.py                   # BOP: SAM2 + DINOv3 on a test split -> BOP-format json
run_pose.py                        # BOP: 6D pose of the detections (DINOv3 patch matching + PnP) -> BOP'19 csv
src/
  dataloader/base_bop.py           # base BOP dataset reader (scene discovery, image dir resolution)
  dataloader/bop.py                # BOP test images (test_targets) and pyrender templates
  dataloader/bop_pbr.py            # BlenderProc4BOP (train_pbr) template selection
  model/sam2.py                    # SAM2 automatic mask generator (wrapper)
  model/dinov3.py                  # DINOv3 descriptor wrapper
  model/detector.py                # two-stage container, template matching, BOP test_step
  model/utils.py, model/loss.py    # Detections structure, similarity
  poses/                           # template viewpoints and pyrender rendering
  pose/features.py                 # 6D pose: dense DINOv3 patch features (intermediate block)
  pose/templates.py                # 6D pose: template bank, patch features + 3D coordinates of the 42 views
  pose/render.py                   # 6D pose: pyrender renderer for arbitrary poses / intrinsics
  pose/matching.py, pose/pnp.py    # 6D pose: mutual nearest neighbours, EPnP-RANSAC, fallback pose
  pose/estimator.py                # 6D pose: per-image estimation, optional render-and-match refinement
  pose/geometry.py, pose/bop_io.py # 6D pose: crop / patch geometry, BOP targets / csv / quick recalls
  scripts/render_custom.sh         # custom step 1: render templates
  scripts/run_inference_custom.sh  # custom step 2: run inference
  scripts/inference_custom.py
  scripts/render_template_with_pyrender.py  # BOP: render templates of a whole dataset
  scripts/download_bop_classic.sh  # BOP: download + unzip the BOP'23 core datasets
  scripts/download_train_pbr.sh    # BOP: download + extract BlenderProc4BOP train_pbr archives
  scripts/run_bop_dataset.sh       # BOP: templates -> inference -> scores for one dataset (smoke|full)
  scripts/eval_bop_coco.sh         # BOP: COCO AP/AR with bop_toolkit, locally
  scripts/summarize_bop_results.py # BOP: localisation results table
  scripts/run_bop_pose.sh          # BOP: 6D pose -> csv -> scores for one dataset
  scripts/eval_bop_pose.sh         # BOP: VSD / MSSD / MSPD average recalls with bop_toolkit, locally
  scripts/summarize_pose_results.py # BOP: 6D pose results table
  scripts/visualize_results.py     # BOP: figures with the masks and the poses of test images
  scripts/ablate_sam2_ycbv.py      # SAM2 proposal-parameter ablation on a YCB-V subset
  utils/bop_meta.py                # shared BOP dataset metadata (splits, CAD dirs, template sizes, pred filenames)
  utils/                           # bbox / IO / trimesh helpers
tests/                             # CPU unit and config validation tests
docs/bop_website_scores/           # BOP website evaluation scores (ITODD, HB)
media/                             # figures of this README
media/teabox/                      # example CAD model and RGB image
datasets/bop23_challenge/          # BOP datasets, templates and results (not tracked)
sam2_repo/                         # SAM2 upstream repo (cloned during setup, not tracked)
dinov3_repo/                       # DINOv3 upstream repo + weights/ (cloned during setup, not tracked)
bop_toolkit_repo/                  # bop_toolkit (cloned during setup, not tracked)
```

</details>

## 📦 Installation

The environment is managed with mamba, named `free6d`, Python 3.10, PyTorch 2.8 with CUDA 12.8. SAM 2
and DINOv3 are cloned into the repository and used with their public weights; `bop_toolkit` is only
needed for the BOP evaluation.

<details><summary>Click to expand</summary>

```bash
git clone https://github.com/JZhao12/free6d.git
cd free6d
mamba create -n free6d python=3.10
mamba activate free6d
pip install -r requirements.txt
```

Alternatively use `mamba env create -f environment.yml` from the repository root; it reads
`requirements.txt` next to it.

### SAM2

```bash
git clone https://github.com/facebookresearch/sam2.git sam2_repo
pip install -e sam2_repo
wget -P sam2_repo/checkpoints https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
```

> Clone into `sam2_repo`, never into a directory named `sam2/` at the repository root: that would
> shadow the pip-installed `sam2` package.

### DINOv3

```bash
git clone https://github.com/facebookresearch/dinov3.git dinov3_repo
pip install -r dinov3_repo/requirements.txt
mkdir -p dinov3_repo/weights
```

DINOv3 weights must be requested from Meta as described in `dinov3_repo/README.md`; place
`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` in `dinov3_repo/weights/`.

Both repository paths are set in `configs/user/default.yaml`, relative to the repository root:

```yaml
dinov3_repo: ./dinov3_repo
sam2_repo: ./sam2_repo
local_root_dir: ./datasets/bop23_challenge   # BOP datasets / templates / results
```

### bop_toolkit (BOP evaluation only)

`bop_toolkit` pins `numpy<2`, which would downgrade numpy and break `opencv-python` 4.x (`numpy>=2`) in this
environment, so it is installed without its dependencies (only `pypng` is actually missing). The
BOP evaluation uses a `pycocotools` fork that keeps the `ignore` flag of the ground truth:

```bash
git clone --depth 1 https://github.com/thodan/bop_toolkit.git bop_toolkit_repo
pip install --no-deps -e ./bop_toolkit_repo && pip install pypng
pip install --no-deps "git+https://github.com/MartinSmeyer/cocoapi.git#subdirectory=PythonAPI"
```

The 6D pose evaluation (`eval_bop19_pose.py`, VSD error) additionally needs the `vispy` renderer of
`bop_toolkit`: `pip install vispy` (adds `vispy` and `hsluv`, no other package changes). It renders
offscreen through EGL; `src/scripts/run_bop_pose.sh` unsets `DISPLAY` for it.

</details>

## 🚀 Usage

Localise your own object from its CAD model and a single RGB image in two commands: render the
templates, then run the inference. The example uses the tea box in `media/teabox/`.

<p align="center">
<img src="media/teabox/result.jpg" width="80%" alt="Free6D on the tea box example"><br>
<sub>The tea box example: input image (left) and the detected object (right).</sub>
</p>

<details><summary>Click to expand</summary>

Run every command from the repository root with the `free6d` environment active.

```bash
export CAD_PATH=./media/teabox/mesh.obj
export RGB_PATH=./media/teabox/000000.png
export OUTPUT_DIR=./tmp/teabox
# Optional: where the mask is written, defaults to $OUTPUT_DIR/free6d_results/mask.png
# export MASK_PATH=./tmp/teabox/free6d_results/mask.png

bash ./src/scripts/render_custom.sh         # 1. render templates into $OUTPUT_DIR/*.png
bash ./src/scripts/run_inference_custom.sh  # 2. run inference, results in $OUTPUT_DIR/free6d_results/
```

Output files:

| File | Content |
|---|---|
| `free6d_results/templates.png` | Grid of templates fed to DINOv3 |
| `free6d_results/detection.npz` | Detections (boxes, scores, segmentation, ...) |
| `free6d_results/detection.json` | BOP-style flat list, `segmentation` as uncompressed RLE |
| `free6d_results/vis.png` | Input image next to the detection overlay |
| `free6d_results/mask.png` | Merged binary mask of the selected detections (1-bit) |

Calling the Python entry point exposes more options:

```bash
python -m src.scripts.inference_custom \
  --template_dir ./tmp/teabox --rgb_path ./media/teabox/000000.png \
  --num_max_dets 3 --conf_threshold 0.3 --stability_score_thresh 0.8
```

| Option | Default | Meaning |
|---|---|---|
| `--num_max_dets` | 1 | Maximum number of detections to keep |
| `--conf_threshold` | 0.5 | Similarity threshold (`--confg_threshold` kept as backwards-compatible alias) |
| `--stability_score_thresh` | 0.85 | SAM2 proposal stability; the shell script passes 0.8, lower it to 0.5 for small objects. The SAM v1 value 0.97 drops most SAM2 proposals |

Rendering parameters live in `src/scripts/render_custom.sh`: `LIGHTING_ITENSITY` (light intensity)
and `RADIUS` (camera-to-object distance).

</details>

## 🧪 Testing on BOP datasets

Localisation on the seven BOP'23 core datasets: download a dataset, render the templates, run the
inference and score the predictions, with one script or step by step. Everything lives under
`configs/user/default.yaml:local_root_dir` (`./datasets/bop23_challenge`).

<p align="center">
<img src="media/free6d_localisation.jpg" width="100%" alt="Free6D localisation on BOP test images"><br>
<sub>Localisation on test images of the seven BOP datasets: the masks of the detected target objects, one colour per object.</sub>
</p>

<details><summary>Click to expand</summary>

### Quick path: one dataset end to end

```bash
bash src/scripts/download_bop_classic.sh lmo          # no argument = all seven BOP'23 core datasets
bash src/scripts/run_bop_dataset.sh lmo smoke         # 5 images: checks templates -> inference -> scoring
bash src/scripts/run_bop_dataset.sh lmo full          # all BOP'19 test targets
bash src/scripts/download_train_pbr.sh lmo            # BlenderProc4BOP frames (22 GB), then:
RENDERING=pbr bash src/scripts/run_bop_dataset.sh lmo full
python -m src.scripts.summarize_bop_results           # localisation results table
```

`run_bop_dataset.sh` renders the templates if they are missing, runs the inference, validates the
prediction file with `bop_toolkit` and scores it locally. Concurrent invocations serialise their GPU
stages through a file lock (`GPU_LOCK`, default `/tmp/free6d_gpu.lock`). The individual steps are
described below.

### 1. Dataset

`src/scripts/download_bop_classic.sh` fetches `<ds>_base.zip`, `<ds>_models.zip` and the BOP'19 test
archive from the Hugging Face `bop-benchmark` mirror (resumable, archives kept in `datasets/tmp/`)
and unzips them so that the folder looks like:

```
datasets/bop23_challenge/datasets/ycbv/
  test/000048/{rgb,depth,mask,mask_visib,scene_gt.json,scene_gt_info.json,scene_camera.json}   # ycbv_test_bop19.zip
  models/obj_000001.ply ...                                                                        # ycbv_models.zip
  test_targets_bop19.json, camera_*.json                                                           # ycbv_base.zip
```

Only the images listed in `test_targets_bop19.json` are processed (900 for YCB-V). Dataset
specifics are handled automatically: `test_primesense` split for T-LESS and HB, `models_cad` for
T-LESS, 8-bit grayscale `gray/*.tif` for ITODD, and the non-contiguous object ids of LM-O
(`[1, 5, 6, 8, 9, 10, 11, 12]`), which are taken from the template folder names.

### 2. Templates

Two kinds of templates, selected with `model.onboarding_config.rendering_type`:

**pyrender** (default):

```bash
python -m src.scripts.render_template_with_pyrender dataset_name=ycbv   # `all` = seven BOP'23 core datasets
```

Renders the 642 views of the dense sphere for every CAD model into
`datasets/bop23_challenge/datasets/templates_pyrender/ycbv/obj_XXXXXX/` (about 50 s and 470 MB for
YCB-V). The number of views actually used as references is `model.onboarding_config.level_templates`
(0: 42 views, 1: 162, 2: 642); their DINOv3 descriptors are cached next to the templates.

**pbr** (BlenderProc): no rendering; the templates are real frames of the photo-realistic
[BlenderProc4BOP](https://bop.felk.cvut.cz/datasets/) training split of the dataset.

```bash
bash src/scripts/download_train_pbr.sh ycbv   # no argument = all seven; 21-37 GB per dataset
```

Downloads `<dataset>_train_pbr.zip` from the Hugging Face mirror (8 parallel byte-range streams,
resumable) and extracts it to `datasets/bop23_challenge/datasets/<dataset>/train_pbr/` (LM-O uses the
LM archive). At inference time `src/dataloader/bop_pbr.py` picks, for each of the 42 template
viewpoints and each object, the instance of the first 10 scenes (10 x 1000 frames) whose viewing
direction is the closest among the instances that are more than 80% visible; the template is the
frame with the background blacked out by `mask_visib` and cropped to the mask, exactly like a
proposal. The selection is written to `<dataset>/train_pbr_templates_level0.json` and can be
inspected with `python -m src.dataloader.bop_pbr ycbv` (one image grid per object in
`logs/pbr_templates/`). This is the BlenderProc template selection of CNOS, except that the
nearest instance is searched among all candidates instead of a random subset of 5000 of them, which
makes the selection reproducible.

### 3. Inference

```bash
python run_inference.py dataset_name=ycbv
# denser templates
python run_inference.py dataset_name=ycbv model.onboarding_config.level_templates=1
# smoke test on 5 images
python run_inference.py dataset_name=ycbv machine.trainer.limit_test_batches=5
# BlenderProc templates (after download_train_pbr.sh ycbv)
python run_inference.py dataset_name=ycbv model.onboarding_config.rendering_type=pbr
```

Writes one `.npz` per image and the merged BOP-format predictions (COCO results with uncompressed
RLE masks) to
`datasets/bop23_challenge/results/seg_exps/CustomSam2AutomaticMaskGenerator_template_pyrender0_aggavg_5_ycbv.json`
(`_template_pbr0_` with BlenderProc templates). That file can be uploaded to the
[BOP website](https://bop.felk.cvut.cz/) or scored locally:

### 4. Evaluation

```bash
DATASET_NAME=ycbv bash src/scripts/eval_bop_coco.sh \
  datasets/bop23_challenge/results/seg_exps/CustomSam2AutomaticMaskGenerator_template_pyrender0_aggavg_5_ycbv.json
# BlenderProc templates: the method name has to differ (bop_toolkit parses METHOD_DATASET-SPLIT.json)
DATASET_NAME=ycbv bash src/scripts/eval_bop_coco.sh \
  datasets/bop23_challenge/results/seg_exps/CustomSam2AutomaticMaskGenerator_template_pbr0_aggavg_5_ycbv.json free6dpbr
```

The script computes `scene_gt_coco.json` once (`bop_toolkit/scripts/calc_gt_coco.py`), then runs
`eval_bop22_coco.py` for `segm` (BOP 2D segmentation task) and amodal `bbox` (2D detection task).
Scores land in `datasets/bop23_challenge/results/bop_eval/free6d_ycbv-test/scores_bop22_coco_*.json`.

The BOP'19 test archives of ITODD and HB ship no `scene_gt.json`, so these two cannot be scored
locally: `run_bop_dataset.sh` stops after writing the prediction file, which has to be uploaded to
the [BOP website](https://bop.felk.cvut.cz/) for scoring.

### Localisation results

All numbers: BOP'19 test targets, SAM 2.1 Hiera-L proposals (`stability_score_thresh` 0.85), DINOv3
ViT-L/16 descriptors, 42 pyrender templates per object (level 0), `bf16-mixed` (float32 descriptors),
single RTX 3090. All seven datasets are officially evaluated on the BOP evaluation server
([`free6d`](https://bop.felk.cvut.cz/method_info/1830/), submissions `46217`–`46223`, archived in
`docs/bop_website_scores/`). The Free6D row is generated with
`python -m src.scripts.summarize_bop_results`.

#### 2D segmentation AP (BOP'19 test targets, 42 template views)

| Method | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V | Mean |
|---|---|---|---|---|---|---|---|---|
| CNOS (SAM + DINOv2 + Pyrender) | 33.3 | 38.3 | 35.8 | 27.2 | 14.8 | 45.9 | 57.6 | 36.1 |
| CNOS (SAM + DINOv2 + BlenderProc) | 39.6 | 39.7 | 39.1 | 28.4 | 28.2 | 48.0 | 59.5 | 40.4 |
| CNOS (FastSAM + DINOv2 + BlenderProc) | 39.7 | 37.4 | 48.0 | 27.0 | 25.4 | 51.1 | 59.9 | 41.2 |
| Free6D (SAM2 + DINOv3 + Pyrender) | 39.7 | 46.7 | 45.5 | 37.6 | 26.4 | 59.2 | 66.6 | 46.0 |

The first 3 rows are Table 1 of the CNOS paper; the Free6D row reports the official BOP evaluation
server scores ([method 1830](https://bop.felk.cvut.cz/method_info/1830/)).

#### YCB-V: effect of the SAM2 stability threshold

`stab` is `stability_score_thresh` in `configs/model/segmentor_model/sam2.yaml` (default 0.85); the
scores are those of the 2D segmentation task:

| SAM2 stab | AP | AP50 | AP75 | AR100 | time / image |
|---|---|---|---|---|---|
| 0.85 (default) | 65.6 | 87.0 | 76.4 | 72.8 | 1.24 s |
| 0.90 | 65.1 | 86.0 | 75.8 | 72.2 | 1.19 s |
| 0.97 (SAM v1 value) | 51.7 | 63.4 | 60.9 | 55.1 | 1.02 s |

The stability threshold matters: 0.97 was inherited from the original SAM v1 config, but SAM2's
stability scores are distributed differently and that value discards most of its proposals
(proposal recall at IoU 0.5 drops from 98% to 71% on YCB-V; dark objects such as the clamps and the
marker get no proposal at all). DINOv3 matching is not the bottleneck: when a proposal overlaps a
ground-truth instance, its label is correct 99.9% of the time. Denser point grids
(`points_per_side=64`) and `use_m2m` did not help in a subset ablation (`python -m src.scripts.ablate_sam2_ycbv`).

</details>

## 🎯 6D pose estimation (training-free)

`run_pose.py` implements stage 2 of the [Method](#stage-2-6d-pose-per-detected-instance): the 6D pose of every instance found by the
localisation stage, from the RGB image alone, with the same frozen DINOv3 ViT-L/16 and the same 42
templates. It follows the template matching + PnP recipe of training-free methods such as
FoundPose (DINOv2 features) and Pos3R (MASt3R features), with DINOv3 patch features as the
only matcher.

<p align="center">
<img src="media/free6d_pose.jpg" width="100%" alt="Free6D 6D poses on BOP test images"><br>
<sub>6D poses for the same images (with refinement): the CAD models rendered at the estimated poses, outlined in the colour of their object.</sub>
</p>

<details><summary>Click to expand</summary>

### Usage

The segmentation run of the dataset has to exist (it provides the detections and the templates).

```bash
bash src/scripts/run_bop_dataset.sh ycbv full                                 # segmentation (once)
bash src/scripts/run_bop_pose.sh ycbv                                         # coarse pose -> csv -> scores
TAG=refine bash src/scripts/run_bop_pose.sh ycbv --n_hyp 3 --refine_iters 2   # with refinement
python -m src.scripts.summarize_pose_results                                  # results table (add --tag refine)
```

`run_bop_pose.sh` calls `run_pose.py` and then `eval_bop_pose.sh`. `run_pose.py` writes
`METHOD[TAG]_DATASET-SPLIT.csv` (the naming required by the BOP toolkit and website) and a
`_stats.json` with counts, timings and diagnostics to `datasets/bop23_challenge/results/pose_exps/`.
`eval_bop_pose.sh` runs `eval_bop19_pose.py` of `bop_toolkit` (VSD, MSSD and MSPD average recalls,
scores in `results/bop_eval_pose/`). ITODD and HB have no public test ground truth: their csv files
have to be uploaded to the [BOP website](https://bop.felk.cvut.cz/) (6D localization of unseen objects).

The method name and the tag of a run go through the environment variables `METHOD` and `TAG` of
`run_bop_pose.sh` (it needs them to find the csv it evaluates); every other argument is passed on to
`run_pose.py`.

Main options of `run_pose.py`, defaults in brackets:

| Option | Meaning |
|---|---|
| `--layers` [19] | DINOv3 block(s) the patch features are taken from (comma separated, 0-based) |
| `--crop_size` [448] | side of the query / template crops in px (multiple of 16) |
| `--q_rolls` [4] | query rotations by multiples of 90 degrees (1, 2 or 4) |
| `--topk` [5] | (rotation, template) pairs passed to PnP |
| `--pnp_thr` [20] | RANSAC reprojection threshold in px of the crop |
| `--pose_set` [auto42] | templates: `auto42`, `seg42` (always the segmentation templates) or own renderings (`level0x1`, `cube8x5`, ...) |
| `--dinov3_repo` [./dinov3_repo], `--dinov3_weights` | DINOv3 repository and ViT-L/16 checkpoint (default: the LVD-1689M weights in `<repo>/weights/`) |
| `--n_hyp` [1], `--refine_iters` [0] | render-and-compare hypothesis selection and refinement |
| `--image_stride`, `--max_images`, `--tag` | subset runs; a tag is mandatory for them so that they never overwrite a full result |
| `--oracle` | diagnostic: the template nearest to the ground-truth view is used |
| `--cache` | keep the template features on disk (about 67 MB per object); by default they are rebuilt at every run, about one second per object |

When test ground truth is available, `run_pose.py` also logs a quick MSSD / MSPD recall and error
statistics for ablations. The ground truth is never used for the estimates unless `--oracle` is set.

`src/scripts/visualize_results.py` draws the localisation masks and the estimated poses of test images
(the figures of this README). An image is given as `dataset:scene_id:im_id`; the refined poses are
drawn by default (`--tag ""` for the coarse ones), and only estimates with a score of at least 0.5
(`--score_thr`):

```bash
# one image: input, masks and poses side by side, with 3D boxes
python -m src.scripts.visualize_results --items ycbv:50:1480 --panels input masks pose \
  --titles "RGB image" "Localisation" "6D pose" --label none --box --out vis.jpg
# several images in a grid
python -m src.scripts.visualize_results --items lmo:2:535 tless:7:348 hb:5:990 ycbv:57:606 \
  --panels pose --layout grid --cols 4 --panel_width 480 --out grid.jpg
```

### Pose results

All numbers: BOP'19 test targets, Free6D localisation with pyrender templates (see [Localisation results](#localisation-results)), DINOv3 ViT-L/16 patch features, 42 templates per object,
single RTX 3090. All seven datasets are officially evaluated on the BOP evaluation server
([`free6d`](https://bop.felk.cvut.cz/method_info/1830/), submissions `46203`–`46209`;
[`free6d(refine)`](https://bop.felk.cvut.cz/method_info/1831/), submissions `46210`–`46216`;
archived in `docs/bop_website_scores/`).
The Free6D rows are the AR row of `python -m src.scripts.summarize_pose_results [--tag refine]`, which
also prints AR_VSD, AR_MSSD, AR_MSPD and the time per image of every dataset.

#### Average recall (AR = mean of AR_VSD, AR_MSSD, AR_MSPD)

| Method | Training-free | LM-O | T-LESS | TUD-L | IC-BIN | ITODD | HB | YCB-V | Mean |
|---|---|---|---|---|---|---|---|---|---|
| FoundPose, coarse (DINOv2 patches) | yes | 39.6 | 33.8 | 46.7 | 23.9 | 20.4 | 50.8 | 45.2 | 37.2 |
| Pos3R, coarse (MASt3R, 40 templates) | yes | 32.3 | 31.5 | 47.3 | 33.1 | 25.1 | 53.7 | 53.9 | 39.5 |
| Free6D, coarse (`free6d`) | yes | 42.2 | 45.3 | 50.3 | 34.1 | 25.1 | 58.8 | 56.2 | 44.6 |
| Free6D, refined (`free6drefine`) | yes | 47.1 | 49.6 | 58.8 | 38.9 | 29.6 | 66.9 | 59.1 | 50.0 |

The first two rows are Table 1 of the Pos3R paper; the Free6D rows report the official BOP
evaluation server scores ([method 1830](https://bop.felk.cvut.cz/method_info/1830/) and
[method 1831](https://bop.felk.cvut.cz/method_info/1831/)).

Without refinement Free6D is ahead on six of the seven datasets and ties Pos3R on ITODD (25.1
against 25.1), the dataset on which the localisation misses the most target instances (33%). The
comparison is end to end, not of the pose stage alone: those methods start from the CNOS detections
(segmentation AP 40.4 to 41.2 in the segmentation table above), Free6D from its own localisation
(46.0). Refiners trained on pose data remain ahead of the training-free refinement: Pos3R with the
MegaPose refiner reaches 57.3 on the seven datasets.

- **Time.** The time per image in the BOP evaluation is the localisation (about 1.4 s) plus the pose
  stage, which costs about 0.1 s per object (coarse) and 0.3 s per object (refined): for the coarse
  poses between 0.11 s per image (TUD-L, one object per image) and 1.33 s (IC-BIN, about 12 objects
  per image). GPU memory peaks at about 7 GB with the default 448 px crops.
- **Onboarding.** No additional templates for 104 of the 108 objects of the test targets: the 42
  localisation templates are reused, their patch features are computed in about one second per object
  at the start of a run. Four objects get own renderings of the same 42 viewpoints: TUD-L 1 and 3 and
  T-LESS 8 (templates cut by the image border) and ITODD 28 (a 24 mm washer whose templates are
  35 px wide: their mask IoU with the re-rendering is 0.88, below the 0.9 threshold).
- **Missing detections.** A pose is estimated only for detected instances: 100% of the target
  instances on TUD-L and IC-BIN, 97% on YCB-V, 93% on LM-O, 87% on HB, 83% on T-LESS and 67% on
  ITODD. The others count as failures in the AR.
- **Reproducibility.** Two runs give bit-identical csv files. This required a single-sampled
  renderer: the 4x multisampled colour images of pyrender differ by one grey level in a few pixels from
  call to call, enough to change matches and RANSAC inlier sets (`src/pose/render.py::disable_msaa`).
  With multisampling two refined runs differed by up to 0.4 AR on a dataset (IC-BIN: 39.1 and 39.5);
  the means over the five locally scored datasets were then 51.2 refined and 46.2 coarse, against
  50.8 and 46.1 single-sampled.

#### Shared or own templates

Coarse AR on the five locally scored datasets with the three template options (run with the
multisampled renderer, before it was made deterministic; the corresponding final `auto42` numbers
are the coarse row above):

| Templates (`--pose_set`) | LM-O | T-LESS | TUD-L | IC-BIN | YCB-V | Mean |
|---|---|---|---|---|---|---|
| segmentation templates for every object (`seg42`) | 44.0 | 44.3 | 49.4 | 34.1 | 56.3 | 45.6 |
| own renderings of the 42 viewpoints for every object (`level0x1`) | 42.6 | 44.0 | 52.1 | 33.3 | 52.9 | 45.0 |
| shared unless cut by the image border (`auto42`, default) | 44.0 | 44.4 | 52.6 | 34.1 | 56.3 | 46.3 |

The templates of the segmentation stage are at least as good for pose as renderings made for it,
except for objects too large for the fixed 0.4 m rendering distance (two of the three TUD-L objects).

#### Ablations (YCB-V subset)

Every 6th target image of YCB-V (150 images, 686 instances), one change at a time from the default
coarse configuration. The recalls are the quick local ones of `run_pose.py` (MSSD and MSPD average
recalls, no VSD); differences below about 0.02 are within the noise of this subset.

| Configuration | AR_MSSD | AR_MSPD | Mean | Pose time / image |
|---|---|---|---|---|
| default coarse (block 19, 4 query rotations, 448 px crops, `auto42`) | 0.537 | 0.698 | 0.617 | 0.42 s |
| block 23 (last) | 0.525 | 0.653 | 0.589 | 0.38 s |
| block 15 | 0.534 | 0.658 | 0.596 | 0.42 s |
| block 11 | 0.458 | 0.572 | 0.515 | 0.43 s |
| 1 query rotation (`--q_rolls 1`) | 0.481 | 0.620 | 0.550 | 0.18 s |
| 2 query rotations | 0.513 | 0.665 | 0.589 | 0.26 s |
| 1 pair passed to PnP (`--topk 1`) | 0.532 | 0.679 | 0.606 | 0.35 s |
| RANSAC threshold 12 px | 0.536 | 0.685 | 0.610 | 0.50 s |
| 560 px crops (threshold 25 px) | 0.544 | 0.721 | 0.633 | 0.64 s |
| own renderings of the 42 viewpoints (`level0x1`) | 0.472 | 0.688 | 0.580 | 0.42 s |
| 8 cube-corner views x 5 in-plane rotations (`cube8x5`, the Pos3R layout) | 0.439 | 0.619 | 0.529 | 0.43 s |
| oracle: template nearest to the ground-truth view | 0.550 | 0.713 | 0.631 | 0.46 s |
| refinement of the best hypothesis (`--refine_iters 2`) | 0.540 | 0.720 | 0.630 | 0.70 s |
| selection among 3 rendered hypotheses (`--n_hyp 3`) | 0.554 | 0.716 | 0.635 | 0.75 s |
| default refined (`--n_hyp 3 --refine_iters 2`) | 0.541 | 0.737 | 0.639 | 1.30 s |
| 5 hypotheses, refined | 0.538 | 0.737 | 0.637 | 1.89 s |
| first working version (block 23, 1 rotation, threshold 12 px) | 0.439 | 0.552 | 0.495 | 0.21 s |

- **In-plane rotation is the main weakness of DINOv3 patch features, and query rotations fix most of
  it.** Feeding the query crop in 4 orientations is the largest single gain (0.550 to 0.617) and keeps
  the template set at 42 views.
- **An intermediate block matches better than the last one** (block 19: 0.617, block 23: 0.589).
- **Template selection is not the bottleneck any more**: picking the template nearest to the
  ground-truth view adds 0.014.
- **Viewpoint coverage matters more than in-plane copies.** The 40-template layout of Pos3R (8 views x 5
  in-plane rotations) is clearly worse with DINOv3 features (0.529), in line with Table 3 of the Pos3R
  paper where DINOv2 fails in that layout; 42 views every 32 degrees plus query rotations work.
- **Refinement improves the 2D alignment (MSPD), much less the 3D one (MSSD).** The remaining error is
  mostly along the viewing direction: on this subset the median translation error of the coarse poses
  is 25 mm, of which only 5.4 mm lateral; the median relative depth error is 2.8%, with a bias of +2.3%
  on YCB-V (between -0.6% and +1.0% on the other four datasets). The 16 px patch grid is a likely
  cause: it limits how well the object scale, hence its distance, is resolved.

### Known issues and next steps

- **Templates of small parts rendered before the unit fix.** The unit of a CAD model used to be
  guessed from its size, and ITODD object 28 (a 24 x 24 x 2 mm washer) was rendered 1000 times too
  large: it was never detected (0 of its 249 target instances, 101 after the fix; ITODD segmentation
  AP 23.7 before, 24.2 after). BOP models are now always read as millimetres (`--unit mm` of
  `src/poses/pyrender.py`) and the ITODD results above use the fixed templates. Templates rendered
  before the fix are not re-rendered automatically: delete `templates_pyrender/itodd/obj_000028/` and
  run `run_bop_dataset.sh itodd full` again.
- **Sensitivity of RANSAC.** Scores are stable, individual poses less so: switching the renderer
  from multisampled to single-sampled changed almost every pose slightly (median 13 mm in translation
  on YCB-V) while the coarse AR moved by at most 0.5 per dataset (refined: at most 0.9, IC-BIN). A more
  stable final fit (iterating inlier selection and least squares to convergence) is a direct candidate
  to reduce the depth error.
- **Depth accuracy.** Sub-patch localisation of the matches (feature upsampling or a featuremetric
  alignment) would address the scale / distance error that the refinement does not remove.
- **Occlusion and symmetry.** LM-O and IC-BIN (occlusion, clutter) and the symmetric T-LESS parts remain
  the hardest cases, as for the methods compared above.
- **Own templates.** Renderings fitted to the object are worse than the segmentation templates on YCB-V
  (0.580 against 0.617); their camera distance (5 object diameters) and lighting were not tuned.
- **Edge cases of the pose stage.** A mask so thin that no 16 px patch is at least half covered has no
  query feature: its pose is a fallback from an arbitrary template (it is still written, with the
  score of the detection). The template features of all objects of a dataset are kept on the GPU
  (about 67 MB per object with 42 templates), which bounds the number of templates per object on a
  12 GB card. The error statistics that `run_pose.py` logs associate each estimate with the nearest
  ground-truth instance of its object (not one-to-one); the scores come from `bop_toolkit`.

</details>

## 🔧 Configuration

The main switches, all under `configs/`: SAM 2 size and proposal thresholds, DINOv3 size, matching and
post-processing, trainer precision and the template descriptor caches.

<details><summary>Click to expand</summary>

- `configs/model/segmentor_model/sam2.yaml`: `model_cfg` / `checkpoint_path` select the SAM2 size.
  Switching to `sam2.1_hiera_s.yaml` + `sam2.1_hiera_small.pt` cuts memory use substantially.
  `points_per_batch`, `box_nms_thresh` and `min_mask_region_area` map to the automatic mask generator.
  `stability_score_thresh` (0.85) controls how many proposals SAM2 keeps; see [Localisation results](#localisation-results).
- `configs/model/descriptor_model/dinov3.yaml`: `model_name` and `weights` select the DINOv3 size;
  `image_size: 224` and `patch_size: 16` must stay divisible.
- `configs/model/free6d.yaml`: `segmentor_width_size` is the width SAM2 runs at; `post_processing_config`
  filters small boxes and masks and applies NMS; `matching_config` defines score aggregation;
  `onboarding_config.level_templates` picks the template density for BOP runs.
- `configs/machine/trainer/local.yaml`: pytorch-lightning 2.x `Trainer` used by `run_inference.py`
  (`precision: bf16-mixed`, single GPU, `limit_test_batches` for smoke tests).
- Template descriptor caches (`descriptors_<model>_<pyrender|pbr>_level<k>.pth` next to the templates)
  are recomputed when a pyrender template is newer than the cache. The cache of the BlenderProc
  templates does not depend on the selection parameters (`reference_dataloader.pbr` in
  `configs/data/bop.yaml`): after changing them, run once with
  `model.onboarding_config.reset_descriptors=True`.

</details>

## 🚑 Troubleshooting

Common errors and their fixes.

<details><summary>Click to expand</summary>

- `python: command not found`: the `free6d` environment is not active.
- Rendering fails with an EGL error: `src/poses/pyrender.py` uses EGL offscreen rendering, which needs
  a working GPU driver; without one, switch `PYOPENGL_PLATFORM` to `osmesa`.
- Memory: SAM2-L with DINOv3-L takes about 12 s end to end and roughly 4 GB of VRAM on a 12 GB card.
- `No template (*.png) found` during inference: run `render_custom.sh` first, or check `OUTPUT_DIR`.
- The 6D pose evaluation cannot create an OpenGL context: `bop_toolkit` renders with vispy through
  EGL; run it with `DISPLAY` unset and `PYOPENGL_PLATFORM=egl` (`src/scripts/run_bop_pose.sh` does both).

</details>

## ⚡ StreamSym-6D Extension (Streaming, Symmetry-Aware & Specular-Robust)

> **Scope note:** All original Free6D code, configurations, official BOP'23 tables (`#1830` / `#1831`), and evaluation scripts above remain intact and reproducible. The **StreamSym-6D** extension lives in `src/next/`, `src/robot/`, and `src/scripts/run_next_bop*`, keeping SAM 2.1 and DINOv3 completely frozen (zero training/fine-tuning).

### Novelty Synthesis & Core Contributions

1. **Direction A — Real-Time Streaming & Batched Inference (`src/next/fast_sam2.py`, `shared_features.py`, `batched_refiner.py`):**
   - Eliminates CPU–GPU RLE round-trips via BF16 GPU-resident `FastGPUAMG` (`5.56×–6.06×` faster with `16×16` SAM2-L; `9.59×–10.47×` with SAM2-S + whole-image Mask-RoI pooling, cutting DINOv3 descriptor latency from `316.8–582.7 ms` to `28.3–28.5 ms`).
   - Couples SAM 2's native temporal memory attention (rolling `W_mem = 3` memory bank) with warm-started `2M`-crop batched render-and-match tracking and GIL-free threaded OpenCV EPnP-RANSAC (`4.92×–5.56×` PnP speedup), reaching **`16.04 Hz`** overall (`21.19 Hz` warm, `47.20 ms`/frame) for single-target RGB-D tracking and **`4.83 Hz`** (`7.11 Hz` warm) for 5 concurrent objects on an RTX 3090.
2. **Direction B — CAD Symmetry Quotient & Decoupled Depth–Silhouette Lock (`src/next/symmetry.py`, `decoupled_refine.py`):**
   - Automatically discovers discrete/continuous symmetry groups (`G_o`) from arbitrary CAD meshes via PCA + surface Chamfer verification, enforces symmetry-modulo hypothesis diversification (`>= 25 deg`), and applies a physical 3D scale consistency prior + full-frame background-slab gate (`>65%` area).
   - Replaces coarse 16-px patch-only acceptance with a composite pixel-silhouette + boundary distance-transform + depth objective, solving a 1D ray-scale lock (`alpha*`): **Pure-RGB** uses an occlusion-guarded affine Z-lock (`1.502×` speedup over `free6drefine` on 5-GT BOP'23), while **RGB-D** uses a MAD-trimmed median surface residual Z-lock that cuts YCB-V symmetric depth-dominated failures from **`59.18% -> 0.0%`** and lifts `obj 16` (`036_wood_block`) `AR_MSSD` from **`4.81% -> 86.67%`**.
3. **Direction C — Selective Metallic Specular & Grayscale Gate (`src/next/specular_render.py`, `specular_matching.py`):**
   - Builds a 3-rig Cook-Torrance multi-directional lighting bank (`10.89 s` onboarding) with glare-masked patch weighting and selective gating (leaving textured objects undisturbed), raising metallic YCB-V scissors (`obj 17`) `AR_MSSD` from `16.90% -> 23.45%` (`+6.55 pp`, `+38.8%` relative) and removing **`100%` (`443 -> 0`)** of background-slab false positives across full HB + ITODD (`1,021` images).
4. **Direction D — Training-Free Uncertainty, Active NBV & Canonical `SE(3)` Fusion (`src/next/uncertainty.py`, `multiview_fusion.py`, `nbv_planner.py`):**
   - Calibrates single-view failure uncertainty (`AUROC = 0.8316` on T-LESS, `0.7232` on YCB-V) and triggers Eye-in-Hand NBV motion when `U >= 0.42`, solving canonical symmetry-consistent `SE(3)` Levenberg–Marquardt fusion over `K` views (`T-LESS` pure-RGB NBV `AR_MSSD`: `60.17% -> 77.66% -> 84.40%`, median translation `11.29 -> 1.70 mm`).
5. **Hardware-Agnostic Closed-Loop Grasp Platform & Custom 6D (`src/robot/*`, `src/next/custom_6d.py`, `gl_context.py`):**
   - Synthesizes antipodal grasps expanded over `G_o` for minimum-motion wrist selection (`85.6° -> 25.9°` on a 3D-printed `C_6` flange) with `SE(3)` smoothing and live `>5 mm` trajectory replanning in physics-aware pyrender tabletop simulation (`0% -> 50%` dynamic push catch rate, `100%` specular sweep detection at `3.3° / 0.45 mm`).

### Architecture & New Module Layout

<p align="center">
  <img src="media/streamsym6d/fig_architecture.png" width="100%" alt="StreamSym-6D 3-lane architecture">
</p>

- `src/next/`: `fast_sam2.py`, `shared_features.py`, `batched_refiner.py`, `symmetry.py`, `decoupled_refine.py`, `specular_render.py`, `specular_matching.py`, `uncertainty.py`, `multiview_fusion.py`, `nbv_planner.py`, `custom_6d.py`, `gl_context.py`
- `src/robot/`: `transforms.py`, `interfaces.py`, `grasp_planner.py`, `closed_loop.py`, `hud_video.py`
- `src/scripts/`: `run_next_bop.py`, `run_next_bop_dataset.sh`, `aggregate_m2_*.py`, `build_master_bop23_results.py`, `bench_direction_{ab,c,d}.py`, `run_closed_loop_sim.py`, `render_ycbv_test_all_demo.py`, `generate_paper_figures.py`
- Full consolidated BOP'23 tables & experiment report: [docs/master_bop23_results.md](docs/master_bop23_results.md) (synced from `outputs/next_bop23/master_bop23_results.{json,md}`, `0.000e+00` diff vs BOP website JSONs and local disk results) and [docs/EXPERIMENTS_M1_M3_REPORT.md](docs/EXPERIMENTS_M1_M3_REPORT.md).

### BOP'23 Dual-Track Evaluation & Literature Comparison

> **Important metric boundary:** Among the seven BOP'23 core datasets, **5 datasets (`LM-O`, `T-LESS`, `TUD-L`, `IC-BIN`, `YCB-V`, 2,850 images)** have public test pose ground truth (**5-ds GT Mean**), whereas **`HB` and `ITODD` (1,021 images)** have no public test ground truth (`N/A` locally; **7-ds BOP Mean** is reported only for literature methods evaluated on the official BOP server). Single-view results and Dir-D multi-view (`is_multiview=True`) results are reported separately.

<p align="center">
  <img src="media/streamsym6d/fig_bop23_dual_track.png" width="100%" alt="BOP'23 Dual-Track 5-GT Comparison">
</p>

#### Pure-RGB Track — Single-View 6D Pose Estimation (BOP19 AR, %)

| Method | Training-free? | LM-O | T-LESS | TUD-L | IC-BIN | YCB-V | **5-ds GT Mean** | ITODD | HB | **7-ds BOP Mean** | Time (s/img) | Source |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ZS6D (ICRA'24) | Yes | 21.0 | 29.8 | -- | -- | 32.4 | -- | -- | -- | -- | -- | arXiv:2309.11986 |
| MegaPose (coarse, CNOS) | No | 22.9 | 17.7 | 25.8 | 15.2 | 28.1 | 21.9 | 10.8 | 25.1 | 20.8 | -- | Pos3R'25 T1 |
| GenFlow (coarse, CNOS) | No | 25.0 | 21.5 | 30.0 | 16.8 | 27.7 | 24.2 | 15.4 | 28.3 | 23.5 | -- | Pos3R'25 T1 |
| GigaPose (coarse, CNOS) | No | 29.9 | 27.3 | 30.2 | 23.1 | 29.0 | 27.9 | 18.8 | 34.8 | 27.6 | 0.384 (pose) | CVPR'24 T1 |
| FoundPose (coarse, CNOS) | Yes | 39.6 | 33.8 | 46.7 | 23.9 | 45.2 | 37.8 | 20.4 | 50.8 | 37.2 | 1.70 | Pos3R'25 T1 |
| FoundPose + FM (1-hyp) | Yes | 39.5 | 39.6 | 56.7 | 28.3 | 49.7 | 42.8 | 26.2 | 58.5 | 42.6 | -- | FoundPose arXiv T1 |
| Pos3R (CVPR'25, 40 tpl) | Yes | 32.3 | 31.5 | 47.3 | 33.1 | 53.9 | 39.6 | 25.1 | 53.7 | 39.5 | 1.40 | CVPR'25 T1 |
| **Free6D (coarse, #1830)** | Yes | 42.2 | 45.3 | 50.3 | 34.1 | 56.2 | 45.6 | 25.1 | 58.8 | 44.6 | 2.03 (5-ds) / 1.93 (7-ds) | BOP #1830 |
| **Free6D (refined, #1831)** | Yes | 47.1 | 49.6 | 58.8 | 38.9 | 59.1 | **50.7** | 29.6 | 66.9 | **50.0** | 3.42 (5-ds) / 3.18 (7-ds) | BOP #1831 |
| **StreamSym-6D (Pure-RGB)** | Yes | **48.3** | 49.0 | 56.9 | 38.1 | **59.1** | **50.3** | N/A (no public GT) | N/A (no public GT) | N/A (no public GT) | **2.28** (5-ds) / **2.16** (7-ds) | Local M2.2 (`1.502×` speedup) |
| MegaPose (5-hyp) | No | 56.0 | 50.7 | 68.4 | 41.4 | 62.1 | 55.7 | 33.8 | 70.4 | 54.7 | 47.4 | Pos3R'25 T1 |
| GenFlow (CVPR'24) | No | 56.3 | 52.3 | 68.4 | 45.3 | 63.3 | 57.1 | 39.5 | 73.9 | 57.0 | 20.9 | Pos3R'25 T1 |
| GigaPose + GenFlow (5-hyp) | No | 63.1 | 58.2 | 66.4 | 49.8 | 65.2 | 60.5 | 45.3 | 75.6 | 60.5 | 10.64 | GigaPose CVPR'24 T1 |

- **2D Localisation (Pure-RGB Stage-1, 5-ds GT Mean):** StreamSym-6D achieves **`47.25%`** COCO Segm AP (`0.90 s`/img) vs. Free6D `47.22%` (`1.41 s`/img), FoundPose/CNOS `38.4%` (Pyrender) / `42.4%` (FastSAM+BlenderProc), and SAM-6D ISM `42.3%`–`44.9%`.
- **Dir-D Multi-View Pure-RGB (`is_multiview=True`, YCB-V & T-LESS only, using BOP `scene_camera.json` extrinsics):** Fusing multi-view hypotheses raises 2-ds Mean AR from `54.02% -> 57.07%` (**`+3.04 pp`**, `YCB-V 59.06% -> 61.92%`, `T-LESS 48.99% -> 52.21%`) at `2.29 s`/img (`20.29%` MV-fused rate).

#### RGB-D Track — Single-View 6D Pose Estimation (BOP19 AR, %)

| Method | Training-free? | LM-O | T-LESS | TUD-L | IC-BIN | YCB-V | **5-ds GT Mean** | ITODD | HB | **7-ds BOP Mean** | Time (s/img) | Source |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| MegaPose-RGBD (BOP'23 #3) | No | 62.6 | 48.7 | 85.1 | 46.7 | 76.4 | 63.9 | 46.8 | 73.0 | 62.8 | ~34 | SAM-6D T2 / BOP'23 |
| SAM-6D (FastSAM, CVPR'24) | No | 66.7 | 48.5 | 82.9 | 51.0 | 83.4 | 66.5 | 57.2 | 73.6 | 66.2 | 1.43 (3090) | CVPR'24 T2/T6 |
| GenFlow-MultiHypo16 (BOP'23 #1) | No | 63.5 | 52.1 | 86.2 | 53.4 | 83.3 | 67.7 | 55.4 | 77.9 | 67.4 | 34.58 | BOP'23 T3 |
| SAM-6D (SAM, CVPR'24) | No | 69.9 | 51.5 | 90.4 | 58.8 | 84.5 | 71.0 | 60.2 | 77.6 | 70.4 | 4.37 (3090) | CVPR'24 T2/T6 |
| FoundationPose (CVPR'24) | No | 73.3 | 61.7 | 90.6 | 52.8 | 88.2 | 73.3 | 60.9 | 80.9 | 72.6 | ~1.3/obj (+det) | CVPR'24 |
| FreeZe (ECCV'24, no refine) | Yes | 67.6 | 50.0 | 88.1 | 48.7 | 77.4 | 66.4 | 52.0 | 76.1 | 65.7 | -- | ECCV'24 T1 |
| FreeZe (ECCV'24, +SAR/ICP, CNOS) | Yes | 69.0 | 52.0 | 93.6 | 49.9 | 85.3 | 70.0 | 56.1 | 79.0 | 69.3 | 2.72 | ECCV'24 T1 |
| FreeZeV2 (arXiv'25, CNOS) | Yes | 63.8 | 68.2 | 94.6 | 58.7 | 78.8 | 72.8 | 51.5 | 82.2 | 71.1 | 1.50 | arXiv:2506.09784 T2 |
| ZeroPose (TCSVT'25 / BOP'23) | Mixed/TF | -- | -- | -- | -- | -- | -- | -- | -- | 53.8 | 3.82 (det) | BOP'23 T3/T6 |
| **StreamSym-6D (RGB-D)** | Yes | 57.8 | **59.9** | 70.5 | 48.2 | **79.4** | **63.2** | N/A (no public GT) | N/A (no public GT) | N/A (no public GT) | **2.52** (5-ds) / **2.40** (7-ds) | Local M2.2 (`+12.91 pp` vs Pure-RGB) |

- **RGB-D vs. Pure-RGB Gain:** On the 5-GT datasets, StreamSym-6D (RGB-D) gains **`+12.91 pp`** AR (`+18.06 pp` VSD, `+18.86 pp` MSSD) over Pure-RGB and **`+12.47 pp`** AR over `free6drefine` (`1.354×` faster). On YCB-V & T-LESS with Dir-D Multi-View (`dirdmvrgbd`, `is_multiview=True`), 2-ds Mean AR reaches `70.07%` (`T-LESS 59.93% -> 62.91%`, `YCB-V 79.44% -> 77.23%`, 2-ds Mean `70.07%`).

### Full-Dataset Ablation (`T-LESS` & `YCB-V`), `HB`/`ITODD` Diagnostics & Closed-Loop Simulation

<p align="center">
  <img src="media/streamsym6d/fig_ablation_diagnostics.png" width="100%" alt="Ablation and Diagnostics">
</p>

- **Full `T-LESS` + `YCB-V` Ablation Chain (`1,900` images):**
  `free6d` (`50.75%` AR, `0.519 FPS`) → `free6drefine` (`54.35%`, `0.334 FPS`) → `dirabatched` (`54.29%`, `0.452 FPS`, `1.354×` faster) → `dirabrgb` (`54.29%`, `0.447 FPS`) → `streamsymrgb` (`54.02%`, `0.498 FPS`, `1.491×` faster) → **`streamsymrgbd` (`69.68%` AR, `67.78%` VSD, `72.18%` MSSD, `0.445 FPS`)**.
- **HB & ITODD Full Inference Diagnostics (`1,021` images, no public GT):**
  Stage-1 time drops from `1.283 s -> 0.861–0.893 s`/img (`0.395 -> 0.478–0.530 FPS`), while full-frame background-slab false positives (`>65%` area) drop from **`443 -> 0`** (`HB: 23 -> 0`, `ITODD: 420 -> 0`) with `0` fallbacks and `75.62%` Stage-1 Recall@0.5 (`69.93%` on high-glare ITODD targets).
- **Closed-Loop Tabletop Simulation (`outputs/next_m1_m4/closed_loop_sim_results.json`):**
  Dynamic push (`±42 mm` trapezoidal pipe): open-loop `0%` (`45.61 mm`) vs. closed-loop `50%` (`10.21 mm`, `4.5` replans, `198.9 ms`); `C_6` flange symmetry orbit: wrist rotation `85.6° -> 25.9°` (`-59.7°`); specular coupling sweep (10 light angles): `100%` detected at `3.3° / 0.45 mm`; `+2.5 mm` warped L-bracket: grasp success at `1.33 mm / 0.41 mm Z / 5.0°`.

### Qualitative Demo Videos & Figures

<p align="center">
  <img src="media/streamsym6d/fig_qualitative_demo.png" width="100%" alt="Qualitative Continuous-Sequence Comparison">
</p>

- **Demo 1 (Qualitative Continuous-Sequence Comparison on YCB-V `test_all`):**
  `outputs/next_m1_m4/videos/demo_1_ycbv_test_all_streamsym_vs_baseline.mp4` (`512` frames, `1280×616`, `25 fps`, H.264 `24.1 MiB`, generated locally under git-ignored `outputs/`).
  *Note: The external `ycbv/test_all` sequence is used strictly for qualitative continuous-frame visualization and is excluded from all quantitative tables.*
- **Demo 2 (Complex Industrial Parts Closed-Loop Simulation):**
  `outputs/next_m1_m4/videos/demo_2_complex_objects_closed_loop.mp4` (dynamic push, `C_6` symmetry flange orbit, specular LED sweep, `+2.5 mm` warped L-bracket, generated locally under git-ignored `outputs/`).
- **Tracked Figures (`media/streamsym6d/`):**
  `fig_architecture.png`, `fig_bop23_dual_track.png`, `fig_ablation_diagnostics.png`, `fig_qualitative_demo.png`.

### Reproduction Commands

```bash
# 1. Pure-CPU unit tests & shell syntax check
python -m unittest discover -s tests -v
bash -n src/scripts/*.sh

# 2. Run StreamSym-6D Pure-RGB or RGB-D on any BOP'23 dataset (GPU serialized via flock)
TRACK=rgb  MODE=dirabcrgb  METHOD=streamsymrgb  bash src/scripts/run_next_bop_dataset.sh ycbv
TRACK=rgbd MODE=dirabcrgbd METHOD=streamsymrgbd bash src/scripts/run_next_bop_dataset.sh ycbv

# 3. Verify consolidated BOP'23 master truth parity (0.000e+00 max abs diff)
python -m src.scripts.build_master_bop23_results --check-only

# 4. Run M1 micro-benchmarks & closed-loop simulation
python -m src.scripts.bench_direction_ab --out outputs/next_m1_m4/bench_direction_ab.json
python -m src.scripts.bench_direction_c  --out outputs/next_m1_m4/bench_direction_c.json
python -m src.scripts.bench_direction_d  --out outputs/next_m1_m4/bench_direction_d.json
python -m src.scripts.run_closed_loop_sim --out_dir outputs/next_m1_m4

# 5. Re-render qualitative YCB-V test_all comparison video (requires GPU + EGL)
unset DISPLAY && PYOPENGL_PLATFORM=egl flock /tmp/free6d_gpu.lock \
  python -m src.scripts.render_ycbv_test_all_demo

# 6. Regenerate StreamSym-6D figures
python -m src.scripts.generate_paper_figures --out-dir media/streamsym6d
```

## 🙏 Acknowledgements

The code is adapted from [CNOS](https://github.com/nv-nguyen/cnos), [SAM 2](https://github.com/facebookresearch/sam2), [DINOv3](https://github.com/facebookresearch/dinov3).

Free6D uses SAM 2 and DINOv3 with their public weights; their licenses apply (the DINOv3 weights are
governed by the DINOv3 License). The code of this repository is released under the MIT license, see
`LICENSE`.
