#!/usr/bin/env bash
# End-to-end StreamSym-6D BOP'23 Dual-Track Runner + Format Check + bop_toolkit Eval.
#
# Usage:
#   TRACK=rgb MODE=dirabcrgb METHOD=streamsymrgb [TAG=smoke] \
#     bash src/scripts/run_next_bop_dataset.sh <dataset> [extra run_next_bop.py args...]
#
# Environment variables:
#   PYTHON        Python interpreter (default: python)
#   ROOT_DIR      BOP root directory (default: ./datasets/bop23_challenge)
#   OUT_DIAG_DIR  Diagnostics directory (default: ./outputs/next_bop23)
#   TRACK         rgb | rgbd (default: rgb)
#   MODE          dirabatched | dirabrgb | dirabcrgb | dirabcrgbd | dirdmv (optional, auto from TRACK)
#   METHOD        Alphanumeric [A-Za-z0-9]+ method name (optional, auto from MODE)
#   TAG           Optional alphanumeric [A-Za-z0-9]* tag suffix
#   GPU_LOCK      flock lock file (default: /tmp/free6d_gpu.lock)
#   EVAL_COCO     1 to run eval_bop_coco.sh when scene_gt.json exists (default: 1)
set -euo pipefail

DS=${1:?usage: $0 <lmo|tless|tudl|icbin|itodd|hb|ycbv> [extra run_next_bop.py args...]}
shift

PYTHON=${PYTHON:-python}
ROOT_DIR=${ROOT_DIR:-./datasets/bop23_challenge}
OUT_DIAG_DIR=${OUT_DIAG_DIR:-./outputs/next_bop23}
TRACK=${TRACK:-rgb}
MODE=${MODE:-}
METHOD=${METHOD:-}
TAG=${TAG:-}
GPU_LOCK=${GPU_LOCK:-/tmp/free6d_gpu.lock}
EVAL_COCO=${EVAL_COCO:-1}

if [[ -z "$MODE" ]]; then
  if [[ "$TRACK" == "rgbd" ]]; then
    MODE="dirabcrgbd"
  else
    MODE="dirabcrgb"
  fi
fi

if [[ -z "$METHOD" ]]; then
  case "$MODE" in
    dirabcrgb) METHOD="streamsymrgb" ;;
    dirabcrgbd) METHOD="streamsymrgbd" ;;
    dirabatched) METHOD="dirabatched" ;;
    dirabrgb) METHOD="dirabrgb" ;;
    dirdmv)
      if [[ "$TRACK" == "rgbd" ]]; then METHOD="dirdmvrgbd"; else METHOD="dirdmvrgb"; fi
      ;;
    *) echo "ERROR: unknown MODE '$MODE'" >&2; exit 1 ;;
  esac
fi

if [[ ! "$METHOD" =~ ^[A-Za-z0-9]+$ ]]; then
  echo "ERROR: METHOD '$METHOD' must match ^[A-Za-z0-9]+$" >&2
  exit 1
fi
if [[ -n "$TAG" && ! "$TAG" =~ ^[A-Za-z0-9]+$ ]]; then
  echo "ERROR: TAG '$TAG' must match ^[A-Za-z0-9]*$" >&2
  exit 1
fi

FULL_METHOD="${METHOD}${TAG}"
SPLIT=$("$PYTHON" -m src.utils.bop_meta split "$DS")
SPLIT_DASHED=$("$PYTHON" -m src.utils.bop_meta split_dashed "$DS")
STEM="${FULL_METHOD}_${DS}-${SPLIT_DASHED}"

SEG_JSON="$ROOT_DIR/results/seg_exps/${STEM}.json"
POSE_CSV="$ROOT_DIR/results/pose_exps/${STEM}.csv"
DIAG_JSON="$OUT_DIAG_DIR/${FULL_METHOD}_${DS}_diag.json"
DS_DIR="$ROOT_DIR/datasets/$DS"

mkdir -p logs "$OUT_DIAG_DIR"

EXTRA_ARGS=("$@")
USED_EXTERNAL_DETS=0
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  for arg in "${EXTRA_ARGS[@]}"; do
    case "$arg" in
      --detections|--detections=*)
        USED_EXTERNAL_DETS=1
        break
        ;;
    esac
  done
fi
TAG_ARGS=()
if [[ -n "$TAG" ]]; then
  TAG_ARGS=(--tag "$TAG")
fi

echo "== [run_next_bop_dataset] ds=$DS track=$TRACK mode=$MODE method=$FULL_METHOD"
PYOPENGL_PLATFORM=egl flock -w 7200 "$GPU_LOCK" \
  "$PYTHON" -m src.scripts.run_next_bop \
    --dataset "$DS" \
    --track "$TRACK" \
    --mode "$MODE" \
    --method "$METHOD" \
    "${TAG_ARGS[@]}" \
    --root "$ROOT_DIR" \
    --out_diag_dir "$OUT_DIAG_DIR" \
    "${EXTRA_ARGS[@]}"

echo "== validating BOP output schemas for $STEM"
"$PYTHON" - "$SEG_JSON" "$POSE_CSV" "$USED_EXTERNAL_DETS" <<'PY'
import os, sys
from bop_toolkit_lib import inout

seg_json, pose_csv, used_ext = sys.argv[1], sys.argv[2], int(sys.argv[3])
if used_ext == 0 and os.path.isfile(seg_json):
    for ann_type in ("segm", "bbox"):
        ok, msg = inout.check_coco_results(seg_json, ann_type=ann_type)
        if not ok:
            raise SystemExit(f"COCO check ({ann_type}) failed for {seg_json}: {msg}")
    print(f"COCO check passed: {seg_json}")
elif used_ext == 1:
    print(f"Skipping stale COCO check for {seg_json} (--detections provided)")

ok, msg = inout.check_bop_results(pose_csv, version="bop19")
if not ok:
    raise SystemExit(f"BOP'19 CSV check failed for {pose_csv}: {msg}")
parsed = inout.parse_result_filename(os.path.basename(pose_csv))
print(f"BOP'19 CSV check passed: {pose_csv} -> parsed={parsed[:5]}")
PY

HAS_GT=$(find "$DS_DIR/$SPLIT" -mindepth 2 -maxdepth 2 -name scene_gt.json -print -quit || true)
if [[ -n "$HAS_GT" ]]; then
  if [[ "$USED_EXTERNAL_DETS" -eq 0 && "$EVAL_COCO" -eq 1 && -f "$SEG_JSON" ]]; then
    DATASET_NAME="$DS" ROOT_DIR="$ROOT_DIR" PYTHON="$PYTHON" \
      bash src/scripts/eval_bop_coco.sh "$SEG_JSON" "$FULL_METHOD"
  fi
  (
    unset DISPLAY
    export PYOPENGL_PLATFORM=egl
    DATASET_NAME="$DS" ROOT_DIR="$ROOT_DIR" PYTHON="$PYTHON" \
      bash src/scripts/eval_bop_pose.sh "$POSE_CSV"
  )
else
  echo "== skipping bop_toolkit eval on '$DS' (no public scene_gt.json)"
  if [[ -f "$DIAG_JSON" ]]; then
    echo "== diagnostics summary ($DIAG_JSON):"
    cat "$DIAG_JSON"
    echo
  fi
fi
