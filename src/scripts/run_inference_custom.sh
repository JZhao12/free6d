#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python3}
: "${RGB_PATH:?RGB_PATH must be set to the input RGB image path}"
: "${OUTPUT_DIR:?OUTPUT_DIR must be set to the template directory}"

"$PYTHON" -m src.scripts.inference_custom \
  --template_dir "$OUTPUT_DIR" \
  --rgb_path "$RGB_PATH" \
  --mask_path "${MASK_PATH:-$OUTPUT_DIR/free6d_results/mask.png}" \
  --stability_score_thresh 0.8
