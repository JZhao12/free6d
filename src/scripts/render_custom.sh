#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python3}
: "${CAD_PATH:?CAD_PATH must be set to the CAD model path}"
: "${OUTPUT_DIR:?OUTPUT_DIR must be set to the template output directory}"

export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export LIGHTING_ITENSITY="${LIGHTING_ITENSITY:-1.0}" # lighting intensity
export RADIUS="${RADIUS:-0.4}" # distance to camera
"$PYTHON" -m src.poses.pyrender "$CAD_PATH" ./src/poses/predefined_poses/obj_poses_level0.npy "$OUTPUT_DIR" 0 False "$LIGHTING_ITENSITY" "$RADIUS"
