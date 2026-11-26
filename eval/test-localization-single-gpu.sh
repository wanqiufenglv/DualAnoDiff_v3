#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

GPU_ID="${GPU_ID:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$GPU_ID}"

OBJECT_NAME="${OBJECT_NAME:-screw}"
ANOMALY_NAME="${ANOMALY_NAME:-manipulated_front}"
MVTEC_PATH="${MVTEC_PATH:-$PROJECT_ROOT/datasets}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-$SCRIPT_DIR/checkpoints/localization}"
RESULT_DIR="${RESULT_DIR:-$SCRIPT_DIR/result_single_gpu}"
DEVICE="${DEVICE:-cuda:0}"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "$SCRIPT_DIR"

"$PYTHON_BIN" test-localization-single-ascend.py \
  --sample_name "$OBJECT_NAME" \
  --anomaly_name "$ANOMALY_NAME" \
  --mvtec_path "$MVTEC_PATH" \
  --checkpoint_path "$CHECKPOINT_PATH" \
  --result_dir "$RESULT_DIR" \
  --device "$DEVICE" \
  --save_visualization
