#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

GPU_ID="${GPU_ID:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$GPU_ID}"

OBJECT_NAME="${OBJECT_NAME:-screw}"
ANOMALY_NAME="${ANOMALY_NAME:-manipulated_front}"
GENERATED_DATA_PATH="${GENERATED_DATA_PATH:-$PROJECT_ROOT/bcm-dual-interrelated_diff/generate_data}"
MVTEC_PATH="${MVTEC_PATH:-$PROJECT_ROOT/datasets}"
SAVE_PATH="${SAVE_PATH:-$SCRIPT_DIR/checkpoints/localization_single}"
DEVICE="${DEVICE:-cuda:0}"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "$SCRIPT_DIR"

"$PYTHON_BIN" train-localization-single.py \
  --sample_name "$OBJECT_NAME" \
  --anomaly_name "$ANOMALY_NAME" \
  --generated_data_path "$GENERATED_DATA_PATH" \
  --mvtec_path "$MVTEC_PATH" \
  --save_path "$SAVE_PATH" \
  --device "$DEVICE"
