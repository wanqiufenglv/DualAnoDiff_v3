#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

for ascend_env in \
  /usr/local/Ascend/ascend-toolkit/set_env.sh \
  /usr/local/Ascend/ascend-toolkit/latest/set_env.sh; do
  if [[ -f "$ascend_env" ]]; then
    set +u
    source "$ascend_env"
    set -u
    break
  fi
done

DEVICE_ID="${DEVICE_ID:-0}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$DEVICE_ID}"
export NPU_VISIBLE_DEVICES="${NPU_VISIBLE_DEVICES:-$ASCEND_RT_VISIBLE_DEVICES}"
export DUALANODIFF_DEVICE_BACKEND="npu"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export COMBINED_ENABLE="${COMBINED_ENABLE:-1}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"

OBJECT_NAME="${OBJECT_NAME:-screw}"
ANOMALY_NAME="${ANOMALY_NAME:-manipulated_front}"
MVTEC_PATH="${MVTEC_PATH:-$PROJECT_ROOT/datasets}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-$PROJECT_ROOT/eval/checkpoints/localization}"
RESULT_DIR="${RESULT_DIR:-$PROJECT_ROOT/eval/result_single_ascend}"
DEVICE="${DEVICE:-npu:0}"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "$PROJECT_ROOT/eval"

"$PYTHON_BIN" test-localization-single-ascend.py \
  --sample_name "$OBJECT_NAME" \
  --anomaly_name "$ANOMALY_NAME" \
  --mvtec_path "$MVTEC_PATH" \
  --checkpoint_path "$CHECKPOINT_PATH" \
  --result_dir "$RESULT_DIR" \
  --device "$DEVICE" \
  --save_visualization
