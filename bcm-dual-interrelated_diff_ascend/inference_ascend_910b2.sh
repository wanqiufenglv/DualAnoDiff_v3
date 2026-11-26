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

OBJECT_NAME="${OBJECT_NAME:-screw}"
ANOMALY_NAME="${ANOMALY_NAME:-manipulated_front}"

DEVICE_ID="${DEVICE_ID:-0}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$DEVICE_ID}"
export NPU_VISIBLE_DEVICES="${NPU_VISIBLE_DEVICES:-$ASCEND_RT_VISIBLE_DEVICES}"
export DUALANODIFF_DEVICE_BACKEND="npu"

export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export COMBINED_ENABLE="${COMBINED_ENABLE:-1}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"

MODEL_NAME="${MODEL_NAME:-$PROJECT_ROOT/stable-diffusion-v1-5}"
LORA_DIR="${LORA_DIR:-$SCRIPT_DIR/bcm_all_generate/$OBJECT_NAME/$ANOMALY_NAME/checkpoint-1000}"
INSTANCE_DIR="${INSTANCE_DIR:-$PROJECT_ROOT/datasets/$OBJECT_NAME/test/$ANOMALY_NAME}"
CONDITION_DIR="${CONDITION_DIR:-$PROJECT_ROOT/datasets/$OBJECT_NAME/ground_truth/$ANOMALY_NAME}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/generate_data/$OBJECT_NAME/${ANOMALY_NAME}_composite}"
INFERENCE_SCRIPT="${INFERENCE_SCRIPT:-$SCRIPT_DIR/inference_test_tempt_ascend_910b2.py}"

NUM_IMAGES="${NUM_IMAGES:-5}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-1.0}"
CONDITION_REFRESH_INTERVAL="${CONDITION_REFRESH_INTERVAL:-1}"
CONDITION_MODE="${CONDITION_MODE:-dilated_masked_anomaly}"
MASK_DILATE="${MASK_DILATE:-0}"
FG_THRESHOLD="${FG_THRESHOLD:-128}"
FG_SOURCE="${FG_SOURCE:-gt_mask}"
FG_MASK_DILATE="${FG_MASK_DILATE:-0}"
COMPOSITE_DILATE="${COMPOSITE_DILATE:-0}"
START_INDEX="${START_INDEX:-0}"
SEED="${SEED:-42}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"

cd "$SCRIPT_DIR"

python "$INFERENCE_SCRIPT" "$OBJECT_NAME" "$ANOMALY_NAME" \
  --pretrained_model_name_or_path "$MODEL_NAME" \
  --lora_dir "$LORA_DIR" \
  --instance_data_dir "$INSTANCE_DIR" \
  --condition_data_dir "$CONDITION_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --num_images "$NUM_IMAGES" \
  --num_inference_steps "$NUM_INFERENCE_STEPS" \
  --guidance_scale "$GUIDANCE_SCALE" \
  --condition_refresh_interval "$CONDITION_REFRESH_INTERVAL" \
  --use_all_conditions \
  --condition_mode "$CONDITION_MODE" \
  --mask_dilate "$MASK_DILATE" \
  --binarize_fg \
  --fg_threshold "$FG_THRESHOLD" \
  --fg_source "$FG_SOURCE" \
  --fg_mask_dilate "$FG_MASK_DILATE" \
  --composite_output \
  --composite_dilate "$COMPOSITE_DILATE" \
  --start_index "$START_INDEX" \
  --seed "$SEED" \
  --device npu \
  --torch_dtype "$TORCH_DTYPE"
