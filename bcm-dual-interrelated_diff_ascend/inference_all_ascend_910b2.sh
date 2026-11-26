#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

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

DATASETS_ROOT="${DATASETS_ROOT:-$PROJECT_ROOT/datasets}"
LORA_ROOT="${LORA_ROOT:-$SCRIPT_DIR/bcm_all_generate}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$SCRIPT_DIR/generate_data}"
INFERENCE_SCRIPT="${INFERENCE_SCRIPT:-$SCRIPT_DIR/inference_test_tempt_ascend_910b2.py}"
MODEL_NAME="${MODEL_NAME:-$PROJECT_ROOT/stable-diffusion-v1-5}"
LORA_CHECKPOINT_NAME="${LORA_CHECKPOINT_NAME:-checkpoint-2000}"
OUTPUT_SUFFIX="${OUTPUT_SUFFIX:-_composite}"

DEVICE_ID="${DEVICE_ID:-0}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$DEVICE_ID}"
export NPU_VISIBLE_DEVICES="${NPU_VISIBLE_DEVICES:-$ASCEND_RT_VISIBLE_DEVICES}"
export DUALANODIFF_DEVICE_BACKEND="npu"

export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export COMBINED_ENABLE="${COMBINED_ENABLE:-1}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"

NUM_IMAGES="${NUM_IMAGES:-100}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-1.0}"
CONDITION_REFRESH_INTERVAL="${CONDITION_REFRESH_INTERVAL:-1}"
CONDITION_MODE="${CONDITION_MODE:-dilated_masked_anomaly}"
MASK_DILATE="${MASK_DILATE:-0}"
BINARIZE_FG="${BINARIZE_FG:-1}"
FG_THRESHOLD="${FG_THRESHOLD:-128}"
FG_SOURCE="${FG_SOURCE:-gt_mask}"
FG_MASK_DILATE="${FG_MASK_DILATE:-0}"
COMPOSITE_OUTPUT="${COMPOSITE_OUTPUT:-1}"
COMPOSITE_DILATE="${COMPOSITE_DILATE:-0}"
START_INDEX="${START_INDEX:-0}"
SEED="${SEED:-42}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"

if [[ ! -d "$DATASETS_ROOT" ]]; then
  echo "Datasets root not found: $DATASETS_ROOT" >&2
  exit 1
fi

if [[ ! -f "$INFERENCE_SCRIPT" ]]; then
  echo "Ascend inference script not found: $INFERENCE_SCRIPT" >&2
  exit 1
fi

TOTAL_RUNS=0

for object_dir in "$DATASETS_ROOT"/*; do
  [[ -d "$object_dir" ]] || continue

  object_name="$(basename "$object_dir")"
  test_root="$object_dir/test"
  ground_truth_root="$object_dir/ground_truth"

  if [[ ! -d "$test_root" ]]; then
    echo "Skipping $object_name: missing test directory at $test_root" >&2
    continue
  fi

  if [[ ! -d "$ground_truth_root" ]]; then
    echo "Skipping $object_name: missing ground_truth directory at $ground_truth_root" >&2
    continue
  fi

  for anomaly_dir in "$test_root"/*; do
    [[ -d "$anomaly_dir" ]] || continue

    anomaly_name="$(basename "$anomaly_dir")"
    if [[ "$anomaly_name" == "good" ]]; then
      continue
    fi

    mask_dir="$ground_truth_root/$anomaly_name"
    if [[ ! -d "$mask_dir" ]]; then
      echo "Skipping $object_name/$anomaly_name: missing ground truth at $mask_dir" >&2
      continue
    fi

    lora_dir="$LORA_ROOT/$object_name/$anomaly_name/$LORA_CHECKPOINT_NAME"
    if [[ ! -d "$lora_dir" ]]; then
      echo "Skipping $object_name/$anomaly_name: missing LoRA checkpoint at $lora_dir" >&2
      continue
    fi

    output_dir="$OUTPUT_ROOT/$object_name/${anomaly_name}${OUTPUT_SUFFIX}"

    TOTAL_RUNS=$((TOTAL_RUNS + 1))
    echo "[$TOTAL_RUNS] Ascend inference OBJECT_NAME=$object_name ANOMALY_NAME=$anomaly_name"
    echo "    LORA_DIR=$lora_dir"
    echo "    INSTANCE_DIR=$anomaly_dir"
    echo "    CONDITION_DIR=$mask_dir"
    echo "    OUTPUT_DIR=$output_dir"

    if [[ "${DRY_RUN:-0}" == "1" ]]; then
      continue
    fi

    fg_args=()
    if [[ "$BINARIZE_FG" == "1" ]]; then
      fg_args+=(--binarize_fg --fg_threshold "$FG_THRESHOLD")
    fi
    fg_args+=(--fg_source "$FG_SOURCE" --fg_mask_dilate "$FG_MASK_DILATE")

    composite_args=()
    if [[ "$COMPOSITE_OUTPUT" == "1" ]]; then
      composite_args+=(--composite_output --composite_dilate "$COMPOSITE_DILATE")
    fi

    python "$INFERENCE_SCRIPT" "$object_name" "$anomaly_name" \
      --pretrained_model_name_or_path "$MODEL_NAME" \
      --lora_dir "$lora_dir" \
      --instance_data_dir "$anomaly_dir" \
      --condition_data_dir "$mask_dir" \
      --output_dir "$output_dir" \
      --num_images "$NUM_IMAGES" \
      --num_inference_steps "$NUM_INFERENCE_STEPS" \
      --guidance_scale "$GUIDANCE_SCALE" \
      --condition_refresh_interval "$CONDITION_REFRESH_INTERVAL" \
      --use_all_conditions \
      --condition_mode "$CONDITION_MODE" \
      --mask_dilate "$MASK_DILATE" \
      "${fg_args[@]}" \
      "${composite_args[@]}" \
      --start_index "$START_INDEX" \
      --seed "$SEED" \
      --device npu \
      --torch_dtype "$TORCH_DTYPE"
  done
done

if [[ "$TOTAL_RUNS" -eq 0 ]]; then
  echo "No inferable object/anomaly pairs found under $DATASETS_ROOT" >&2
  exit 1
fi

echo "Completed $TOTAL_RUNS Ascend inference job(s)."
