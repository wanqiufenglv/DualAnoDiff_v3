#!/usr/bin/env bash
set -euo pipefail
ASCEND_ENV="/usr/local/Ascend/ascend-toolkit/set_env.sh"

if [[ -f "$ASCEND_ENV" ]]; then
  set +u
  source "$ASCEND_ENV"
  set -u
else
  echo "Ascend environment file not found: $ASCEND_ENV" >&2
  exit 1
fi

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

export MODEL_NAME="${MODEL_NAME:-$PROJECT_ROOT/stable-diffusion-v1-5}"
export INSTANCE_DIR="${INSTANCE_DIR:-$PROJECT_ROOT/datasets/$OBJECT_NAME/test/$ANOMALY_NAME}"
export MASK_DIR="${MASK_DIR:-$PROJECT_ROOT/datasets/$OBJECT_NAME/ground_truth/$ANOMALY_NAME}"

DEVICE_ID="${DEVICE_ID:-0}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$DEVICE_ID}"
export NPU_VISIBLE_DEVICES="${NPU_VISIBLE_DEVICES:-$ASCEND_RT_VISIBLE_DEVICES}"
export DUALANODIFF_DEVICE_BACKEND="npu"

export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export COMBINED_ENABLE="${COMBINED_ENABLE:-1}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_LAUNCH_BLOCKING="${ASCEND_LAUNCH_BLOCKING:-0}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-$SCRIPT_DIR/train_dreambooth_lora_single_background_ascend_910b2.py}"

IFS=',' read -ra VISIBLE_NPUS <<< "$ASCEND_RT_VISIBLE_DEVICES"
NUM_PROCESSES="${NUM_PROCESSES:-${#VISIBLE_NPUS[@]}}"
if [[ "$NUM_PROCESSES" -lt 1 ]]; then
  NUM_PROCESSES=1
fi

# The original anomaly masks are very small for screw/manipulated_front (~0.3% pixels).
# If they are used directly as condition masks, the condition image keeps almost the
# whole anomalous screw, which encourages duplicated/ghost screw structures at inference.
CONDITION_MASK_DILATE="${CONDITION_MASK_DILATE:-31}"
export CONDITION_DIR="${CONDITION_DIR:-$SCRIPT_DIR/generated_conditions/$OBJECT_NAME/${ANOMALY_NAME}_dilate${CONDITION_MASK_DILATE}}"
export OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/bcm_all_generate/$OBJECT_NAME/$ANOMALY_NAME}"

RANK="${RANK:-16}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-2000}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
TRAIN_TEXT_ENCODER="${TRAIN_TEXT_ENCODER:-0}"

cd "$SCRIPT_DIR"

python - <<PY
from pathlib import Path
from PIL import Image, ImageFilter

src = Path(r"$MASK_DIR")
dst = Path(r"$CONDITION_DIR")
dilate = int(r"$CONDITION_MASK_DILATE")
if dilate < 1:
    dilate = 1
if dilate % 2 == 0:
    dilate += 1

if not src.exists():
    raise SystemExit(f"Mask directory not found: {src}")

dst.mkdir(parents=True, exist_ok=True)
for mask_path in sorted(src.iterdir()):
    if not mask_path.is_file() or mask_path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}:
        continue
    mask = Image.open(mask_path).convert('L')
    if dilate > 1:
        mask = mask.filter(ImageFilter.MaxFilter(dilate))
    mask.save(dst / mask_path.name)
print(f"Prepared dilated condition masks: {dst} (kernel={dilate})")
PY

TRAIN_TEXT_ENCODER_ARGS=()
if [[ "$TRAIN_TEXT_ENCODER" == "1" ]]; then
  TRAIN_TEXT_ENCODER_ARGS+=(--train_text_encoder)
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  cat <<CONFIG
Ascend 910B2 training dry run:
  MODEL_NAME=$MODEL_NAME
  INSTANCE_DIR=$INSTANCE_DIR
  MASK_DIR=$MASK_DIR
  CONDITION_DIR=$CONDITION_DIR
  OUTPUT_DIR=$OUTPUT_DIR
  CONDITION_MASK_DILATE=$CONDITION_MASK_DILATE
  RANK=$RANK
  MAX_TRAIN_STEPS=$MAX_TRAIN_STEPS
  LEARNING_RATE=$LEARNING_RATE
  TRAIN_TEXT_ENCODER=$TRAIN_TEXT_ENCODER
  TRAIN_SCRIPT=$TRAIN_SCRIPT
  ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES
  NPU_VISIBLE_DEVICES=$NPU_VISIBLE_DEVICES
  NUM_PROCESSES=$NUM_PROCESSES
  MIXED_PRECISION=$MIXED_PRECISION
  ASCEND_LAUNCH_BLOCKING=$ASCEND_LAUNCH_BLOCKING
CONFIG
  exit 0
fi

accelerate launch \
  --num_processes "$NUM_PROCESSES" \
  --mixed_precision "$MIXED_PRECISION" \
  "$TRAIN_SCRIPT" \
  --pretrained_model_name_or_path="$MODEL_NAME" \
  --instance_data_dir="$INSTANCE_DIR" \
  --condition_data_dir="$CONDITION_DIR" \
  --mask_data_dir="$MASK_DIR" \
  --output_dir="$OUTPUT_DIR" \
  --instance_prompt="a vfx with sks" \
  --resolution=512 \
  --train_batch_size=4 \
  --gradient_accumulation_steps=4 \
  --learning_rate="$LEARNING_RATE" \
  --lr_scheduler="constant" \
  --lr_warmup_steps=50 \
  --max_train_steps="$MAX_TRAIN_STEPS" \
  --mixed_precision="$MIXED_PRECISION" \
  --rank "$RANK" \
  "${TRAIN_TEXT_ENCODER_ARGS[@]}"
