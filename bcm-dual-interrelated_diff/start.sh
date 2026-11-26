#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

OBJECT_NAME="${OBJECT_NAME:-screw}"
ANOMALY_NAME="${ANOMALY_NAME:-manipulated_front}"

export MODEL_NAME="${MODEL_NAME:-$PROJECT_ROOT/stable-diffusion-v1-5}"
export INSTANCE_DIR="${INSTANCE_DIR:-$PROJECT_ROOT/datasets/$OBJECT_NAME/test/$ANOMALY_NAME}"
export MASK_DIR="${MASK_DIR:-$PROJECT_ROOT/datasets/$OBJECT_NAME/ground_truth/$ANOMALY_NAME}"
export CLASS_DIR="${CLASS_DIR:-$PROJECT_ROOT/datasets/$OBJECT_NAME/train/good}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

# The original anomaly masks are very small for screw/manipulated_front (~0.3% pixels).
# If they are used directly as condition masks, the condition image keeps almost the
# whole anomalous screw, which encourages duplicated/ghost screw structures at inference.
CONDITION_MASK_DILATE="${CONDITION_MASK_DILATE:-31}"
export CONDITION_DIR="${CONDITION_DIR:-$SCRIPT_DIR/generated_conditions/$OBJECT_NAME/${ANOMALY_NAME}_dilate${CONDITION_MASK_DILATE}}"
export OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/bcm_all_generate/$OBJECT_NAME/$ANOMALY_NAME}"

RANK="${RANK:-16}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-2000}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
PRIOR_LOSS_WEIGHT="${PRIOR_LOSS_WEIGHT:-1.0}"
USE_PRIOR_PRESERVATION="${USE_PRIOR_PRESERVATION:-0}"
TRAIN_TEXT_ENCODER="${TRAIN_TEXT_ENCODER:-0}"
SEED="${SEED:-42}"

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

PRIOR_ARGS=()
if [[ "$USE_PRIOR_PRESERVATION" == "1" ]]; then
  cat >&2 <<'WARN'
Warning: train_dreambooth_lora_single_background.py does not fully support prior preservation
with the current dual-branch condition/foreground batching. Enabling it may require patching
collate_fn and the training loop first.
WARN
  PRIOR_ARGS+=(
    --class_data_dir="$CLASS_DIR"
    --class_prompt="a photo of a normal screw"
    --with_prior_preservation
    --prior_loss_weight="$PRIOR_LOSS_WEIGHT"
  )
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  cat <<CONFIG
Training dry run:
  MODEL_NAME=$MODEL_NAME
  INSTANCE_DIR=$INSTANCE_DIR
  MASK_DIR=$MASK_DIR
  CONDITION_DIR=$CONDITION_DIR
  CLASS_DIR=$CLASS_DIR
  OUTPUT_DIR=$OUTPUT_DIR
  CONDITION_MASK_DILATE=$CONDITION_MASK_DILATE
  RANK=$RANK
  MAX_TRAIN_STEPS=$MAX_TRAIN_STEPS
  LEARNING_RATE=$LEARNING_RATE
  PRIOR_LOSS_WEIGHT=$PRIOR_LOSS_WEIGHT
  USE_PRIOR_PRESERVATION=$USE_PRIOR_PRESERVATION
  TRAIN_TEXT_ENCODER=$TRAIN_TEXT_ENCODER
  SEED=$SEED
CONFIG
  exit 0
fi

accelerate launch train_dreambooth_lora_single_background.py \
  --pretrained_model_name_or_path="$MODEL_NAME" \
  --instance_data_dir="$INSTANCE_DIR" \
  --condition_data_dir="$CONDITION_DIR" \
  --mask_data_dir="$MASK_DIR" \
  "${PRIOR_ARGS[@]}" \
  --output_dir="$OUTPUT_DIR" \
  --instance_prompt="a vfx with sks" \
  --resolution=512 \
  --train_batch_size=4 \
  --gradient_accumulation_steps=4 \
  --learning_rate="$LEARNING_RATE" \
  --lr_scheduler="constant" \
  --lr_warmup_steps=50 \
  --max_train_steps="$MAX_TRAIN_STEPS" \
  --rank "$RANK" \
  --seed "$SEED" \
  "${TRAIN_TEXT_ENCODER_ARGS[@]}"
