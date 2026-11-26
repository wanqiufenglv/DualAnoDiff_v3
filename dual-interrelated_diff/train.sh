#!/usr/bin/env bash
# Hazelnut supports: crack, cut, hole, print. Use ANOMALY=all to train them sequentially.

export MODEL_NAME="/code/DualAnoDiff/DualAnoDiff_v2/stable-diffusion-v1-5"
export INSTANCE_DIR="/code/DualAnoDiff/DualAnoDiff_v2/datasets"

export NAME="screw"
export ANOMALY="scratch_head"
export OUTPUT_DIR="lp_all_generate/$NAME/$ANOMALY"
SEED="${SEED:-42}"

CUDA_VISIBLE_DEVICES=1 accelerate launch \
    --main_process_port=30005 \
    train_dreambooth_lora.py \
    --pretrained_model_name_or_path=$MODEL_NAME \
    --instance_data_dir=$INSTANCE_DIR \
    --output_dir=$OUTPUT_DIR \
    --instance_prompt="" \
    --resolution=512 \
    --train_batch_size=4 \
    --gradient_accumulation_steps=4 \
    --learning_rate=2e-5 \
    --lr_scheduler="constant" \
    --lr_warmup_steps=50 \
    --max_train_steps=5000 \
    --resume_from_checkpoint "latest" \
    --mvtec_name=$NAME \
    --mvtec_anamaly_name=$ANOMALY \
    --rank 32 \
    --seed "$SEED" \
    --train_text_encoder


