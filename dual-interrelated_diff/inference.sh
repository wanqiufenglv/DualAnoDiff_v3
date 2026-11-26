CUDA_VISIBLE_DEVICES=1 python inference_mvtec_split.py screw scratch_head \
  --pretrained_model_name_or_path /code/DualAnoDiff/DualAnoDiff_v2/stable-diffusion-v1-5 \
  --lora_dir /code/DualAnoDiff/DualAnoDiff_v2/dual-interrelated_diff/lp_all_generate/screw/scratch_head/checkpoint-2000 \
  --output_root /code/DualAnoDiff/DualAnoDiff_v2/dual-interrelated_diff/generate_data_2000 \
  --num_images 20 \
  --num_inference_steps 100 \
  --guidance_scale 2.5 \
  --prompt_blend "a vfx with sks" \
  --prompt_fg "sks"
