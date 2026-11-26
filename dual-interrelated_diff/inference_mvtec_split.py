import argparse
import os
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="Run DualAnoDiff inference for one MVTec anomaly type.")
    parser.add_argument("mvtec_name", help="MVTec object name, for example: screw")
    parser.add_argument("anomaly_name", help="MVTec anomaly name, for example: scratch_head")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        default="/code/DualAnoDiff/DualAnoDiff_v2/stable-diffusion-v1-5",
        help="Path to stable-diffusion-v1-5.",
    )
    parser.add_argument(
        "--lora_root",
        default="/code/DualAnoDiff/DualAnoDiff_v2/dual-interrelated_diff/lp_all_generate",
        help="Root directory of trained LoRA checkpoints.",
    )
    parser.add_argument(
        "--lora_dir",
        default=None,
        help="Specific LoRA checkpoint directory. If set, overrides --lora_root and --checkpoint_name.",
    )
    parser.add_argument(
        "--checkpoint_name",
        default="checkpoint-2000",
        help="Checkpoint directory name under lora_root/<mvtec_name>/<anomaly_name>/.",
    )
    parser.add_argument(
        "--output_root",
        default="./generate_data_2000",
        help="Root directory for generated images.",
    )
    parser.add_argument("--num_images", type=int, default=20, help="Total number of images to generate.")
    parser.add_argument("--num_inference_steps", type=int, default=100, help="Diffusion inference steps.")
    parser.add_argument("--guidance_scale", type=float, default=2.5, help="Guidance scale.")
    parser.add_argument("--prompt_blend", default="a vfx with sks", help="Prompt for blended image generation.")
    parser.add_argument("--prompt_fg", default="sks", help="Prompt for foreground generation.")
    parser.add_argument("--device", default="cuda", help="Device used for inference.")
    parser.add_argument(
        "--code_path",
        default="/code/DualAnoDiff/DualAnoDiff_v2/dual-interrelated_diff",
        help="Path appended to sys.path for local diffusers modules.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    sys.path.append(args.code_path)
    from diffusers import DiffusionPipeline

    pipe = DiffusionPipeline.from_pretrained(
        args.pretrained_model_name_or_path, safety_checker=None
    ).to(args.device)

    lora_dir = args.lora_dir
    if lora_dir is None:
        lora_dir = os.path.join(
            args.lora_root,
            args.mvtec_name,
            args.anomaly_name,
            args.checkpoint_name,
        )

    lora_weight = os.path.join(lora_dir, "pytorch_lora_weights.bin")
    if not os.path.isfile(lora_weight):
        raise FileNotFoundError(f"LoRA weights not found: {lora_weight}")
    pipe.load_lora_weights(lora_dir)

    target_path = os.path.join(args.output_root, args.mvtec_name, args.anomaly_name)
    image_dir = os.path.join(target_path, "image")
    fg_dir = os.path.join(target_path, "fg")
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(fg_dir, exist_ok=True)

    cnt = len(os.listdir(image_dir))

    for i in range(cnt, args.num_images):
        images = pipe(
            prompt_blend=args.prompt_blend,
            prompt_fg=args.prompt_fg,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
        ).images

        images[0].save(os.path.join(image_dir, str(i) + ".png"))
        images[1].save(os.path.join(fg_dir, str(i) + ".png"))
        print(i)


if __name__ == "__main__":
    main()
 
