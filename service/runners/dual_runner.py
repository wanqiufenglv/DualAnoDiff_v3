from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch-root", required=True)
    parser.add_argument("--sd-model-dir", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--output-image-dir", required=True)
    parser.add_argument("--output-fg-dir", required=True)
    parser.add_argument("--num-images", type=int, default=1)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=2.5)
    parser.add_argument("--prompt-blend", default="a vfx with sks")
    parser.add_argument("--prompt-fg", default="sks")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import sys

    sys.path.insert(0, str(Path(args.branch_root).resolve()))

    import torch
    from diffusers import DiffusionPipeline

    output_image_dir = Path(args.output_image_dir)
    output_fg_dir = Path(args.output_fg_dir)
    output_image_dir.mkdir(parents=True, exist_ok=True)
    output_fg_dir.mkdir(parents=True, exist_ok=True)

    pipe = DiffusionPipeline.from_pretrained(args.sd_model_dir, safety_checker=None)
    pipe = pipe.to(args.device)
    pipe.load_lora_weights(args.checkpoint_path)

    for i in range(args.num_images):
        generator = None
        if args.seed is not None:
            generator = torch.Generator(device=args.device).manual_seed(args.seed + i)

        output = pipe(
            prompt_blend=args.prompt_blend,
            prompt_fg=args.prompt_fg,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        )
        images = output.images
        images[0].save(output_image_dir / f"{i}.png")
        images[1].save(output_fg_dir / f"{i}.png")
        print(f"saved pair {i}")


if __name__ == "__main__":
    main()
