from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch-root", required=True)
    parser.add_argument("--sd-model-dir", required=True)
    parser.add_argument("--input-image", required=True)
    parser.add_argument("--output-image-dir", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--strength", type=float, default=0.8)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--num-images", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--negative-prompt", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import sys

    sys.path.insert(0, str(Path(args.branch_root).resolve()))

    import torch
    from diffusers import StableDiffusionImg2ImgPipeline

    output_image_dir = Path(args.output_image_dir)
    output_image_dir.mkdir(parents=True, exist_ok=True)

    input_image = Image.open(args.input_image).convert("RGB")

    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(args.sd_model_dir, safety_checker=None)
    pipe = pipe.to(args.device)

    if args.checkpoint_path:
        ckpt_path = Path(args.checkpoint_path)
        if ckpt_path.exists():
            pipe.load_lora_weights(str(ckpt_path))
            print(f"loaded checkpoint from {ckpt_path}")
        else:
            print(f"checkpoint not found, using base model: {ckpt_path}")

    for i in range(args.num_images):
        generator = None
        if args.seed is not None:
            generator = torch.Generator(device=args.device).manual_seed(args.seed + i)

        output = pipe(
            prompt=args.prompt,
            image=input_image,
            strength=args.strength,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.num_inference_steps,
            negative_prompt=args.negative_prompt,
            generator=generator,
        )
        image = output.images[0]
        image.save(output_image_dir / f"{i}.png")
        print(f"saved img2img image {i}")


if __name__ == "__main__":
    main()
