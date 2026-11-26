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
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--prompt-blend", default="a vfx with sks")
    parser.add_argument("--prompt-fg", default="sks")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import sys

    sys.path.insert(0, str(Path(args.branch_root).resolve()))

    import einops
    import torch
    from diffusers import DDPMScheduler, DiffusionPipeline
    from diffusers import UNet2DConditionModel

    class RefOnlyNoisedUNet(torch.nn.Module):
        def __init__(self, unet: UNet2DConditionModel, train_sched: DDPMScheduler, val_sched: DDPMScheduler) -> None:
            super().__init__()
            self.unet = unet
            self.train_sched = train_sched
            self.val_sched = val_sched

        def __getattr__(self, name: str):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.unet, name)

        def forward_cond(self, noisy_cond_lat, timestep, encoder_hidden_states, class_labels, ref_dict, is_cfg_guidance, **kwargs):
            if is_cfg_guidance:
                encoder_hidden_states = encoder_hidden_states[1:]
                class_labels = class_labels[1:] if class_labels is not None else None
            self.unet(
                noisy_cond_lat,
                timestep,
                encoder_hidden_states=encoder_hidden_states,
                class_labels=class_labels,
                cross_attention_kwargs=dict(mode="w", ref_dict=ref_dict),
                **kwargs,
            )

        def forward(
            self,
            sample,
            timestep,
            encoder_hidden_states,
            class_labels=None,
            *args,
            cross_attention_kwargs,
            down_block_res_samples=None,
            mid_block_res_sample=None,
            **kwargs,
        ):
            cond_lat = cross_attention_kwargs["cond_lat"]
            is_cfg_guidance = cross_attention_kwargs.get("is_cfg_guidance", False)

            noise = torch.randn_like(cond_lat)
            noisy_cond_lat = self.val_sched.add_noise(cond_lat, noise, timestep.reshape(-1))
            noisy_cond_lat = self.val_sched.scale_model_input(noisy_cond_lat, timestep.reshape(-1))
            ref_dict = {}

            condition_encoder_hidden_states = [
                encoder_states[0]
                for encoder_states in einops.rearrange(encoder_hidden_states, "(b f) h w -> b f h w", f=2)
            ]
            condition_encoder_hidden_states = torch.stack(condition_encoder_hidden_states)

            self.forward_cond(
                noisy_cond_lat,
                timestep,
                condition_encoder_hidden_states,
                class_labels,
                ref_dict,
                is_cfg_guidance,
                **kwargs,
            )
            weight_dtype = self.unet.dtype
            return self.unet(
                sample,
                timestep,
                encoder_hidden_states,
                *args,
                class_labels=class_labels,
                cross_attention_kwargs=dict(mode="r", ref_dict=ref_dict, is_cfg_guidance=is_cfg_guidance, timestep=timestep),
                down_block_additional_residuals=[x.to(dtype=weight_dtype) for x in down_block_res_samples]
                if down_block_res_samples is not None
                else None,
                mid_block_additional_residual=mid_block_res_sample.to(dtype=weight_dtype)
                if mid_block_res_sample is not None
                else None,
                **kwargs,
            )

    output_image_dir = Path(args.output_image_dir)
    output_fg_dir = Path(args.output_fg_dir)
    output_image_dir.mkdir(parents=True, exist_ok=True)
    output_fg_dir.mkdir(parents=True, exist_ok=True)

    pipe = DiffusionPipeline.from_pretrained(args.sd_model_dir, safety_checker=None)
    pipe = pipe.to(args.device)
    noise_scheduler = DDPMScheduler.from_pretrained(args.sd_model_dir, subfolder="scheduler")
    train_sched = DDPMScheduler.from_config(noise_scheduler.config)
    pipe.unet = RefOnlyNoisedUNet(pipe.unet, train_sched, noise_scheduler)
    pipe.load_lora_weights(args.checkpoint_path)

    zero = torch.zeros((1, 3, 512, 512), dtype=torch.float32, device=args.device)
    cond_lat = pipe.vae.encode(zero).latent_dist.sample()
    cond_lat = torch.cat([cond_lat, cond_lat], dim=0)
    cross_attention_kwargs = {"cond_lat": cond_lat}

    for i in range(args.num_images):
        generator = None
        if args.seed is not None:
            generator = torch.Generator(device=args.device).manual_seed(args.seed + i)
        output = pipe(
            prompt_blend=args.prompt_blend,
            prompt_fg=args.prompt_fg,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            cross_attention_kwargs=cross_attention_kwargs,
            generator=generator,
        )
        images = output.images
        images[0].save(output_image_dir / f"{i}.png")
        images[1].save(output_fg_dir / f"{i}.png")
        print(f"saved pair {i}")


if __name__ == "__main__":
    main()
