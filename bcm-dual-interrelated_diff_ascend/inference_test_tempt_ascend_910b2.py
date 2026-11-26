import argparse
import math
import os
from pathlib import Path

import einops
import torch
try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None
from PIL import Image, ImageFilter
from torchvision import transforms

from diffusers import DDPMScheduler, DiffusionPipeline, UNet2DConditionModel


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def ascend_requested():
    return os.environ.get("DUALANODIFF_DEVICE_BACKEND", "").lower() in {"npu", "ascend"}


def npu_is_available():
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def default_device():
    if ascend_requested():
        return "npu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def setup_ascend_device(device):
    if not str(device).startswith("npu"):
        return
    if torch_npu is None or not hasattr(torch, "npu"):
        raise RuntimeError(
            "Ascend NPU was requested, but torch_npu is not available. "
            "Install the torch-npu build that matches the server CANN/PyTorch versions."
        )
    if not torch.npu.is_available():
        raise RuntimeError("Ascend NPU was requested, but torch.npu.is_available() is False.")


def make_torch_generator(device, seed):
    if seed is None:
        return None
    device_type = str(device).split(":", 1)[0]
    generator_device = "cpu" if device_type == "npu" else device
    return torch.Generator(device=generator_device).manual_seed(seed)


class RefOnlyNoisedUNet(torch.nn.Module):
    def __init__(
        self,
        unet: UNet2DConditionModel,
        train_sched: DDPMScheduler,
        val_sched: DDPMScheduler,
    ) -> None:
        super().__init__()
        self.unet = unet
        self.train_sched = train_sched
        self.val_sched = val_sched

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.unet, name)

    def forward_cond(
        self,
        noisy_cond_lat,
        timestep,
        encoder_hidden_states,
        class_labels,
        ref_dict,
        is_cfg_guidance,
        **kwargs,
    ):
        if is_cfg_guidance:
            encoder_hidden_states = encoder_hidden_states[1:]
            if class_labels is not None:
                class_labels = class_labels[1:]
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
        condition_timestep = timestep
        if self.training:
            noisy_cond_lat = self.train_sched.add_noise(cond_lat, noise, condition_timestep)
            noisy_cond_lat = self.train_sched.scale_model_input(noisy_cond_lat, condition_timestep)
        else:
            condition_timestep = condition_timestep.reshape(-1)
            noisy_cond_lat = self.val_sched.add_noise(cond_lat, noise, condition_timestep)
            noisy_cond_lat = self.val_sched.scale_model_input(noisy_cond_lat, condition_timestep)

        ref_dict = {}
        condition_encoder_hidden_states = [
            encoder_states[0]
            for encoder_states in einops.rearrange(
                encoder_hidden_states, "(b f) h w -> b f h w", f=2
            )
        ]
        condition_encoder_hidden_states = torch.stack(condition_encoder_hidden_states)

        self.forward_cond(
            noisy_cond_lat,
            condition_timestep,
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
            cross_attention_kwargs=dict(
                mode="r",
                ref_dict=ref_dict,
                is_cfg_guidance=is_cfg_guidance,
                timestep=timestep,
            ),
            down_block_additional_residuals=[
                sample.to(dtype=weight_dtype) for sample in down_block_res_samples
            ]
            if down_block_res_samples is not None
            else None,
            mid_block_additional_residual=(
                mid_block_res_sample.to(dtype=weight_dtype)
                if mid_block_res_sample is not None
                else None
            ),
            **kwargs,
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate validation images with trained DualAnoDiff LoRA weights."
    )
    parser.add_argument("object_name", nargs="?", default="screw", help="MVTec object name.")
    parser.add_argument(
        "anomaly_name",
        nargs="?",
        default="manipulated_front",
        help="MVTec anomaly name.",
    )
    parser.add_argument(
        "--pretrained_model_name_or_path",
        default=str(PROJECT_ROOT / "stable-diffusion-v1-5"),
        help="Path to the base Stable Diffusion model.",
    )
    parser.add_argument(
        "--lora_dir",
        default="/app/DualAnoDiff_v2/bcm-dual-interrelated_diff/bcm_all_generate/screw/manipulated_front/checkpoint-2000",
        help="Directory containing pytorch_lora_weights.bin. Defaults to bcm_all_generate/<object>/<anomaly>.",
    )
    parser.add_argument(
        "--dataset_root",
        default=str(PROJECT_ROOT / "datasets"),
        help="Root of MVTec-style dataset.",
    )
    parser.add_argument(
        "--instance_data_dir",
        default=None,
        help="Directory with source instance images. Defaults to dataset_root/<object>/test/<anomaly>.",
    )
    parser.add_argument(
        "--condition_data_dir",
        default=None,
        help="Directory with condition masks. Defaults to dataset_root/<object>/ground_truth/<anomaly>.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory. Defaults to generate_data/<object>/<anomaly> under this project.",
    )
    parser.add_argument("--num_images", type=int, default=50, help="Total images to generate.")
    parser.add_argument(
        "--num_inference_steps", type=int, default=50, help="Diffusion inference steps."
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=None,
        help="CFG scale. Defaults to 1.2 for screw, otherwise 2.0.",
    )
    parser.add_argument(
        "--condition_refresh_interval",
        type=int,
        default=None,
        help="How often to switch condition image. Defaults to 10 for screw, otherwise 50.",
    )
    parser.add_argument(
        "--use_all_conditions",
        action="store_true",
        help="Use every source image as a condition instead of the first training-like third.",
    )
    parser.add_argument("--prompt_blend", default="a vfx with sks")
    parser.add_argument("--prompt_fg", default="sks")
    parser.add_argument(
        "--binarize_fg",
        action="store_true",
        help="Threshold the generated fg output before saving it as a binary mask.",
    )
    parser.add_argument(
        "--fg_threshold",
        type=int,
        default=128,
        help="Threshold for --binarize_fg. Pixels >= threshold become 255; others become 0.",
    )
    parser.add_argument(
        "--fg_source",
        choices=["generated", "gt_mask"],
        default="generated",
        help="Source for files saved under fg. generated keeps images[1]; gt_mask saves the matched GT mask.",
    )
    parser.add_argument(
        "--fg_mask_dilate",
        type=int,
        default=0,
        help="Odd dilation kernel for --fg_source gt_mask; 0 saves the original GT mask.",
    )
    parser.add_argument(
        "--condition_mode",
        choices=["masked_anomaly", "dilated_masked_anomaly", "neutral", "object_removed"],
        default="masked_anomaly",
        help=(
            "How to build the reference condition image. masked_anomaly keeps the original behavior; "
            "dilated_masked_anomaly expands the anomaly mask safely; neutral/object_removed are diagnostic only."
        ),
    )
    parser.add_argument(
        "--mask_dilate",
        type=int,
        default=0,
        help="Odd dilation kernel size for condition_mode=dilated_masked_anomaly; 0 disables dilation.",
    )
    parser.add_argument(
        "--object_threshold",
        type=int,
        default=180,
        help="Diagnostic only: grayscale threshold for condition_mode=object_removed.",
    )
    parser.add_argument(
        "--object_dilate",
        type=int,
        default=31,
        help="Odd dilation kernel size for condition_mode=object_removed.",
    )
    parser.add_argument(
        "--composite_output",
        action="store_true",
        help="Save final images by compositing generated pixels only inside the anomaly mask.",
    )
    parser.add_argument(
        "--composite_dilate",
        type=int,
        default=15,
        help="Odd dilation kernel size for the output compositing mask.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=default_device())
    parser.add_argument(
        "--torch_dtype",
        choices=["auto", "float16", "float32", "bfloat16"],
        default="auto",
        help="Model dtype. auto uses bfloat16 on NPU, float16 on CUDA, and float32 on CPU.",
    )
    parser.add_argument(
        "--start_index",
        type=int,
        default=None,
        help="First output index. Defaults to resuming after existing images.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate paths and image-mask matching without loading the model.",
    )
    return parser.parse_args()


def resolve_paths(args):
    dataset_root = Path(args.dataset_root)
    instance_data_dir = (
        Path(args.instance_data_dir)
        if args.instance_data_dir
        else dataset_root / args.object_name / "test" / args.anomaly_name
    )
    condition_data_dir = (
        Path(args.condition_data_dir)
        if args.condition_data_dir
        else dataset_root / args.object_name / "ground_truth" / args.anomaly_name
    )
    lora_dir = (
        Path(args.lora_dir)
        if args.lora_dir
        else SCRIPT_DIR / "bcm_all_generate" / args.object_name / args.anomaly_name
    )
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else SCRIPT_DIR / "generate_data" / args.object_name / args.anomaly_name
    )
    return instance_data_dir, condition_data_dir, lora_dir, output_dir


def require_path(path: Path, description: str):
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")


def image_files(path: Path):
    return sorted(
        file for file in path.iterdir() if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    )


def resolve_aux_image_path(root: Path, instance_image_path: Path, preferred_mask_suffix=False):
    candidates = []
    if preferred_mask_suffix:
        candidates.append(root / f"{instance_image_path.stem}_mask{instance_image_path.suffix}")
    candidates.append(root / instance_image_path.name)
    if not preferred_mask_suffix:
        candidates.append(root / f"{instance_image_path.stem}_mask{instance_image_path.suffix}")

    for candidate in candidates:
        if candidate.exists():
            return candidate

    tried = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Could not match mask for {instance_image_path}. Tried: {tried}")


def build_condition_image(
    instance_path: Path,
    condition_path: Path,
    mode: str = "masked_anomaly",
    mask_dilate: int = 0,
    object_threshold: int = 180,
    object_dilate: int = 31,
) -> Image.Image:
    instance_image = Image.open(instance_path).convert("RGB")

    if mode == "neutral":
        return Image.new("RGB", instance_image.size, (128, 128, 128))

    if mode == "object_removed":
        threshold = max(0, min(255, object_threshold))
        kernel_size = max(1, object_dilate)
        if kernel_size % 2 == 0:
            kernel_size += 1

        object_mask = instance_image.convert("L").point(lambda p: 255 if p < threshold else 0)
        object_mask = object_mask.filter(ImageFilter.MaxFilter(kernel_size))
        background_mask = Image.eval(object_mask, lambda p: 255 - p)
        result = Image.new("RGB", instance_image.size, (128, 128, 128))
        result.paste(instance_image, mask=background_mask)
        return result

    condition = Image.open(condition_path).convert("L")
    if mode == "dilated_masked_anomaly" and mask_dilate > 1:
        kernel_size = mask_dilate if mask_dilate % 2 == 1 else mask_dilate + 1
        condition = condition.filter(ImageFilter.MaxFilter(kernel_size))
    condition = Image.eval(condition, lambda p: 255 - p)
    result = Image.new("RGBA", instance_image.size)
    result.paste(instance_image, mask=condition)
    return result.convert("RGB")


def make_output_composite(
    generated_image: Image.Image,
    instance_path: Path,
    condition_path: Path,
    composite_dilate: int,
) -> Image.Image:
    base = Image.open(instance_path).convert("RGB").resize(generated_image.size, Image.Resampling.BILINEAR)
    mask = Image.open(condition_path).convert("L").resize(generated_image.size, Image.Resampling.BILINEAR)
    if composite_dilate > 1:
        kernel_size = composite_dilate if composite_dilate % 2 == 1 else composite_dilate + 1
        mask = mask.filter(ImageFilter.MaxFilter(kernel_size))

    result = base.copy()
    result.paste(generated_image.convert("RGB"), mask=mask)
    return result


def binarize_mask(mask_image: Image.Image, threshold: int) -> Image.Image:
    threshold = max(0, min(255, threshold))
    mask = mask_image.convert("L")
    return mask.point(lambda p: 255 if p >= threshold else 0)


def make_fg_mask_from_condition(
    condition_path: Path,
    output_size: tuple[int, int],
    fg_mask_dilate: int,
    threshold: int,
) -> Image.Image:
    mask = binarize_mask(Image.open(condition_path), threshold)
    if fg_mask_dilate > 1:
        kernel_size = fg_mask_dilate if fg_mask_dilate % 2 == 1 else fg_mask_dilate + 1
        mask = mask.filter(ImageFilter.MaxFilter(kernel_size))
    return mask.resize(output_size, Image.Resampling.NEAREST)


def make_condition_latents(
    pipe,
    image_transform,
    instance_path,
    condition_path,
    device,
    use_cfg,
    condition_mode,
    mask_dilate,
    object_threshold,
    object_dilate,
):
    condition = build_condition_image(
        instance_path,
        condition_path,
        mode=condition_mode,
        mask_dilate=mask_dilate,
        object_threshold=object_threshold,
        object_dilate=object_dilate,
    )
    condition = image_transform(condition).to(dtype=pipe.vae.dtype, device=device)

    with torch.no_grad():
        condition_lat = pipe.vae.encode(condition.unsqueeze(0)).latent_dist.sample()

        if use_cfg:
            negative_lat = pipe.vae.encode(torch.zeros_like(condition.unsqueeze(0))).latent_dist.sample()
            condition_lat = torch.cat([negative_lat, condition_lat])

    return {"cond_lat": condition_lat}


def existing_image_count(image_dir: Path) -> int:
    if not image_dir.exists():
        return 0
    return len(image_files(image_dir))


def move_text_encoder_lora_to_device(pipe, device, dtype):
    lora_attn_procs = getattr(pipe, "text_encoder_lora_attn_procs", None)
    if not lora_attn_procs:
        return
    for lora_attn_proc in lora_attn_procs.values():
        lora_attn_proc.to(device=device, dtype=dtype)


def select_dtype(args):
    if args.torch_dtype == "float16":
        return torch.float16
    if args.torch_dtype == "float32":
        return torch.float32
    if args.torch_dtype == "bfloat16":
        return torch.bfloat16
    if args.device.startswith("npu"):
        return torch.bfloat16
    return torch.float16 if args.device.startswith("cuda") else torch.float32


def main():
    args = parse_args()
    setup_ascend_device(args.device)
    instance_data_dir, condition_data_dir, lora_dir, output_dir = resolve_paths(args)

    require_path(Path(args.pretrained_model_name_or_path), "Base model")
    require_path(instance_data_dir, "Instance image directory")
    require_path(condition_data_dir, "Condition mask directory")
    require_path(lora_dir / "pytorch_lora_weights.bin", "LoRA weights")

    image_dir = output_dir / "image"
    fg_dir = output_dir / "fg"
    raw_image_dir = output_dir / "raw_image"

    instance_files = image_files(instance_data_dir)
    if not instance_files:
        raise ValueError(f"No source images found in {instance_data_dir}")

    if not args.use_all_conditions:
        keep = max(1, math.ceil(len(instance_files) / 3))
        instance_files = instance_files[:keep]

    condition_pairs = [
        (instance_path, resolve_aux_image_path(condition_data_dir, instance_path, True))
        for instance_path in instance_files
    ]

    guidance_scale = args.guidance_scale
    if guidance_scale is None:
        guidance_scale = 1.2 if args.object_name == "screw" else 2.0

    refresh_interval = args.condition_refresh_interval
    if refresh_interval is None:
        refresh_interval = 10 if args.object_name == "screw" else 50

    if args.dry_run:
        print(f"Base model: {args.pretrained_model_name_or_path}")
        print(f"LoRA: {lora_dir}")
        print(f"Instance images: {instance_data_dir}")
        print(f"Condition masks: {condition_data_dir}")
        print(f"Output: {output_dir}")
        print(f"Matched {len(condition_pairs)} condition image(s).")
        print(f"guidance_scale={guidance_scale}, condition_refresh_interval={refresh_interval}")
        print(f"condition_mode={args.condition_mode}, mask_dilate={args.mask_dilate}")
        print(f"binarize_fg={args.binarize_fg}, fg_threshold={args.fg_threshold}")
        print(f"fg_source={args.fg_source}, fg_mask_dilate={args.fg_mask_dilate}")
        print(f"composite_output={args.composite_output}, composite_dilate={args.composite_dilate}")
        return

    image_dir.mkdir(parents=True, exist_ok=True)
    fg_dir.mkdir(parents=True, exist_ok=True)
    if args.composite_output:
        raw_image_dir.mkdir(parents=True, exist_ok=True)

    torch_dtype = select_dtype(args)
    print(f"Loading base model: {args.pretrained_model_name_or_path}")
    print(f"Loading LoRA: {lora_dir}")
    pipe = DiffusionPipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        safety_checker=None,
        torch_dtype=torch_dtype,
    )
    noise_scheduler = DDPMScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler"
    )
    train_sched = DDPMScheduler.from_config(noise_scheduler.config)
    pipe.unet = RefOnlyNoisedUNet(pipe.unet, train_sched, noise_scheduler)
    pipe = pipe.to(args.device)
    pipe.load_lora_weights(str(lora_dir))
    move_text_encoder_lora_to_device(pipe, args.device, torch_dtype)
    pipe.set_progress_bar_config(disable=False)

    image_transform = transforms.Compose(
        [
            transforms.Resize(512, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    generator = None
    if args.seed is not None:
        generator = make_torch_generator(args.device, args.seed)

    start_index = args.start_index
    if start_index is None:
        start_index = existing_image_count(image_dir)

    if start_index >= args.num_images:
        print(f"Nothing to do: {image_dir} already has {start_index} images.")
        return

    condition_index = (start_index // refresh_interval) % len(condition_pairs)
    cak = None

    print(f"Writing outputs to: {output_dir}")
    print(f"Using {len(condition_pairs)} condition image(s). Generating {start_index}..{args.num_images - 1}")

    for i in range(start_index, args.num_images):
        if cak is None or (i - start_index) % refresh_interval == 0:
            instance_path, condition_path = condition_pairs[condition_index]
            print(f"Condition {condition_index}: {instance_path.name} + {condition_path.name}")
            cak = make_condition_latents(
                pipe,
                image_transform,
                instance_path,
                condition_path,
                args.device,
                use_cfg=guidance_scale > 1.0,
                condition_mode=args.condition_mode,
                mask_dilate=args.mask_dilate,
                object_threshold=args.object_threshold,
                object_dilate=args.object_dilate,
            )
            condition_index = (condition_index + 1) % len(condition_pairs)

        with torch.no_grad():
            images = pipe(
                prompt_blend=args.prompt_blend,
                prompt_fg=args.prompt_fg,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=guidance_scale,
                cross_attention_kwargs=cak,
                generator=generator,
            ).images

        if args.composite_output:
            images[0].save(raw_image_dir / f"{i}.png")
            final_image = make_output_composite(
                images[0],
                instance_path,
                condition_path,
                args.composite_dilate,
            )
            final_image.save(image_dir / f"{i}.png")
        else:
            images[0].save(image_dir / f"{i}.png")
        if args.fg_source == "gt_mask":
            fg_image = make_fg_mask_from_condition(
                condition_path,
                images[0].size,
                args.fg_mask_dilate,
                args.fg_threshold,
            )
        else:
            fg_image = binarize_mask(images[1], args.fg_threshold) if args.binarize_fg else images[1]
        fg_image.save(fg_dir / f"{i}.png")
        print(f"Saved {i}")


if __name__ == "__main__":
    main()


# Example:
# ASCEND_RT_VISIBLE_DEVICES=0 python inference_test_tempt_ascend_910b2.py screw manipulated_front --device npu
