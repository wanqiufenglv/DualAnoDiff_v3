# Ascend 910B2 run notes

This directory is the Ascend 910B2 copy that sits next to the original `bcm-dual-interrelated_diff` directory. The original CUDA files remain unchanged.

## Files

- `start_ascend_910b2.sh`: single object/anomaly training entry.
- `train_all_ascend_910b2.sh`: batch training entry.
- `train_dreambooth_lora_single_background_ascend_910b2.py`: Ascend-compatible training copy.
- `inference_ascend_910b2.sh`: single object/anomaly inference entry.
- `inference_all_ascend_910b2.sh`: batch inference entry.
- `inference_test_tempt_ascend_910b2.py`: Ascend-compatible inference copy.
- `diffusers/`: local project copy used by the Ascend training and inference scripts.

## Environment prerequisites

The server/container must already provide:

- Ascend driver and CANN runtime.
- PyTorch and `torch_npu` versions that match the installed CANN version.
- `accelerate`, `diffusers`, `transformers`, `torchvision`, `Pillow`, `einops`, and the other project dependencies.
- Local model directory at `../stable-diffusion-v1-5` unless `MODEL_NAME` is overridden.
- MVTec-style dataset directory at `../datasets` unless `DATASETS_ROOT`, `INSTANCE_DIR`, or `MASK_DIR` is overridden.

The existing `../华为部署.txt` contains a container example based on CANN 8.0 RC3 and PyTorch 2.1.0.

## Single training job

```bash
cd /code/DualAnoDiff_v2/bcm-dual-interrelated_diff_ascend
bash start_ascend_910b2.sh
```

Common overrides:

```bash
DEVICE_ID=0 OBJECT_NAME=screw ANOMALY_NAME=manipulated_front bash start_ascend_910b2.sh
```

For multiple visible NPUs:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 NUM_PROCESSES=2 bash start_ascend_910b2.sh
```

## Batch training

```bash
cd /code/DualAnoDiff_v2/bcm-dual-interrelated_diff_ascend
bash train_all_ascend_910b2.sh
```

## Inference

```bash
cd /code/DualAnoDiff_v2/bcm-dual-interrelated_diff_ascend
bash inference_ascend_910b2.sh
```

Batch inference:

```bash
bash inference_all_ascend_910b2.sh
```

## What changed for Ascend

- Use `ASCEND_RT_VISIBLE_DEVICES` and `NPU_VISIBLE_DEVICES` instead of `CUDA_VISIBLE_DEVICES`.
- Export `DUALANODIFF_DEVICE_BACKEND=npu` so the Python copies initialize `torch_npu`.
- Default mixed precision is `bf16`.
- `xformers` and CUDA TF32 are not used on NPU.
- Random generators fall back to CPU on NPU to avoid device-generator incompatibilities in older torch-npu builds.
