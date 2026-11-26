# DualAnoDiff：少样本异常图像生成与异常定位

本项目用于在异常样本较少的情况下，生成更多异常图像及对应的异常区域标注，再用这些数据训练、评估异常检测与定位模型。项目基于 **DualAnoDiff（双关联扩散模型）**，同时保留 NVIDIA GPU 实现和华为 Ascend 910B2 NPU 适配实现。

扩散模型通过逐步去除噪声生成图像。本项目的两个关联分支分别生成完整图像和异常前景，使异常外观与位置尽量保持一致。BCM 是背景约束模块，用于引入背景、形状等参考信息，减少少样本生成时的结构变形。

> 本文按当前源码和脚本整理。命令面向 Linux / Bash 或相应容器，不是 Windows PowerShell 命令。当前代码快照不含数据集、基础模型和训练权重，需要自行准备；本文命令未经过 GPU / NPU 端到端实机验证。

## 1. 项目目的与应用场景

### 项目目的

- **扩充异常数据**：从少量异常图像及其标注中学习，生成更多训练样本。
- **保留背景与主体结构**：通过背景约束，尽量只改变需要生成异常的区域。
- **提供异常区域标注**：输出异常前景，或使用参考图像的真实掩膜，构造图像与标注配对数据。掩膜是标出异常位置的图像，通常白色表示异常、黑色表示正常。
- **验证数据增强效果**：用正常图像和合成异常图像训练定位网络，再计算检测、定位指标。
- **支持不同计算设备**：提供 CUDA GPU 和 Ascend 910B2 NPU 的生成训练、推理入口，以及定位评估入口。CUDA 是 NVIDIA GPU 的计算平台；NPU 是昇腾等平台用于神经网络计算的处理器。

### 应用场景

| 场景 | 使用方式 | 使用边界 |
| --- | --- | --- |
| 工业缺陷检测 | 生成螺钉损伤、表面划痕、零件破损等样本 | 当前脚本主要采用 MVTec AD 工业异常数据集格式 |
| 少样本数据增强 | 按“物体类别 / 异常类型”分别训练模型 | 默认流程不保证只使用 1 张图，数量由加载逻辑决定 |
| 像素级异常定位 | 用合成图像与掩膜训练分割网络 | 需要另外训练定位模型，不能直接用生成模型权重评估 |
| GPU / 昇腾环境实验 | 比较不同硬件、精度与参数下的效果 | 必须记录软件版本、权重和数据划分 |
| 其他领域图像研究 | 按相同格式准备数据后探索迁移，例如遥感异常样本增强 | 当前代码不等同于已验证的遥感解译系统，需要单独验证效果 |

## 2. 工作流程与项目结构

推荐先跑通带 BCM 的单类别流程：

```text
真实异常图像 + 异常掩膜 + Stable Diffusion v1.5 基础模型
    -> 训练 DualAnoDiff / BCM 的 LoRA 权重
    -> 推理生成异常图像与前景 / 掩膜
    -> 整理为 image/ 和 mask/ 配对数据
    -> 与真实正常图像一起训练异常定位网络
    -> 在真实数据上评估检测与定位指标
```

LoRA 是只训练少量附加参数的微调方法；checkpoint 是训练过程中保存的权重检查点。本项目有两种不同的模型权重：

| 权重类型 | 常见位置 / 文件 | 用途 |
| --- | --- | --- |
| 生成模型 LoRA 权重 | `bcm_all_generate/<物体>/<异常>/checkpoint-2000/pytorch_lora_weights.bin` | 生成异常图像 |
| 定位网络权重 | `eval/checkpoints/localization_single/<物体>_<异常>.pckl` | 检测与定位评估 |

```text
DualAnoDiff_v3/
|-- dual-interrelated_diff/             # 基础双关联扩散模型，GPU 版本
|-- bcm-dual-interrelated_diff/         # 带背景约束的 GPU 版本
|   |-- start.sh                       # 单物体 / 单异常类型训练
|   |-- inference.sh                   # 原有推理示例，含固定服务器路径
|   |-- inference_test_tempt.py         # 可通过参数指定路径的推理程序
|   `-- diffusers/                     # 项目修改过的本地生成框架
|-- bcm-dual-interrelated_diff_ascend/  # Ascend 910B2 适配版本
|   |-- start_ascend_910b2.sh
|   |-- train_all_ascend_910b2.sh
|   |-- inference_ascend_910b2.sh
|   |-- inference_all_ascend_910b2.sh
|   `-- test_localization_single_ascend_910b2.sh
|-- eval/                             # 定位网络训练、评估及生成质量实验
|-- service/                          # FastAPI 服务
|-- tests/                            # 服务与配置测试
|-- config.json                       # 服务路径与默认设备配置
|-- requirements.txt                  # 原环境依赖快照
|-- requirements-api.txt              # 服务附加依赖
|-- stable-diffusion-v1-5/             # 自行准备：基础模型
`-- datasets/                         # 自行准备：MVTec 风格数据
```

各生成分支包含定制的 `diffusers/`。Diffusers 是扩散模型运行框架，这里的实现已经修改，不能简单用最新版官方包替代。执行命令时应进入相应分支目录，确保加载该分支的本地实现。

## 3. 环境准备

### 3.1 通用说明

建议使用独立 Python 环境，并将 GPU、NPU 环境分开。默认生成训练分辨率为 `512 × 512`，单设备 batch size（每批样本数）为 `4`，梯度累积步数为 `4`；内存不足时需要修改训练脚本中的相关参数。

`requirements.txt` 是已有环境的导出快照，包含 `包名 @ file:///croot/...` 等本地构建路径和 Conda 自身依赖，**不适合直接作为跨机器安装清单**。其中记录了 `torch==2.2.0`、`torchvision==0.17.0`、`accelerate==0.24.1`、`transformers==4.30.2` 等版本，但不代表所有硬件组合均经过验证。

### 3.2 NVIDIA GPU

先安装与 NVIDIA 驱动兼容的 PyTorch / CUDA 组合。以下以依赖快照中的 PyTorch 2.2.0 和 CUDA 12.1 安装源为例，**不是完整且已验证的环境锁定文件**：

```bash
python -m pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 \
  --index-url https://download.pytorch.org/whl/cu121

python -m pip install \
  accelerate==0.24.1 transformers==4.30.2 \
  numpy==1.24.3 Pillow==9.4.0 \
  scipy==1.10.1 scikit-learn==1.3.2 scikit-image==0.22.0 \
  einops safetensors "huggingface_hub>=0.23,<1.0" \
  tensorboard==2.15.0 matplotlib==3.8.0

nvidia-smi
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print('devices:', torch.cuda.device_count())"

# 首次使用时配置当前机器的运行方式；单卡示例选择单机、单进程。
accelerate config
```

检查是否导入正确的本地框架：

```bash
cd /path/to/DualAnoDiff_v3/bcm-dual-interrelated_diff
python -c "import diffusers; print(diffusers.__version__); print(diffusers.__file__)"
```

输出路径应指向当前分支的 `diffusers/__init__.py`，而不是只指向环境的 `site-packages`。安装或导入成功不代表训练已验证通过。

### 3.3 Ascend 910B2 NPU

昇腾环境需要以下组件，版本须按华为兼容性说明匹配：

- Ascend 驱动与固件。
- CANN：昇腾计算软件栈，负责运行底层算子。
- 相匹配的 PyTorch、`torch_npu` 和 `torchvision`；`torch_npu` 是 PyTorch 的昇腾设备适配包。
- `accelerate`、`transformers`、`Pillow`、`einops`、`numpy`、`scipy`、`scikit-learn`、`tensorboard` 等项目依赖。

**不要在 NPU 环境中执行前面的 CUDA 版 PyTorch 安装命令，也不要用依赖快照覆盖已配好的昇腾 PyTorch。**

```bash
# 路径以服务器的实际安装位置为准。
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
python -c "import torch, torch_npu; print(torch.__version__); print('NPU:', torch.npu.is_available()); print('devices:', torch.npu.device_count())"
```

当前 `start_ascend_910b2.sh` 开头会检查 `/usr/local/Ascend/ascend-toolkit/set_env.sh`，缺失时直接退出。如果服务器仅有 `latest/set_env.sh` 或安装在其他位置，需先调整脚本中的 `ASCEND_ENV`。

容器示例见 `华为部署.txt`，但其中镜像名称、挂载目录和 `DualAnoDiff_v2` 路径是历史环境配置。使用容器时，需要配置正确的设备透传、驱动和项目挂载，不能原样套用旧机器地址。

### 3.4 基础模型

下载完整的 [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)，放到项目根目录。使用 Git 下载时，需要 Git LFS 拉取实际权重，而不只是权重指针：

```bash
cd /path/to/DualAnoDiff_v3
git lfs install
git clone https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
```

模型目录应包含 `model_index.json` 以及 `unet/`、`vae/`、`text_encoder/`、`tokenizer/`、`scheduler/` 等组件。模型在其他位置时，通过 `MODEL_NAME` 或 `--pretrained_model_name_or_path` 指定。

## 4. 数据准备与划分限制

以 `screw / manipulated_front` 为例：

```text
datasets/
`-- screw/
    |-- train/
    |   `-- good/                    # 正常训练图像
    |-- test/
    |   |-- good/                    # 正常评估图像
    |   `-- manipulated_front/
    |       |-- 000.png
    |       `-- 001.png
    `-- ground_truth/
        `-- manipulated_front/
            |-- 000_mask.png
            `-- 001_mask.png
```

- 图像与掩膜必须一一对应、尺寸一致，建议使用 PNG。对于 `000.png`，当前 BCM 训练、推理支持 `000.png` 或 `000_mask.png` 形式的配套掩膜；定位评估也支持这两种 PNG 命名。
- 训练会从真实掩膜生成膨胀后的条件掩膜，写入 `generated_conditions/`，不覆盖原始标注。膨胀是扩大白色区域的操作，用于隐藏更多异常附近内容。
- 生成训练输入目录只放图像，不要混入子目录或说明文件；当前加载器直接枚举目录内容。

**正式实验前必须统一数据划分。** 当前 BCM GPU / NPU 生成训练代码取 `os.listdir()` 返回列表的前 `ceil(N/3)` 张，未先排序；定位训练内评估和独立评估则排序后跳过前 `floor(N/3)` 张，使用剩余异常图像与正常测试图像。这里 `ceil` 表示向上取整，`floor` 表示向下取整。

因此，当前代码不能自动保证生成训练与评估互不重叠，尤其在目录顺序不同或样本数不能被 3 整除时。定位训练还会按每轮评估指标选择最佳权重，这个评估集参与了模型选择，不能直接当作完全独立的最终测试集。

正式报告指标前，应固定训练、验证、测试样本清单，调整相应加载逻辑，确保最终测试样本不参与生成训练、条件输入或模型选择。下文是执行现有代码的操作示例，不代表已经建立严格的数据隔离。

## 5. GPU：生成模型训练与推理

下文优先使用 BCM 分支。先在 Bash 中设置项目根目录，后续命令沿用该变量：

```bash
export PROJECT_ROOT=/path/to/DualAnoDiff_v3
```

### 5.1 单类别训练

```bash
cd "$PROJECT_ROOT/bcm-dual-interrelated_diff"

CUDA_VISIBLE_DEVICES=0 \
OBJECT_NAME=screw \
ANOMALY_NAME=manipulated_front \
MAX_TRAIN_STEPS=2000 \
RANK=16 \
LEARNING_RATE=2e-5 \
SEED=42 \
bash start.sh
```

`start.sh` 默认 GPU 编号是 `1`，示例显式改为 `0`。脚本先准备条件掩膜，再通过 `accelerate launch` 启动训练。默认输出：

```text
bcm-dual-interrelated_diff/
|-- generated_conditions/screw/manipulated_front_dilate31/
`-- bcm_all_generate/screw/manipulated_front/
    |-- checkpoint-500/
    |-- checkpoint-1000/
    |-- checkpoint-1500/
    `-- checkpoint-2000/
```

Python 程序默认每 `500` 步保存检查点；实际目录以训练输出为准。常用变量如下：

| 变量 | 默认值 / 含义 |
| --- | --- |
| `OBJECT_NAME` / `ANOMALY_NAME` | `screw` / `manipulated_front` |
| `MODEL_NAME` | 根目录下的 `stable-diffusion-v1-5` |
| `INSTANCE_DIR` / `MASK_DIR` | 对应异常图像目录 / 真实掩膜目录 |
| `OUTPUT_DIR` | 当前分支的 `bcm_all_generate/<物体>/<异常>` |
| `CONDITION_MASK_DILATE` | `31`，条件掩膜的膨胀核大小 |
| `MAX_TRAIN_STEPS` / `LEARNING_RATE` / `RANK` | `2000` / `2e-5` / `16`；rank 决定 LoRA 附加参数规模 |
| `TRAIN_TEXT_ENCODER` | `0`，默认不训练文本编码器 |
| `USE_PRIOR_PRESERVATION` | `0`，保持关闭；当前双分支批处理未完整支持先验保持功能 |

可用 `CUDA_VISIBLE_DEVICES=0 DRY_RUN=1 bash start.sh` 查看参数，但它仍会读取真实掩膜并写入 `generated_conditions/`，不是完全无写入检查。

### 5.2 推理生成

现有 `inference.sh` 固定了旧服务器路径和 GPU 编号。换机器时，可先修改它，或直接使用下面的参数化入口：

```bash
cd "$PROJECT_ROOT/bcm-dual-interrelated_diff"

CUDA_VISIBLE_DEVICES=0 python inference_test_tempt.py screw manipulated_front \
  --pretrained_model_name_or_path "$PROJECT_ROOT/stable-diffusion-v1-5" \
  --lora_dir "$PROJECT_ROOT/bcm-dual-interrelated_diff/bcm_all_generate/screw/manipulated_front/checkpoint-2000" \
  --instance_data_dir "$PROJECT_ROOT/datasets/screw/test/manipulated_front" \
  --condition_data_dir "$PROJECT_ROOT/datasets/screw/ground_truth/manipulated_front" \
  --output_dir "$PROJECT_ROOT/bcm-dual-interrelated_diff/generate_data/screw/manipulated_front" \
  --num_images 100 --num_inference_steps 50 --guidance_scale 1.0 \
  --condition_refresh_interval 1 \
  --condition_mode dilated_masked_anomaly --mask_dilate 0 \
  --binarize_fg --fg_threshold 128 \
  --fg_source gt_mask --fg_mask_dilate 0 \
  --composite_output --composite_dilate 0 \
  --start_index 0 --seed 42 --device cuda:0 --torch_dtype float32
```

参数说明：

- `--num_images 100 --start_index 0`：生成编号 `0.png` 至 `99.png`；重跑相同编号会覆盖文件。`num_images` 是编号上界，不是从任意起点额外增加的数量。
- `--guidance_scale`：文本引导强度；`--condition_refresh_interval 1` 表示每张图切换参考条件。
- `--fg_source gt_mask`：把参考条件的真实掩膜保存到 `fg/`，不是模型新预测的掩膜。
- `--composite_output`：只把掩膜区域内的生成内容合成回参考图像，其他位置保留原图；合成前的生成图另存到 `image_raw/`。
- `--fg_source generated`：改为保存模型生成的前景；它不一定是可靠的分割标注，需要另行分割或质检。

本示例不加 `--use_all_conditions`，默认使用排序后的前约三分之一图像作为条件，但仍不能消除第 4 节的数据划分问题。原 GPU 推理脚本和 NPU 推理脚本包含该选项，会使用指定目录内全部图像作为条件，不能直接用于严格隔离的测试实验。

## 6. NPU：Ascend 910B2 生成模型训练与推理

### 6.1 单类别训练

```bash
export PROJECT_ROOT=/path/to/DualAnoDiff_v3
cd "$PROJECT_ROOT/bcm-dual-interrelated_diff_ascend"

DEVICE_ID=0 \
OBJECT_NAME=screw \
ANOMALY_NAME=manipulated_front \
MAX_TRAIN_STEPS=2000 \
MIXED_PRECISION=no \
bash start_ascend_910b2.sh
```

脚本默认 `MIXED_PRECISION=bf16`，示例显式使用 `no`，关闭混合精度、以 FP32 为主运行。BF16 是较低精度的浮点格式，可节省内存，但已有部署记录提示部分环境出现过类型不匹配；建议先验证 FP32，再验证 BF16。FP32 也不能规避所有算子或版本兼容问题。

脚本会设置 `ASCEND_RT_VISIBLE_DEVICES`、`NPU_VISIBLE_DEVICES`、`DUALANODIFF_DEVICE_BACKEND=npu`，调用 NPU 专用训练程序。模型与条件掩膜写入 **NPU 分支自己的目录**，与 GPU 分支分开。

### 6.2 批量训练

```bash
cd "$PROJECT_ROOT/bcm-dual-interrelated_diff_ascend"

# 仅枚举可训练组合，不执行训练。
DRY_RUN=1 bash train_all_ascend_910b2.sh

# 顺序训练 datasets/ 下有对应掩膜的异常类型，跳过 good。
DEVICE_ID=0 MIXED_PRECISION=no bash train_all_ascend_910b2.sh
```

自定义数据根目录使用 `DATASETS_ROOT=/data/my_datasets`。批量训练默认遇到失败会退出，不是自动分配多张 NPU 的并行任务队列。

单任务脚本也提供 `ASCEND_RT_VISIBLE_DEVICES=0,1 NUM_PROCESSES=2` 参数，但是否正确启用分布式训练还取决于 Accelerate 配置与版本。建议先验证单卡，不把设置进程数等同于已经验证多卡支持。

### 6.3 单类别推理

```bash
cd "$PROJECT_ROOT/bcm-dual-interrelated_diff_ascend"

DEVICE_ID=0 \
OBJECT_NAME=screw \
ANOMALY_NAME=manipulated_front \
LORA_DIR="$PROJECT_ROOT/bcm-dual-interrelated_diff_ascend/bcm_all_generate/screw/manipulated_front/checkpoint-2000" \
OUTPUT_DIR="$PROJECT_ROOT/bcm-dual-interrelated_diff_ascend/generate_data/screw/manipulated_front" \
NUM_IMAGES=100 \
TORCH_DTYPE=float32 \
bash inference_ascend_910b2.sh
```

注意：单类别脚本默认读取 `checkpoint-1000`、默认输出目录带 `_composite` 后缀、默认精度为 `bfloat16`。示例显式改为 `checkpoint-2000`、无后缀异常目录及 `float32`，以便衔接后续定位训练。

该 Shell 入口固定使用全部条件、真实掩膜前景和合成输出。要限制条件样本，可通过 `INSTANCE_DIR`、`CONDITION_DIR` 指向独立条件目录，或直接执行 `inference_test_tempt_ascend_910b2.py` 自行控制参数。注意生成训练本身仍会对指定输入目录执行约三分之一截取。

### 6.4 批量推理

```bash
cd "$PROJECT_ROOT/bcm-dual-interrelated_diff_ascend"

DEVICE_ID=0 \
LORA_CHECKPOINT_NAME=checkpoint-2000 \
NUM_IMAGES=100 \
TORCH_DTYPE=float32 \
bash inference_all_ascend_910b2.sh
```

脚本顺序遍历数据集，跳过缺失数据或 LoRA 检查点的组合。可以通过 `DATASETS_ROOT`、`LORA_ROOT`、`OUTPUT_ROOT` 修改根目录，通过 `DRY_RUN=1` 仅枚举可执行组合。

批量推理默认输出到 `<异常名>_composite/`。后续定位训练要求目录名与 `ANOMALY_NAME` 一致，需要先整理为无后缀目录，或使用第 6.3 节的单类别命令指定输出目录。当前脚本使用 `${OUTPUT_SUFFIX:-_composite}`，把 `OUTPUT_SUFFIX` 设为空字符串也会回退到默认后缀，不能借此去掉后缀。

## 7. 整理生成数据

上述合成推理输出通常为：

```text
generate_data/screw/manipulated_front/
|-- image/         # 最终合成图像
|-- image_raw/     # 合成前的原始生成图像
`-- fg/            # 前景；本文 gt_mask 示例中为真实二值掩膜
```

定位训练读取 `image/` 和 `mask/`，**不会自动把 `fg/` 当成 `mask/`**。确认使用 `gt_mask`，并检查图像与掩膜位置匹配后，可整理为：

```bash
# NPU 结果请把分支名改为 bcm-dual-interrelated_diff_ascend。
export GENERATED_PAIR="$PROJECT_ROOT/bcm-dual-interrelated_diff/generate_data/screw/manipulated_front"

python - <<'PY'
import os
import shutil
from pathlib import Path
from PIL import Image

root = Path(os.environ['GENERATED_PAIR'])
files = sorted((root / 'image').glob('*.png'))
if not files:
    raise SystemExit(f'未找到生成图像：{root / "image"}')
for image in files:
    mask = root / 'fg' / image.name
    if not mask.is_file():
        raise SystemExit(f'缺少配对掩膜：{mask}')
    with Image.open(image) as im, Image.open(mask) as fg:
        if im.size != fg.size:
            raise SystemExit(f'图像与掩膜尺寸不同：{image.name}')
(root / 'mask').mkdir(parents=True, exist_ok=True)
for image in files:
    shutil.copy2(root / 'fg' / image.name, root / 'mask' / image.name)
print(f'已整理 {len(files)} 对图像与掩膜：{root}')
PY
```

这只检查文件配对和尺寸，不检查异常是否落在掩膜内。训练前应抽样查看叠加效果；复制会覆盖同名文件，建议每次实验使用独立输出目录。

使用模型生成的前景时，可参考外部 [U-2-Net](https://github.com/xuebinqin/U-2-Net) 进行前景分割。当前代码快照未附带该项目及预训练权重，需要自行安装并验证输出。

## 8. GPU：异常定位训练与评估

定位网络使用 `DiscriminativeSubNetwork`，根据图像预测正常 / 异常像素，和前面的生成模型不同。

### 8.1 训练定位网络

先确保生成数据位于 `<GENERATED_DATA_PATH>/screw/manipulated_front/{image,mask}/`：

```bash
cd "$PROJECT_ROOT/eval"

GPU_ID=0 \
OBJECT_NAME=screw \
ANOMALY_NAME=manipulated_front \
GENERATED_DATA_PATH="$PROJECT_ROOT/bcm-dual-interrelated_diff/generate_data" \
MVTEC_PATH="$PROJECT_ROOT/datasets" \
SAVE_PATH="$PROJECT_ROOT/eval/checkpoints/localization_single" \
bash train-localization-single-gpu.sh
```

默认训练 `200` 个 epoch（完整训练轮次），batch size 为 `16`，输入尺寸为 `256 × 256`。训练随机混合真实正常图像与合成异常图像，按每轮评估结果保存最佳权重：

```text
eval/checkpoints/localization_single/screw_manipulated_front.pckl
```

Shell 入口未暴露 epoch、batch size 等变量，需要调整时直接运行 Python：

```bash
CUDA_VISIBLE_DEVICES=0 python train-localization-single.py \
  --sample_name screw --anomaly_name manipulated_front \
  --generated_data_path "$PROJECT_ROOT/bcm-dual-interrelated_diff/generate_data" \
  --mvtec_path "$PROJECT_ROOT/datasets" \
  --save_path "$PROJECT_ROOT/eval/checkpoints/localization_single" \
  --device cuda:0 --epochs 200 --bs 16 --num_workers 4
```

### 8.2 GPU 评估

```bash
cd "$PROJECT_ROOT/eval"

GPU_ID=0 \
OBJECT_NAME=screw \
ANOMALY_NAME=manipulated_front \
CHECKPOINT_PATH="$PROJECT_ROOT/eval/checkpoints/localization_single" \
RESULT_DIR="$PROJECT_ROOT/eval/result_single_gpu" \
bash test-localization-single-gpu.sh
```

训练默认保存到 `checkpoints/localization_single`，评估默认查找 `checkpoints/localization`，所以需要显式对齐 `CHECKPOINT_PATH`。该变量也可以直接指向 `.pckl` 文件。

虽然评估 Python 文件名是 `test-localization-single-ascend.py`，它实际支持 CUDA、NPU 和 CPU；GPU Shell 入口传入 `--device cuda:0`。评估优先查找 `screw_manipulated_front.pckl`，再回退查找旧命名 `screw.pckl`，无需额外复制权重。

## 9. NPU：异常定位评估与训练说明

### 9.1 使用已有定位权重评估

将定位网络 `.pckl` 权重放到约定目录，再执行：

```bash
cd "$PROJECT_ROOT/bcm-dual-interrelated_diff_ascend"

DEVICE_ID=0 \
OBJECT_NAME=screw \
ANOMALY_NAME=manipulated_front \
MVTEC_PATH="$PROJECT_ROOT/datasets" \
CHECKPOINT_PATH="$PROJECT_ROOT/eval/checkpoints/localization_single" \
RESULT_DIR="$PROJECT_ROOT/eval/result_single_ascend" \
bash test_localization_single_ascend_910b2.sh
```

程序先在 CPU 上读取参数，再把网络移到 NPU。网络结构、参数名称和软件版本兼容时，可以尝试使用 GPU 保存的定位权重，但不能保证不同硬件的指标完全相同。

**不要把 `bcm_all_generate/.../checkpoint-*` 填到这里**，那里保存的是生成模型权重，不是定位网络参数。

### 9.2 在 NPU 上训练定位网络

当前项目没有专门的 NPU 定位训练 Shell 脚本，`train-localization-single.py` 也未主动导入 `torch_npu`。仅设置 `--device npu:0` 和环境变量不一定能注册设备。

以下方法先导入 `torch_npu`、设置设备，再执行现有训练入口。它是复用现有代码的启动方式，**不是已完成专门适配或实机验证的 NPU 定位训练脚本**，算子与优化器兼容性仍需在目标环境检查：

```bash
cd "$PROJECT_ROOT/eval"
source /usr/local/Ascend/ascend-toolkit/set_env.sh

ASCEND_RT_VISIBLE_DEVICES=0 NPU_VISIBLE_DEVICES=0 \
python -c 'import runpy, torch, torch_npu; torch.npu.set_device("npu:0"); runpy.run_path("train-localization-single.py", run_name="__main__")' \
  --sample_name screw --anomaly_name manipulated_front \
  --generated_data_path "$PROJECT_ROOT/bcm-dual-interrelated_diff_ascend/generate_data" \
  --mvtec_path "$PROJECT_ROOT/datasets" \
  --save_path "$PROJECT_ROOT/eval/checkpoints/localization_single_npu" \
  --device npu:0 --epochs 200 --bs 16 --num_workers 0
```

执行前仍需按第 7 节把 NPU 分支生成结果整理为 `image/`、`mask/`。训练成功后，将评估的 `CHECKPOINT_PATH` 改为 `eval/checkpoints/localization_single_npu`。

## 10. 评估指标与输出

GPU / NPU 单类别定位评估均会生成：

```text
<RESULT_DIR>/
|-- screw_manipulated_front_result.csv
`-- screw_manipulated_front_0000_mask.jpg
```

CSV 保存指标；可视化左侧是预测异常得分的红色叠加图，右侧是真实掩膜。

| 指标 | 含义 |
| --- | --- |
| `AUROC-I` | 图像级 ROC 曲线下面积，衡量正常 / 异常图像的区分能力 |
| `AP-I` | 图像级平均精确率，综合衡量查准率和召回率 |
| `f1_max-I` | 图像级在不同阈值下的最大 F1；F1 综合精确率与召回率 |
| `AUROC-P` | 像素级 ROC 曲线下面积，衡量正常 / 异常像素的区分能力 |
| `AP-P` | 像素级平均精确率 |
| `f1_max-P` | 像素级最大 F1；当前实现以 `0.05` 为步长扫描阈值 |
| `PRO-P` | 基于真实异常连通区域的重叠度曲线积分指标，关注不同异常区域是否被覆盖 |

`I` 表示图像级，`P` 表示像素级。指标通常越高越好，但必须采用相同的数据划分和评估设置。只有异常图像、没有正常图像时，图像级二分类指标可能为 `NaN`，表示无法定义或计算。

另有两个生成质量实验脚本，不属于定位评估的必需步骤：

- `eval/compute-is.py`：调用 `torch-fidelity` 的 `fidelity` 命令计算 Inception Score，即基于分类网络输出评价生成图像的统计指标。需另装工具并修改固定数据路径。
- `eval/compute-ic-lpipis.py`：计算簇内 LPIPS 感知距离，即按视觉特征衡量图像差异。需另装 `lpips`、修改固定路径；脚本直接使用 CUDA，当前没有 NPU 入口。

## 11. 基础版与 API 服务

### 11.1 基础双关联扩散模型

`dual-interrelated_diff/` 是不带 BCM 的基础实现：

- `train.sh`：训练示例，含固定服务器路径、物体 / 异常类别及 GPU 编号，执行前需修改。
- `inference_mvtec_split.py` / `inference.sh`：推理入口，需检查路径、参数及权重配置。
- `run_mvtec_split.py`：编排训练、推理、U-2-Net 分割流程的 Python 程序，含 `/path/to/...` 占位路径，不能原样运行。

BCM 分支的批处理模板是 `run_mvtec_split_background_control_scale.py`。这些 `.py` 文件应使用 `python 文件名.py` 执行，不是 `sh 文件名.py`。首次使用建议优先采用前面明确指定路径的 BCM 单类别命令。

### 11.2 FastAPI 服务

FastAPI 是提供 HTTP 接口的 Python 框架。本项目服务支持生成任务、权重 / 图像上传，以及任务状态和结果查询。

先修改根目录 `config.json`：将 `sd_model_dir`、`u2net_root`、`jobs_root`、`branch_roots.dual`、`branch_roots.bcm` 改为实际目录，并设置 `default_device`。当前文件的 `/app/DualAnoDiff_v2/...` 是历史路径。

```bash
cd "$PROJECT_ROOT"
python -m pip install -r requirements-api.txt
uvicorn service.app:app --host 0.0.0.0 --port 8008
```

启动后访问 `http://127.0.0.1:8008/docs` 查看接口文档，`GET /healthz` 用于健康检查。

| 接口 | 用途 |
| --- | --- |
| `POST /v1/jobs/generate` | 提交异步生成任务 |
| `POST /v1/jobs/generate/upload` | 上传权重并同步生成 |
| `POST /v1/jobs/img2img/upload` | 上传图像执行图生图 |
| `GET /v1/jobs/{job_id}` | 查询任务状态 |
| `GET /v1/jobs/{job_id}/results` | 查询结果 |
| `GET /v1/files/{job_id}/{kind}/{filename}` | 获取结果文件 |

当前服务分支枚举只有 `dual`、`bcm`，没有独立 Ascend 分支入口；不要只改设备名就假定服务支持 NPU。

`FASTAPI_SERVICE.md` 和 `tests/` 仍有 `api_service` 旧模块名，当前实际目录为 `service/`。旧文档启动命令和测试导入需要另行更新，不能据此声称服务测试通过。`--host 0.0.0.0` 监听所有网络接口，对外部署前需配置访问控制。

## 12. 常见问题

| 问题 | 检查方式 |
| --- | --- |
| 找不到基础模型或 LoRA 权重 | 检查真实目录，覆盖 `MODEL_NAME`、`LORA_DIR`，不要沿用旧服务器路径 |
| 单卡机器却使用 GPU 1 / 5 | 显式设置 `CUDA_VISIBLE_DEVICES=0`，或修改含固定编号的旧脚本 |
| 无法识别 `npu` / 找不到 `torch_npu` | 使用匹配的昇腾 PyTorch 环境，加载 CANN 环境并导入 `torch_npu` |
| NPU BF16 类型不匹配 | 训练先用 `MIXED_PRECISION=no`，推理先用 `TORCH_DTYPE=float32`，再排查版本与算子 |
| 定位训练找不到 `mask/` | 确认 `fg/` 是合格掩膜，再按第 7 节整理 |
| 定位训练找不到异常目录 | 检查生成目录是否带 `_composite`，与 `ANOMALY_NAME` 对齐 |
| 定位评估找不到 `.pckl` | 将 `CHECKPOINT_PATH` 指向定位训练输出，不是 LoRA 检查点 |
| 自定义推理参数无效 / 导入错误 | 确认进入正确分支，并加载本地 `diffusers/` |
| 图像与掩膜错位、异常不明显 | 抽样叠加检查，区分生成前景与真实掩膜，调整条件膨胀、引导强度及合成参数 |
| 内存不足 | 降低训练 batch size，按需调整梯度累积；定位训练可直接传较小的 `--bs` |
| 指标很高但不可信 | 检查训练、条件输入、模型选择和最终测试是否使用重叠样本 |

## 13. 原始研究与资源

本项目源自论文 **DualAnoDiff: Dual-Interrelated Diffusion Model for Few-Shot Anomaly Image Generation**，原始说明标注为 CVPR 2025 工作。

- [论文](https://arxiv.org/abs/2408.13509)
- [原 README 提供的生成模型权重](https://pan.quark.cn/s/19f5cbefc100)
- [原 README 提供的 BCM 生成模型权重](https://pan.quark.cn/s/7ea8f1f13b11)
- [原 README 提供的 1-shot 生成图像](https://pan.quark.cn/s/51d266cedef6)

外部链接是否可用、权重是否与当前修改版兼容，需要使用前确认。使用模型和数据时应遵守各自的许可与数据使用约定。

```bibtex
@article{jin2024dualanodiff,
  title={DualAnoDiff: Dual-Interrelated Diffusion Model for Few-Shot Anomaly Image Generation},
  author={Jin, Ying and Peng, Jinlong and He, Qingdong and Hu, Teng and Chen, Hao and Wu, Jiafu and Zhu, Wenbing and Chi, Mingmin and Liu, Jun and Wang, Yabiao and others},
  journal={arXiv preprint arXiv:2408.13509},
  year={2024}
}
```
"# DualAnoDiff_v3" 
