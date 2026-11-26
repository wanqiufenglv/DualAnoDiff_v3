import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

from PIL import Image, ImageDraw
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from unet_utils.au_pro_util import calculate_au_pro
from unet_utils.model_unet import DiscriminativeSubNetwork


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def setup_device(device):
    device = str(device)
    if device.startswith("npu"):
        if torch_npu is None or not hasattr(torch, "npu"):
            raise RuntimeError(
                "NPU device was requested, but torch_npu is not available. "
                "Please run inside the Ascend PyTorch/torch-npu environment."
            )
        if not torch.npu.is_available():
            raise RuntimeError("NPU device was requested, but torch.npu.is_available() is False.")
        torch.npu.set_device(device)
    elif device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device was requested, but torch.cuda.is_available() is False.")
        torch.cuda.set_device(device)
    return torch.device(device)


def sorted_image_files(path):
    files = [p for p in Path(path).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]

    def sort_key(p):
        try:
            return (0, int(p.stem[:3]))
        except ValueError:
            return (1, p.name)

    return sorted(files, key=sort_key)


class MVTecSingleAnomalyTestDataset(Dataset):
    def __init__(self, mvtec_path, object_name, anomaly_name, resize_shape=(256, 256), include_good=True):
        self.mvtec_path = Path(mvtec_path)
        self.object_name = object_name
        self.anomaly_name = anomaly_name
        self.resize_shape = resize_shape
        self.samples = []

        object_root = self.mvtec_path / object_name
        test_root = object_root / "test"
        if not test_root.exists():
            raise FileNotFoundError(f"Test directory not found: {test_root}")

        if include_good:
            good_dir = test_root / "good"
            if good_dir.exists():
                for image_path in sorted_image_files(good_dir):
                    self.samples.append((image_path, None, 0))

        anomaly_dir = test_root / anomaly_name
        if not anomaly_dir.exists():
            raise FileNotFoundError(f"Anomaly directory not found: {anomaly_dir}")

        anomaly_files = sorted_image_files(anomaly_dir)
        start_index = len(anomaly_files) // 3
        for image_path in anomaly_files[start_index:]:
            mask_path = self._mask_path(object_root, anomaly_name, image_path)
            self.samples.append((image_path, mask_path, 1))

        if not self.samples:
            raise RuntimeError(f"No test images found for {object_name}/{anomaly_name}")

    def _mask_path(self, object_root, anomaly_name, image_path):
        mask_root = object_root / "ground_truth" / anomaly_name
        candidates = [
            mask_root / f"{image_path.stem}.png",
            mask_root / f"{image_path.stem}_mask.png",
        ]
        for mask_path in candidates:
            if mask_path.exists():
                return mask_path
        raise FileNotFoundError(
            f"Mask not found for {image_path}. Tried: {', '.join(str(path) for path in candidates)}"
        )

    def __len__(self):
        return len(self.samples)

    def _load_image_and_mask(self, image_path, mask_path):
        image = Image.open(image_path).convert("RGB")
        if mask_path is None:
            mask = Image.new("L", image.size, 0)
        else:
            mask = Image.open(mask_path).convert("L")

        if self.resize_shape is not None:
            image = image.resize((self.resize_shape[1], self.resize_shape[0]), Image.BILINEAR)
            mask = mask.resize((self.resize_shape[1], self.resize_shape[0]), Image.NEAREST)

        image = np.asarray(image, dtype=np.float32) / 255.0
        mask = np.asarray(mask, dtype=np.float32) / 255.0
        mask = (mask > 0.5).astype(np.float32)

        image = np.transpose(image, (2, 0, 1))
        mask = mask[None, :, :]
        return image, mask

    def __getitem__(self, idx):
        image_path, mask_path, has_anomaly = self.samples[idx]
        image, mask = self._load_image_and_mask(image_path, mask_path)
        return {
            "image": image,
            "mask": mask,
            "has_anomaly": np.array([has_anomaly], dtype=np.float32),
            "image_path": str(image_path),
        }


def safe_binary_metrics(gt, pred):
    if len(np.unique(gt)) < 2:
        return float("nan"), float("nan"), float("nan")

    auroc = roc_auc_score(gt, pred)
    ap = average_precision_score(gt, pred)
    precisions, recalls, _ = precision_recall_curve(gt, pred)
    f1_scores = (2 * precisions * recalls) / (precisions + recalls + 1e-8)
    finite_f1 = f1_scores[np.isfinite(f1_scores)]
    f1_max = float(np.max(finite_f1)) if finite_f1.size else float("nan")
    return float(auroc), float(ap), f1_max


def max_pixel_f1(gt, pred):
    gt = gt.astype(np.bool_)
    best_f1 = 0.0
    eps = 1e-8
    for score in np.arange(0.0, 1.0 + 1e-3, 0.05):
        pr = pred > score
        intersection = np.logical_and(gt, pr).sum()
        pred_area = pr.sum()
        gt_area = gt.sum()
        precision = intersection / (pred_area + eps)
        recall = intersection / (gt_area + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        best_f1 = max(best_f1, float(f1))
    return best_f1


def save_overlay(image_tensor, pred_mask, gt_mask, output_path):
    pil_image = transforms.ToPILImage()(image_tensor)
    pred = Image.fromarray((pred_mask * 255).astype(np.uint8), mode="L")
    draw = ImageDraw.Draw(pil_image)
    draw.bitmap((0, 0), pred, fill="red")

    gt = Image.fromarray((gt_mask * 255).astype(np.uint8), mode="L").convert("RGB")
    result = Image.new("RGB", (pil_image.width * 2, pil_image.height))
    result.paste(pil_image, (0, 0))
    result.paste(gt, (pil_image.width, 0))
    result.save(output_path)


def evaluate(args):
    device = setup_device(args.device)
    result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_root = Path(args.checkpoint_path)
    if checkpoint_root.suffix == ".pckl":
        checkpoint = checkpoint_root
    else:
        single_checkpoint = checkpoint_root / f"{args.sample_name}_{args.anomaly_name}.pckl"
        legacy_checkpoint = checkpoint_root / f"{args.sample_name}.pckl"
        checkpoint = single_checkpoint if single_checkpoint.exists() else legacy_checkpoint
    if not checkpoint.exists():
        hint = (
            "The localization test expects a DiscriminativeSubNetwork checkpoint such as "
            f"{args.sample_name}_{args.anomaly_name}.pckl or {args.sample_name}.pckl. "
            "This is different from the diffusion/LoRA checkpoints under bcm_all_generate/.../checkpoint-*."
        )
        if "bcm_all_generate" in str(checkpoint_root) or checkpoint_root.name.startswith("checkpoint-"):
            hint += " Your CHECKPOINT_PATH appears to point to a diffusion/LoRA checkpoint directory."
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}\n{hint}")

    dataset = MVTecSingleAnomalyTestDataset(
        args.mvtec_path,
        args.sample_name,
        args.anomaly_name,
        resize_shape=(args.image_size, args.image_size),
        include_good=not args.no_good,
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)

    model_seg = DiscriminativeSubNetwork(in_channels=3, out_channels=2)
    state_dict = torch.load(checkpoint, map_location="cpu")
    model_seg.load_state_dict(state_dict)
    model_seg.to(device)
    model_seg.eval()

    total_pixel_scores = []
    total_gt_pixel_scores = []
    anomaly_score_gt = []
    anomaly_score_prediction = []
    gt_masks = []
    predicted_masks = []

    with torch.no_grad():
        for idx, sample in enumerate(dataloader):
            image = sample["image"].float().to(device)
            true_mask = sample["mask"]
            has_anomaly = sample["has_anomaly"].numpy()[0, 0]
            anomaly_score_gt.append(has_anomaly)

            out_mask = model_seg(image)
            out_mask_sm = torch.softmax(out_mask, dim=1)
            out_mask_cv = out_mask_sm[0, 1, :, :].detach().cpu().numpy()
            out_mask_averaged = torch.nn.functional.avg_pool2d(
                out_mask_sm[:, 1:, :, :], 21, stride=1, padding=21 // 2
            )
            image_score = float(torch.max(out_mask_averaged).detach().cpu().item())
            anomaly_score_prediction.append(image_score)

            true_mask_cv = true_mask.numpy()[0, 0, :, :]
            gt_masks.append(true_mask_cv)
            predicted_masks.append(out_mask_cv)
            total_gt_pixel_scores.append(true_mask_cv.flatten())
            total_pixel_scores.append(out_mask_cv.flatten())

            if args.save_visualization:
                output_path = result_dir / f"{args.sample_name}_{args.anomaly_name}_{idx:04d}_mask.jpg"
                save_overlay(sample["image"][0], out_mask_cv, true_mask_cv, output_path)

    anomaly_score_gt = np.asarray(anomaly_score_gt)
    anomaly_score_prediction = np.asarray(anomaly_score_prediction)
    total_gt_pixel_scores = np.concatenate(total_gt_pixel_scores).astype(np.uint8)
    total_pixel_scores = np.concatenate(total_pixel_scores)

    auroc_i, ap_i, f1_i = safe_binary_metrics(anomaly_score_gt, anomaly_score_prediction)
    auroc_p, ap_p, _ = safe_binary_metrics(total_gt_pixel_scores, total_pixel_scores)
    f1_p = max_pixel_f1(total_gt_pixel_scores, total_pixel_scores)
    pro_p, _ = calculate_au_pro(gt_masks, predicted_masks)

    metrics = {
        "Object": args.sample_name,
        "Anomaly": args.anomaly_name,
        "Images": len(dataset),
        "AUROC-I": auroc_i,
        "AP-I": ap_i,
        "f1_max-I": f1_i,
        "AUROC-P": auroc_p,
        "AP-P": ap_p,
        "f1_max-P": f1_p,
        "PRO-P": float(pro_p),
    }

    csv_path = result_dir / f"{args.sample_name}_{args.anomaly_name}_result.csv"
    with csv_path.open("w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=list(metrics.keys()))
        writer.writeheader()
        writer.writerow(metrics)

    print(f"Object: {args.sample_name}")
    print(f"Anomaly: {args.anomaly_name}")
    print(f"Images: {len(dataset)}")
    print(f"AUROC-I: {auroc_i}")
    print(f"AP-I: {ap_i}")
    print(f"f1_max-I: {f1_i}")
    print(f"AUROC-P: {auroc_p}")
    print(f"AP-P: {ap_p}")
    print(f"f1_max-P: {f1_p}")
    print(f"PRO-P: {pro_p}")
    print(f"Saved CSV: {csv_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_name", required=True, help="MVTec object name, for example screw.")
    parser.add_argument("--anomaly_name", required=True, help="Single anomaly type, for example manipulated_front.")
    parser.add_argument("--mvtec_path", required=True, help="MVTec dataset root.")
    parser.add_argument("--checkpoint_path", default="checkpoints/localization")
    parser.add_argument("--result_dir", default="result_single_ascend")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--no_good", action="store_true", help="Only evaluate anomaly images. Image-level metrics become undefined.")
    parser.add_argument("--save_visualization", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
