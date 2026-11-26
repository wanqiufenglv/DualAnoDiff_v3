import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch import optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from unet_utils.au_pro_util import calculate_au_pro
from unet_utils.loss import FocalLoss
from unet_utils.model_unet import DiscriminativeSubNetwork


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def resolve_device(device):
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")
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


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        m.weight.data.normal_(0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)


class GeneratedSingleAnomalyDataset(Dataset):
    def __init__(self, args):
        self.good_files = sorted_image_files(Path(args.mvtec_path) / args.sample_name / "train" / "good")
        generated_root = Path(args.generated_data_path) / args.sample_name / args.anomaly_name
        self.image_dir = generated_root / "image"
        self.mask_dir = generated_root / "mask"

        if not self.good_files:
            raise FileNotFoundError(f"No good training images found under {Path(args.mvtec_path) / args.sample_name / 'train' / 'good'}")
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Generated image directory not found: {self.image_dir}")
        if not self.mask_dir.exists():
            raise FileNotFoundError(f"Generated mask directory not found: {self.mask_dir}")

        self.mask_files = sorted_image_files(self.mask_dir)
        if not self.mask_files:
            raise FileNotFoundError(f"No generated masks found under {self.mask_dir}")

        self.length = args.length
        self.loader = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize([args.image_size, args.image_size], antialias=True),
        ])

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if random.random() > 0.5:
            image = self.loader(Image.open(self.good_files[idx % len(self.good_files)]).convert("RGB"))
            mask = torch.zeros((1, image.size(-2), image.size(-1)))
            return {"image": image, "mask": mask, "has_anomaly": np.array([0], dtype=np.float32)}

        mask_path = self.mask_files[idx % len(self.mask_files)]
        image_path = self.image_dir / mask_path.name
        if not image_path.exists():
            raise FileNotFoundError(f"Generated image not found for mask {mask_path}: {image_path}")

        seed = torch.random.seed()
        torch.random.manual_seed(seed)
        image = self.loader(Image.open(image_path).convert("RGB"))
        torch.random.manual_seed(seed)
        mask = self.loader(Image.open(mask_path).convert("L"))
        mask = (mask > 0.5).float()
        has_anomaly = np.array([1 if mask.sum() > 0 else 0], dtype=np.float32)
        return {"image": image, "mask": mask, "has_anomaly": has_anomaly}


class MVTecSingleAnomalyTestDataset(Dataset):
    def __init__(self, mvtec_path, object_name, anomaly_name, image_size):
        object_root = Path(mvtec_path) / object_name
        test_root = object_root / "test"
        self.samples = []

        for image_path in sorted_image_files(test_root / "good"):
            self.samples.append((image_path, None, 0))

        anomaly_dir = test_root / anomaly_name
        if not anomaly_dir.exists():
            raise FileNotFoundError(f"Anomaly directory not found: {anomaly_dir}")

        anomaly_files = sorted_image_files(anomaly_dir)
        start_index = len(anomaly_files) // 3
        for image_path in anomaly_files[start_index:]:
            self.samples.append((image_path, self.resolve_mask_path(object_root, anomaly_name, image_path), 1))

        self.image_size = image_size

    def resolve_mask_path(self, object_root, anomaly_name, image_path):
        mask_root = object_root / "ground_truth" / anomaly_name
        candidates = [
            mask_root / f"{image_path.stem}.png",
            mask_root / f"{image_path.stem}_mask.png",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Mask not found for {image_path}. Tried: {', '.join(str(p) for p in candidates)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, mask_path, has_anomaly = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        mask = Image.new("L", image.size, 0) if mask_path is None else Image.open(mask_path).convert("L")
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        image = np.asarray(image, dtype=np.float32) / 255.0
        mask = (np.asarray(mask, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)
        image = np.transpose(image, (2, 0, 1))
        return {
            "image": image,
            "mask": mask[None, :, :],
            "has_anomaly": np.array([has_anomaly], dtype=np.float32),
        }


def safe_binary_metrics(gt, pred):
    if len(np.unique(gt)) < 2:
        return float("nan"), float("nan"), float("nan")
    auroc = roc_auc_score(gt, pred)
    ap = average_precision_score(gt, pred)
    precisions, recalls, _ = precision_recall_curve(gt, pred)
    f1_scores = (2 * precisions * recalls) / (precisions + recalls + 1e-8)
    finite_f1 = f1_scores[np.isfinite(f1_scores)]
    return float(auroc), float(ap), float(np.max(finite_f1)) if finite_f1.size else float("nan")


def evaluate(args, model_seg, device):
    model_seg.eval()
    dataset = MVTecSingleAnomalyTestDataset(args.mvtec_path, args.sample_name, args.anomaly_name, args.image_size)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    total_pixel_scores = []
    total_gt_pixel_scores = []
    anomaly_score_gt = []
    anomaly_score_prediction = []
    gt_masks = []
    predicted_masks = []

    with torch.no_grad():
        for sample in dataloader:
            image = sample["image"].float().to(device)
            true_mask = sample["mask"]
            anomaly_score_gt.append(sample["has_anomaly"].numpy()[0, 0])

            out_mask = model_seg(image)
            out_mask_sm = torch.softmax(out_mask, dim=1)
            out_mask_cv = out_mask_sm[0, 1, :, :].detach().cpu().numpy()
            out_mask_averaged = torch.nn.functional.avg_pool2d(out_mask_sm[:, 1:, :, :], 21, stride=1, padding=10)
            anomaly_score_prediction.append(float(torch.max(out_mask_averaged).detach().cpu().item()))

            true_mask_cv = true_mask.numpy()[0, 0, :, :]
            gt_masks.append(true_mask_cv)
            predicted_masks.append(out_mask_cv)
            total_gt_pixel_scores.append(true_mask_cv.flatten())
            total_pixel_scores.append(out_mask_cv.flatten())

    anomaly_score_gt = np.asarray(anomaly_score_gt)
    anomaly_score_prediction = np.asarray(anomaly_score_prediction)
    total_gt_pixel_scores = np.concatenate(total_gt_pixel_scores).astype(np.uint8)
    total_pixel_scores = np.concatenate(total_pixel_scores)

    auroc_i, ap_i, f1_i = safe_binary_metrics(anomaly_score_gt, anomaly_score_prediction)
    auroc_p, ap_p, _ = safe_binary_metrics(total_gt_pixel_scores, total_pixel_scores)
    pro_p, _ = calculate_au_pro(gt_masks, predicted_masks)
    return auroc_i, ap_i, f1_i, auroc_p, ap_p, float(pro_p)


def metric_sum(metrics):
    return sum(value for value in metrics if np.isfinite(value))


def train(args):
    device = resolve_device(args.device)
    save_path = Path(args.save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    run_name = f"{args.sample_name}_{args.anomaly_name}"
    checkpoint = save_path / f"{run_name}.pckl"

    model_seg = DiscriminativeSubNetwork(in_channels=3, out_channels=2)
    model_seg.to(device)
    model_seg.apply(weights_init)

    optimizer = torch.optim.Adam([{"params": model_seg.parameters(), "lr": args.lr}])
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, [int(args.epochs * 0.8), int(args.epochs * 0.9)], gamma=0.2)
    loss_focal = FocalLoss()
    dataset = GeneratedSingleAnomalyDataset(args)
    dataloader = DataLoader(dataset, batch_size=args.bs, shuffle=True, num_workers=args.num_workers)

    best_score = -1.0
    for epoch in range(args.epochs):
        model_seg.train()
        print(f"Epoch: {epoch}")
        for sample in dataloader:
            image = sample["image"].float().to(device)
            anomaly_mask = sample["mask"].float().to(device)
            out_mask = model_seg(image)
            out_mask_sm = torch.softmax(out_mask, dim=1)
            loss = loss_focal(out_mask_sm, anomaly_mask)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        scheduler.step()
        metrics = evaluate(args, model_seg, device)
        score = metric_sum(metrics)
        print(
            f"{run_name}: AUROC-I={metrics[0]}, AP-I={metrics[1]}, f1_max-I={metrics[2]}, "
            f"AUROC-P={metrics[3]}, AP-P={metrics[4]}, PRO-P={metrics[5]}"
        )
        if score > best_score:
            torch.save(model_seg.state_dict(), checkpoint)
            best_score = score
            print(f"Saved best checkpoint: {checkpoint}")

    print(f"Finished. Best checkpoint: {checkpoint}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_name", required=True)
    parser.add_argument("--anomaly_name", required=True)
    parser.add_argument("--generated_data_path", required=True)
    parser.add_argument("--mvtec_path", required=True)
    parser.add_argument("--save_path", default="checkpoints/localization_single")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--length", type=int, default=500)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=8)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
