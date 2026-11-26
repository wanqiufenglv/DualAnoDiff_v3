from __future__ import annotations

import argparse
import glob
from pathlib import Path

import torch
from PIL import Image
from skimage import io
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torchvision import transforms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--u2net-root", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name", default="u2net")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def norm_pred(d):
    ma = torch.max(d)
    mi = torch.min(d)
    return (d - mi) / (ma - mi + 1e-8)


def save_output(image_name: str, pred, output_path: Path) -> None:
    predict = pred.squeeze().cpu().data.numpy()
    im = Image.fromarray(predict * 255).convert("RGB")
    image = io.imread(image_name)
    out = im.resize((image.shape[1], image.shape[0]), resample=Image.BILINEAR)
    stem = Path(image_name).stem
    out.save(output_path / f"{stem}.png")


def main() -> None:
    args = parse_args()
    u2net_root = Path(args.u2net_root).resolve()

    import sys

    sys.path.insert(0, str(u2net_root))

    from data_loader import RescaleT, SalObjDataset, ToTensorLab
    from model import U2NET, U2NETP

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img_name_list = glob.glob(str(input_dir / "*"))
    if not img_name_list:
        raise RuntimeError(f"No input images found in {input_dir}")

    dataset = SalObjDataset(
        img_name_list=img_name_list,
        lbl_name_list=[],
        transform=transforms.Compose([RescaleT(320), ToTensorLab(flag=0)]),
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    model_path = u2net_root / "saved_models" / args.model_name / f"{args.model_name}.pth"
    if args.model_name == "u2net":
        net = U2NET(3, 1)
    else:
        net = U2NETP(3, 1)

    use_cuda = torch.cuda.is_available() and args.device.startswith("cuda")
    if use_cuda:
        net.load_state_dict(torch.load(str(model_path)))
        net = net.to(args.device)
    else:
        net.load_state_dict(torch.load(str(model_path), map_location="cpu"))

    net.eval()

    for i_test, data_test in enumerate(dataloader):
        inputs_test = data_test["image"].type(torch.FloatTensor)
        if use_cuda:
            inputs_test = Variable(inputs_test.to(args.device))
        else:
            inputs_test = Variable(inputs_test)

        d1, d2, d3, d4, d5, d6, d7 = net(inputs_test)
        pred = norm_pred(d1[:, 0, :, :])
        save_output(img_name_list[i_test], pred, output_dir)
        del d1, d2, d3, d4, d5, d6, d7
        print(f"saved mask {Path(img_name_list[i_test]).name}")


if __name__ == "__main__":
    main()
