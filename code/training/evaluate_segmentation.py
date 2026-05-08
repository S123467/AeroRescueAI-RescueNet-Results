from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from models import create_model
from segmentation_common import CLASS_NAMES, add_common_data_args, find_image_pairs, mask_to_indices, write_metrics_csv


class RescueNetSegmentation(Dataset):
    def __init__(self, data_root: Path, split: str, input_size: int) -> None:
        self.pairs = find_image_pairs(data_root, split)
        self.image_transform = transforms.Compose(
            [
                transforms.Resize((input_size, input_size), interpolation=Image.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        self.mask_resize = transforms.Resize((input_size, input_size), interpolation=Image.NEAREST)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        image_path, mask_path = self.pairs[index]
        image = Image.open(image_path).convert("RGB")
        mask = self.mask_resize(Image.open(mask_path))
        return self.image_transform(image), torch.from_numpy(mask_to_indices(mask)).long()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a RescueNet semantic segmentation checkpoint.")
    add_common_data_args(parser)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/segmentation_model.pth"))
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--metrics-csv", type=Path, default=Path("outputs/per_class_iou.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_name = checkpoint.get("model", "lightweight-unet")
    base_channels = checkpoint.get("base_channels", 32)
    input_size = checkpoint.get("input_size", args.input_size)

    dataset = RescueNetSegmentation(args.data_root, args.split, input_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    model = create_model(model_name, num_classes=len(CLASS_NAMES), base_channels=base_channels).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    criterion = nn.CrossEntropyLoss()
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    total_loss = 0.0
    total_pixels = 0
    correct_pixels = 0

    with torch.no_grad():
        for images, masks in tqdm(loader, desc=f"evaluate {args.split}"):
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            total_loss += criterion(logits, masks).item()
            pred = logits.argmax(dim=1)
            correct_pixels += (pred == masks).sum().item()
            total_pixels += masks.numel()

            pred_np = pred.cpu().numpy().reshape(-1)
            mask_np = masks.cpu().numpy().reshape(-1)
            valid = (mask_np >= 0) & (mask_np < len(CLASS_NAMES))
            bincount = np.bincount(
                len(CLASS_NAMES) * mask_np[valid] + pred_np[valid],
                minlength=len(CLASS_NAMES) ** 2,
            )
            confusion += bincount.reshape(len(CLASS_NAMES), len(CLASS_NAMES))

    intersection = np.diag(confusion)
    union = confusion.sum(axis=1) + confusion.sum(axis=0) - intersection
    iou = intersection / np.maximum(union, 1)
    metrics = {
        "split": args.split,
        "samples": len(dataset),
        "loss": total_loss / len(loader),
        "pixel_accuracy": correct_pixels / max(total_pixels, 1),
        "mIoU": float(np.nanmean(iou)),
        "per_class_iou": {CLASS_NAMES[i]: float(iou[i]) for i in range(len(CLASS_NAMES))},
    }
    write_metrics_csv(args.metrics_csv, iou)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"saved per-class IoU: {args.metrics_csv}")


if __name__ == "__main__":
    main()
