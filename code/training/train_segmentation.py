from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from models import create_model
from segmentation_common import CLASS_NAMES, add_common_data_args, find_image_pairs, mask_to_indices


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
    parser = argparse.ArgumentParser(description="Train a RescueNet semantic segmentation model.")
    add_common_data_args(parser)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--model", choices=["lightweight-unet", "attention-unet"], default="lightweight-unet")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/segmentation_model.pth"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def pixel_accuracy(logits: torch.Tensor, target: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return (pred == target).float().mean().item()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = RescueNetSegmentation(args.data_root, "train", args.input_size)
    val_set = RescueNetSegmentation(args.data_root, "val", args.input_size)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = create_model(args.model, num_classes=len(CLASS_NAMES), base_channels=args.base_channels).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    history = []
    best_val_loss = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"device: {device}")
    print(f"train images: {len(train_set)} | val images: {len(val_set)}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_acc = 0.0
        train_bar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs} train")
        for images, masks in train_bar:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            train_acc += pixel_accuracy(logits.detach(), masks)
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc=f"epoch {epoch}/{args.epochs} val"):
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                val_loss += criterion(logits, masks).item()
                val_acc += pixel_accuracy(logits, masks)

        row = {
            "epoch": epoch,
            "train_loss": train_loss / len(train_loader),
            "train_pixel_accuracy": train_acc / len(train_loader),
            "val_loss": val_loss / len(val_loader),
            "val_pixel_accuracy": val_acc / len(val_loader),
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2))

        if row["val_loss"] <= best_val_loss:
            best_val_loss = row["val_loss"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model": args.model,
                    "base_channels": args.base_channels,
                    "input_size": args.input_size,
                    "classes": CLASS_NAMES,
                    "history": history,
                },
                args.output,
            )
            print(f"saved checkpoint: {args.output}")


if __name__ == "__main__":
    main()
