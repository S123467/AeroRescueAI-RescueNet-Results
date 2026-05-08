from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision import transforms
from tqdm import tqdm

from models import create_model
from segmentation_common import CLASS_NAMES, add_common_data_args, find_image_pairs, indices_to_color


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export RescueNet prediction comparison images.")
    add_common_data_args(parser)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/segmentation_model.pth"))
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/predictions"))
    return parser.parse_args()


def title_panel(image: Image.Image, title: str) -> Image.Image:
    panel = Image.new("RGB", (image.width, image.height + 28), "white")
    panel.paste(image, (0, 28))
    draw = ImageDraw.Draw(panel)
    draw.text((8, 7), title, fill=(20, 20, 20))
    return panel


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_name = checkpoint.get("model", "lightweight-unet")
    base_channels = checkpoint.get("base_channels", 32)
    input_size = checkpoint.get("input_size", args.input_size)
    model = create_model(model_name, num_classes=len(CLASS_NAMES), base_channels=base_channels).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    image_transform = transforms.Compose(
        [
            transforms.Resize((input_size, input_size), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    preview_resize = transforms.Resize((input_size, input_size), interpolation=Image.NEAREST)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pairs = find_image_pairs(args.data_root, args.split)[: args.limit]

    with torch.no_grad():
        for image_path, mask_path in tqdm(pairs, desc=f"predict {args.split}"):
            image = Image.open(image_path).convert("RGB")
            tensor = image_transform(image).unsqueeze(0).to(device)
            pred = model(tensor).argmax(dim=1).squeeze(0).cpu().numpy()

            image_small = preview_resize(image)
            truth_small = preview_resize(Image.open(mask_path).convert("RGB"))
            pred_color = indices_to_color(pred)
            panels = [
                title_panel(image_small, "image"),
                title_panel(truth_small, "ground truth"),
                title_panel(pred_color, "prediction"),
            ]
            canvas = Image.new("RGB", (input_size * 3, input_size + 28), "white")
            for i, panel in enumerate(panels):
                canvas.paste(panel, (i * input_size, 0))
            out_path = args.output_dir / f"{image_path.stem}_comparison.png"
            canvas.save(out_path)
            print(out_path)


if __name__ == "__main__":
    main()
