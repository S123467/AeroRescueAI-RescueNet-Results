from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image


CLASS_NAMES: List[str] = [
    "background",
    "water",
    "building-no-damage",
    "building-minor-damage",
    "building-major-damage",
    "building-total-destruction",
    "vehicle",
    "road-clear",
    "road-blocked",
    "tree",
    "pool",
]

CLASS_COLORS: List[Tuple[int, int, int]] = [
    (0, 0, 0),
    (61, 230, 250),
    (180, 120, 120),
    (235, 255, 7),
    (255, 184, 6),
    (255, 0, 0),
    (255, 0, 245),
    (140, 140, 140),
    (160, 150, 20),
    (4, 250, 7),
    (255, 235, 0),
]

COLOR_TO_INDEX: Dict[Tuple[int, int, int], int] = {
    color: index for index, color in enumerate(CLASS_COLORS)
}


def add_common_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", type=Path, default=Path("data/segmentation"))
    parser.add_argument("--input-size", type=int, default=384)


def split_dirs(data_root: Path, split: str) -> Tuple[Path, Path]:
    split_root = data_root / split
    return split_root / "images", split_root / "color_masks"


def find_image_pairs(data_root: Path, split: str) -> List[Tuple[Path, Path]]:
    image_dir, mask_dir = split_dirs(data_root, split)
    if not image_dir.is_dir():
        raise FileNotFoundError(f"missing image directory: {image_dir}")
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"missing mask directory: {mask_dir}")

    image_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    mask_exts = [".png", ".tif", ".tiff", ".jpg", ".jpeg"]
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in image_exts)
    pairs: List[Tuple[Path, Path]] = []
    missing: List[str] = []

    for image_path in images:
        stem = image_path.stem
        candidates = []
        for ext in mask_exts:
            candidates.extend(
                [
                    mask_dir / f"{stem}_lab{ext}",
                    mask_dir / f"{stem}{ext}",
                    mask_dir / f"{stem}_mask{ext}",
                    mask_dir / f"{stem}_label{ext}",
                ]
            )
        mask_path = next((p for p in candidates if p.exists()), None)
        if mask_path is None:
            missing.append(image_path.name)
            continue
        pairs.append((image_path, mask_path))

    if missing:
        preview = ", ".join(missing[:10])
        raise FileNotFoundError(f"{split}: {len(missing)} images have no mask, e.g. {preview}")
    if not pairs:
        raise RuntimeError(f"{split}: no image/mask pairs found under {data_root}")
    return pairs


def mask_to_indices(mask: Image.Image) -> np.ndarray:
    arr = np.array(mask)
    if arr.ndim == 2:
        return arr.astype(np.int64)

    rgb = arr[:, :, :3].astype(np.uint8)
    out = np.zeros(rgb.shape[:2], dtype=np.int64)
    known = np.zeros(rgb.shape[:2], dtype=bool)
    for color, index in COLOR_TO_INDEX.items():
        matches = np.all(rgb == np.array(color, dtype=np.uint8), axis=-1)
        out[matches] = index
        known |= matches
    if not np.all(known):
        # Unknown colors are usually antialiasing/compression artifacts. Snap
        # them to the nearest known RescueNet color so training can continue.
        flat = rgb.reshape(-1, 3).astype(np.int16)
        palette = np.array(CLASS_COLORS, dtype=np.int16)
        distances = ((flat[:, None, :] - palette[None, :, :]) ** 2).sum(axis=2)
        out = distances.argmin(axis=1).reshape(rgb.shape[:2]).astype(np.int64)
    return out


def indices_to_color(mask: np.ndarray) -> Image.Image:
    mask = np.asarray(mask, dtype=np.int64)
    palette = np.array(CLASS_COLORS, dtype=np.uint8)
    clipped = np.clip(mask, 0, len(CLASS_COLORS) - 1)
    return Image.fromarray(palette[clipped], mode="RGB")


def write_metrics_csv(path: Path, class_iou: Iterable[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_index", "class_name", "iou"])
        for index, value in enumerate(class_iou):
            writer.writerow([index, CLASS_NAMES[index], f"{value:.6f}"])
