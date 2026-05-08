from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path
from typing import Iterable, List, Tuple


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
MASK_HINTS = ("mask", "label", "lab", "color")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Organize downloaded RescueNet files into train/val/test folders.")
    parser.add_argument("--source", type=Path, default=Path("/mnt/d/RescueNetMini/raw"))
    parser.add_argument("--dest", type=Path, default=Path("/mnt/d/RescueNetMini/data/segmentation"))
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--val", type=int, default=50)
    parser.add_argument("--test", type=int, default=50)
    return parser.parse_args()


def extract_archives(source: Path) -> None:
    for archive in list(source.rglob("*.zip")):
        target = archive.with_suffix("")
        marker = target / ".extracted"
        if marker.exists():
            continue
        target.mkdir(parents=True, exist_ok=True)
        print(f"extracting {archive} -> {target}")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
        marker.write_text("ok", encoding="utf-8")


def is_mask(path: Path) -> bool:
    lower_path = str(path).lower()
    lower_name = path.stem.lower()
    return any(hint in lower_name or hint in lower_path for hint in MASK_HINTS)


def normalize_stem(path: Path) -> str:
    stem = path.stem.lower()
    for suffix in ("_lab", "-lab", "_mask", "-mask", "_label", "-label", "_color", "-color", "_color_mask"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


def collect_pairs(source: Path) -> List[Tuple[Path, Path]]:
    files = [p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    masks = [p for p in files if is_mask(p)]
    images = [p for p in files if not is_mask(p)]

    mask_by_stem = {}
    for mask in masks:
        mask_by_stem.setdefault(normalize_stem(mask), mask)

    pairs: List[Tuple[Path, Path]] = []
    for image in sorted(images):
        stem = normalize_stem(image)
        mask = mask_by_stem.get(stem)
        if mask is not None and mask != image:
            pairs.append((image, mask))
    return pairs


def copy_pairs(pairs: Iterable[Tuple[Path, Path]], dest: Path, split: str) -> int:
    image_dir = dest / split / "images"
    mask_dir = dest / split / "color_masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for image, mask in pairs:
        stem = image.stem
        shutil.copy2(image, image_dir / image.name)
        mask_name = f"{stem}_lab{mask.suffix.lower()}"
        shutil.copy2(mask, mask_dir / mask_name)
        count += 1
    return count


def main() -> None:
    args = parse_args()
    if not args.source.exists():
        raise FileNotFoundError(args.source)
    extract_archives(args.source)
    pairs = collect_pairs(args.source)
    needed = args.train + args.val + args.test
    if len(pairs) < needed:
        raise RuntimeError(f"found {len(pairs)} image/mask pairs, need at least {needed}")

    splits = {
        "train": pairs[: args.train],
        "val": pairs[args.train : args.train + args.val],
        "test": pairs[args.train + args.val : needed],
    }
    for split, split_pairs in splits.items():
        count = copy_pairs(split_pairs, args.dest, split)
        print(f"{split}: {count} pairs")
    print(f"organized dataset: {args.dest}")


if __name__ == "__main__":
    main()
