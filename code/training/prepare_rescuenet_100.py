from __future__ import annotations

import shutil
import zipfile
from pathlib import Path


SOURCE_ROOT = Path("/mnt/d/AI测试图片")
DEST_ROOT = Path("/mnt/d/RescueNetMini/data/segmentation_100")

SPLITS = {
    "train": {
        "zip": SOURCE_ROOT / "train.zip",
        "zip_prefix": "train-org-img/",
        "mask_dir": SOURCE_ROOT / "ColorMasks-TrainSet",
        "count": 80,
    },
    "val": {
        "zip": SOURCE_ROOT / "val.zip",
        "zip_prefix": "val-org-img/",
        "mask_dir": SOURCE_ROOT / "ColorMasks-ValSet",
        "count": 10,
    },
    "test": {
        "zip": SOURCE_ROOT / "test.zip",
        "zip_prefix": "test-org-img/",
        "mask_dir": SOURCE_ROOT / "ColorMasks-TestSet",
        "count": 10,
    },
}


def reset_split_dirs(split: str) -> tuple[Path, Path]:
    image_dir = DEST_ROOT / split / "images"
    mask_dir = DEST_ROOT / split / "color_masks"
    for path in (image_dir, mask_dir):
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
    return image_dir, mask_dir


def image_entries(zf: zipfile.ZipFile, prefix: str) -> list[str]:
    entries = [
        name
        for name in zf.namelist()
        if name.startswith(prefix) and name.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    return sorted(entries, key=lambda name: Path(name).stem)


def prepare_split(split: str, config: dict) -> int:
    image_dir, out_mask_dir = reset_split_dirs(split)
    source_mask_dir = config["mask_dir"]
    selected = 0

    with zipfile.ZipFile(config["zip"]) as zf:
        for entry in image_entries(zf, config["zip_prefix"]):
            image_name = Path(entry).name
            stem = Path(image_name).stem
            mask_path = source_mask_dir / f"{stem}_lab.png"
            if not mask_path.exists():
                continue

            with zf.open(entry) as src, (image_dir / image_name).open("wb") as dst:
                shutil.copyfileobj(src, dst)
            shutil.copy2(mask_path, out_mask_dir / f"{stem}_lab.png")
            selected += 1
            if selected >= config["count"]:
                break

    if selected < config["count"]:
        raise RuntimeError(f"{split}: selected {selected}, need {config['count']}")
    return selected


def main() -> None:
    total = 0
    for split, config in SPLITS.items():
        count = prepare_split(split, config)
        total += count
        print(f"{split}: {count}")
    print(f"total: {total}")
    print(f"dataset: {DEST_ROOT}")


if __name__ == "__main__":
    main()
