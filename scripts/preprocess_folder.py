"""Turn a folder of photos into data/processed/{train,val}/*.png plus manifest.csv, 400 x 400 each.

Stand-in for scripts/download.py + scripts/preprocess.py when Imagenette isn't reachable. Each image is
resized so its short side is SIZE, then center-cropped to SIZE x SIZE (divisible by ROWS and COLS).

Usage: python scripts/preprocess_folder.py <image_dir> [--val-fraction 0.2] [--seed 0]
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from interlock.data_collection.dataset import PROCESSED_DIR

SIZE = 400


def square_crop(image: Image.Image, size: int = SIZE) -> Image.Image:
    scale = size / min(image.size)
    resized = image.resize((max(size, round(image.width * scale)), max(size, round(image.height * scale))), Image.LANCZOS)
    left, top = (resized.width - size) // 2, (resized.height - size) // 2
    return resized.crop((left, top, left + size, top + size))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image_dir", type=Path)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()

    paths = sorted(p for p in args.image_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    order = np.random.default_rng(args.seed).permutation(len(paths))
    num_val = round(args.val_fraction * len(paths))
    rows = []
    for rank, index in enumerate(order):
        split = "val" if rank < num_val else "train"
        relative = Path(split) / f"{paths[index].stem}.png"
        (args.out / split).mkdir(parents=True, exist_ok=True)
        square_crop(Image.open(paths[index]).convert("RGB")).save(args.out / relative)
        rows.append({"path": relative.as_posix(), "split": split, "source": paths[index].name})

    with open(args.out / "manifest.csv", "w", newline="") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=["path", "split", "source"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows) - num_val} train, {num_val} val images in {args.out}")


if __name__ == "__main__":
    main()