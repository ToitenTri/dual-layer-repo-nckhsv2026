"""Create deterministic train/validation/test copies from data/final."""

import argparse
import random
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def split_class_files(files: list[Path], train_ratio: float, val_ratio: float, seed: int):
    shuffled = sorted(files)
    random.Random(seed).shuffle(shuffled)
    train_end = int(len(shuffled) * train_ratio)
    val_end = train_end + int(len(shuffled) * val_ratio)
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PROJECT_ROOT / "data" / "final")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1:
        parser.error("train-ratio and val-ratio must be positive and sum to less than 1")
    if not args.source.is_dir():
        parser.error(f"Source directory does not exist: {args.source}")

    classes = sorted(path for path in args.source.iterdir() if path.is_dir())
    if not classes:
        parser.error(f"No class folders found in {args.source}")

    split_files = {}
    for class_dir in classes:
        images = [
            path for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not images:
            parser.error(f"No supported images found in {class_dir}")
        split_files[class_dir.name] = split_class_files(
            images, args.train_ratio, args.val_ratio, args.seed
        )

    for split in ("train", "val", "test"):
        for class_name in split_files:
            target = args.output / split / class_name
            existing_images = [
                path for path in target.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ] if target.exists() else []
            if existing_images:
                parser.error(f"Destination already contains images; refusing to mix data: {target}")

    totals = {split: 0 for split in ("train", "val", "test")}
    for class_name, partitions in split_files.items():
        for split, files in partitions.items():
            target_dir = args.output / split / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for source_file in files:
                relative_name = source_file.relative_to(args.source / class_name)
                target_file = target_dir / relative_name
                target_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_file, target_file)
            totals[split] += len(files)
            print(f"{split}/{class_name}: {len(files)} images")

    print(f"Total: {sum(totals.values())} images; {totals}")


if __name__ == "__main__":
    main()
