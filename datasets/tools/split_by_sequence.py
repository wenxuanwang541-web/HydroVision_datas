from __future__ import annotations

from argparse import ArgumentParser
import sys
from pathlib import Path
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


IMAGE_SUFFIXES = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


def parse_args():
    parser = ArgumentParser(description="Split sequentially named YOLO images and labels.")
    parser.add_argument("--images", required=True, help="Source image directory.")
    parser.add_argument("--labels", required=True, help="Source YOLO label directory.")
    parser.add_argument("--out", default="datasets/floating_objects", help="Output dataset directory.")
    parser.add_argument("--start", type=int, default=1, help="First image id.")
    parser.add_argument("--end", type=int, default=2400, help="Last image id.")
    parser.add_argument("--digits", type=int, default=6, help="Filename digits, for example 000001 has 6 digits.")
    parser.add_argument("--train-end", type=int, default=1680, help="Last id for train split.")
    parser.add_argument("--val-end", type=int, default=2160, help="Last id for val split. Remaining images go to test.")
    return parser.parse_args()


def find_image(image_dir: Path, stem: str) -> Path | None:
    for suffix in IMAGE_SUFFIXES:
        path = image_dir / f"{stem}{suffix}"
        if path.exists():
            return path
    return None


def split_name(image_id: int, train_end: int, val_end: int) -> str:
    if image_id <= train_end:
        return "train"
    if image_id <= val_end:
        return "val"
    return "test"


def main():
    args = parse_args()
    image_dir = Path(args.images)
    label_dir = Path(args.labels)
    out_dir = Path(args.out)

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory not found: {label_dir}")
    if not (args.start <= args.train_end < args.val_end < args.end):
        raise ValueError("Expected start <= train-end < val-end < end")

    counts = {"train": 0, "val": 0, "test": 0}
    missing_images = []
    missing_labels = []

    for image_id in range(args.start, args.end + 1):
        stem = f"{image_id:0{args.digits}d}"
        image_path = find_image(image_dir, stem)
        label_path = label_dir / f"{stem}.txt"

        if image_path is None:
            missing_images.append(stem)
            continue
        if not label_path.exists():
            missing_labels.append(stem)
            continue

        split = split_name(image_id, args.train_end, args.val_end)
        image_target = out_dir / "images" / split / image_path.name
        label_target = out_dir / "labels" / split / label_path.name
        image_target.parent.mkdir(parents=True, exist_ok=True)
        label_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, image_target)
        shutil.copy2(label_path, label_target)
        counts[split] += 1

    for split, count in counts.items():
        print(f"{split}: {count}")
    if missing_images:
        print(f"Missing images: {len(missing_images)}")
        print(", ".join(missing_images[:20]))
    if missing_labels:
        print(f"Missing labels: {len(missing_labels)}")
        print(", ".join(missing_labels[:20]))


if __name__ == "__main__":
    main()

