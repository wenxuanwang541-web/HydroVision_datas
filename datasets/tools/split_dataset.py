from argparse import ArgumentParser
import sys
from pathlib import Path
from random import Random
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = ArgumentParser(description="Split YOLO-format images and labels into train/val/test folders.")
    parser.add_argument("--images", required=True, help="Source image directory.")
    parser.add_argument("--labels", required=True, help="Source YOLO label directory.")
    parser.add_argument("--out", default="datasets/floating_objects", help="Output dataset directory.")
    parser.add_argument("--train", type=float, default=0.7, help="Train ratio.")
    parser.add_argument("--val", type=float, default=0.2, help="Validation ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--clean", action="store_true", help="Remove files in old split folders before copying.")
    return parser.parse_args()


def copy_pair(image_path: Path, label_dir: Path, out_dir: Path, split: str) -> None:
    label_path = label_dir / f"{image_path.stem}.txt"

    image_target = out_dir / "images" / split / image_path.name
    label_target = out_dir / "labels" / split / label_path.name
    image_target.parent.mkdir(parents=True, exist_ok=True)
    label_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, image_target)
    shutil.copy2(label_path, label_target)


def clean_split_dirs(out_dir: Path) -> None:
    for kind in ("images", "labels"):
        for split in ("train", "val", "test"):
            folder = out_dir / kind / split
            if folder.exists():
                for path in folder.iterdir():
                    if path.is_file():
                        path.unlink()
            folder.mkdir(parents=True, exist_ok=True)


def main():
    args = parse_args()
    image_dir = Path(args.images)
    label_dir = Path(args.labels)
    out_dir = Path(args.out)

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory not found: {label_dir}")
    if args.train <= 0 or args.val <= 0 or args.train + args.val >= 1:
        raise ValueError("Ratios must satisfy: train > 0, val > 0, train + val < 1")

    images = []
    missing_labels = []
    for path in sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES):
        if (label_dir / f"{path.stem}.txt").exists():
            images.append(path)
        else:
            missing_labels.append(path.name)

    if not images:
        raise ValueError("No image/label pairs found.")

    if args.clean:
        clean_split_dirs(out_dir)

    Random(args.seed).shuffle(images)

    train_end = int(len(images) * args.train)
    val_end = train_end + int(len(images) * args.val)
    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:],
    }

    for split, split_images in splits.items():
        for image_path in split_images:
            copy_pair(image_path, label_dir, out_dir, split)
        print(f"{split}: {len(split_images)} images")
    if missing_labels:
        print(f"Skipped images without labels: {len(missing_labels)}")


if __name__ == "__main__":
    main()
