import os
import sys
import shutil
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

BASE_DIR = PROJECT_ROOT
RAW_DIR = BASE_DIR / "raw"
DATASET_DIR = BASE_DIR / "datasets" / "floating_objects"

RAW_IMAGES_DIR = RAW_DIR / "images" / "JPEGImages"
RAW_LABELS_DIR = RAW_DIR / "labels"

TARGET_IMAGES_TRAIN = DATASET_DIR / "images" / "train"
TARGET_IMAGES_VAL = DATASET_DIR / "images" / "val"
TARGET_IMAGES_TEST = DATASET_DIR / "images" / "test"

TARGET_LABELS_TRAIN = DATASET_DIR / "labels" / "train"
TARGET_LABELS_VAL = DATASET_DIR / "labels" / "val"
TARGET_LABELS_TEST = DATASET_DIR / "labels" / "test"


def create_directories():
    dirs = [
        TARGET_IMAGES_TRAIN,
        TARGET_IMAGES_VAL,
        TARGET_IMAGES_TEST,
        TARGET_LABELS_TRAIN,
        TARGET_LABELS_VAL,
        TARGET_LABELS_TEST,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {d}")


def collect_image_label_pairs():
    image_files = sorted(RAW_IMAGES_DIR.glob("*.jpg"))
    label_files = sorted(RAW_LABELS_DIR.glob("*.txt"))
    
    image_dict = {img.stem: img for img in image_files}
    label_dict = {lbl.stem: lbl for lbl in label_files}
    
    pairs = []
    missing_labels = []
    missing_images = []
    
    for img_name, img_path in image_dict.items():
        if img_name in label_dict:
            pairs.append((img_path, label_dict[img_name]))
        else:
            missing_labels.append(img_name)
    
    for lbl_name, lbl_path in label_dict.items():
        if lbl_name not in image_dict:
            missing_images.append(lbl_name)
    
    if missing_labels:
        print(f"WARNING: {len(missing_labels)} images have no labels: {missing_labels[:10]}...")
    if missing_images:
        print(f"WARNING: {len(missing_images)} labels have no images: {missing_images[:10]}...")
    
    print(f"Found {len(pairs)} valid image-label pairs")
    return pairs


def split_and_copy(pairs, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    random.seed(42)
    random.shuffle(pairs)
    
    total = len(pairs)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)
    test_count = total - train_count - val_count
    
    train_pairs = pairs[:train_count]
    val_pairs = pairs[train_count : train_count + val_count]
    test_pairs = pairs[train_count + val_count :]
    
    print(f"\nSplitting data:")
    print(f"  Train: {len(train_pairs)} ({len(train_pairs)/total*100:.1f}%)")
    print(f"  Val: {len(val_pairs)} ({len(val_pairs)/total*100:.1f}%)")
    print(f"  Test: {len(test_pairs)} ({len(test_pairs)/total*100:.1f}%)")
    
    copy_pairs(train_pairs, TARGET_IMAGES_TRAIN, TARGET_LABELS_TRAIN, "train")
    copy_pairs(val_pairs, TARGET_IMAGES_VAL, TARGET_LABELS_VAL, "val")
    copy_pairs(test_pairs, TARGET_IMAGES_TEST, TARGET_LABELS_TEST, "test")


def copy_pairs(pairs, img_dir, lbl_dir, split_name):
    copied_count = 0
    for img_path, lbl_path in pairs:
        try:
            shutil.copy2(img_path, img_dir / img_path.name)
            shutil.copy2(lbl_path, lbl_dir / lbl_path.name)
            copied_count += 1
        except Exception as e:
            print(f"ERROR: Failed to copy {img_path.name}: {e}")
    
    print(f"  Copied {copied_count} pairs to {split_name} split")


def verify_copy():
    print("\nVerifying copy results:")
    
    splits = [
        ("train", TARGET_IMAGES_TRAIN, TARGET_LABELS_TRAIN),
        ("val", TARGET_IMAGES_VAL, TARGET_LABELS_VAL),
        ("test", TARGET_IMAGES_TEST, TARGET_LABELS_TEST),
    ]
    
    total_images = 0
    total_labels = 0
    
    for split_name, img_dir, lbl_dir in splits:
        img_count = len(list(img_dir.glob("*.jpg")))
        lbl_count = len(list(lbl_dir.glob("*.txt")))
        
        img_names = {f.stem for f in img_dir.glob("*.jpg")}
        lbl_names = {f.stem for f in lbl_dir.glob("*.txt")}
        
        mismatch = img_names.symmetric_difference(lbl_names)
        
        print(f"  {split_name}: {img_count} images, {lbl_count} labels")
        if mismatch:
            print(f"    WARNING: Mismatched files: {mismatch}")
        
        total_images += img_count
        total_labels += lbl_count
    
    print(f"\nTotal: {total_images} images, {total_labels} labels")
    
    if total_images == total_labels:
        print("SUCCESS: All images have matching labels!")
        return True
    else:
        print("ERROR: Image and label counts mismatch!")
        return False


def check_label_format():
    print("\nChecking label format:")
    
    all_labels = []
    for split in ["train", "val", "test"]:
        lbl_dir = DATASET_DIR / "labels" / split
        for lbl_file in lbl_dir.glob("*.txt"):
            with open(lbl_file, "r") as f:
                lines = f.readlines()
                for line in lines:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) == 5:
                            try:
                                cls_id = int(parts[0])
                                coords = [float(p) for p in parts[1:]]
                                if all(0 <= c <= 1 for c in coords):
                                    all_labels.append(cls_id)
                                else:
                                    print(f"WARNING: Invalid coordinates in {lbl_file.name}: {line}")
                            except ValueError:
                                print(f"WARNING: Invalid format in {lbl_file.name}: {line}")
                        else:
                            print(f"WARNING: Unexpected format in {lbl_file.name}: {line}")
    
    if all_labels:
        unique_classes = sorted(set(all_labels))
        class_counts = {c: all_labels.count(c) for c in unique_classes}
        print(f"  Classes found: {unique_classes}")
        print(f"  Class distribution: {class_counts}")


def main():
    print("=" * 60)
    print("Dataset Migration Script")
    print("=" * 60)
    
    print(f"\nRaw images dir: {RAW_IMAGES_DIR}")
    print(f"Raw labels dir: {RAW_LABELS_DIR}")
    print(f"Target dataset dir: {DATASET_DIR}")
    
    create_directories()
    
    pairs = collect_image_label_pairs()
    
    if not pairs:
        print("ERROR: No valid image-label pairs found!")
        return
    
    split_and_copy(pairs)
    
    if verify_copy():
        check_label_format()
        
        print("\n" + "=" * 60)
        print("Migration completed successfully!")
        print("=" * 60)
        print(f"\nTotal migrated: {len(pairs)} image-label pairs")
        print("Dataset is ready for training!")


if __name__ == "__main__":
    main()