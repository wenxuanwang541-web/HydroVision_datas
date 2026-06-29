import os
import sys
import random
import shutil
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

BASE_DIR = PROJECT_ROOT
DATASET_DIR = BASE_DIR / "datasets" / "floating_objects"


def analyze_class_distribution():
    print("=" * 60)
    print("Class Distribution Analysis")
    print("=" * 60)
    
    all_labels = []
    label_dirs = [
        DATASET_DIR / "labels" / "train",
        DATASET_DIR / "labels" / "val",
        DATASET_DIR / "labels" / "test",
    ]
    
    for lbl_dir in label_dirs:
        for lbl_file in lbl_dir.glob("*.txt"):
            with open(lbl_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 1:
                            cls_id = int(parts[0])
                            all_labels.append(cls_id)
    
    class_counts = defaultdict(int)
    for cls_id in all_labels:
        class_counts[cls_id] += 1
    
    total = len(all_labels)
    max_count = max(class_counts.values()) if class_counts else 0
    
    class_names = {
        0: "domestic_waste",
        1: "branches_leaves",
        2: "unknown_float",
        3: "aquatic_weeds",
        4: "plastic_waste",
        5: "industrial_waste",
    }
    
    print(f"\nTotal annotations: {total}")
    print(f"\n{'Class':<20} {'ID':<5} {'Count':<8} {'Ratio':<10} {'Weight':<10}")
    print("-" * 55)
    
    class_weights = {}
    for cls_id in sorted(class_counts.keys()):
        count = class_counts[cls_id]
        ratio = count / total
        weight = max_count / count if count > 0 else 1.0
        class_weights[cls_id] = weight
        name = class_names.get(cls_id, f"class_{cls_id}")
        print(f"{name:<20} {cls_id:<5} {count:<8} {ratio:.4f}      {weight:.2f}")
    
    print("\nClass weights for training:")
    print(f"  cls_weights: {[class_weights.get(i, 1.0) for i in range(6)]}")
    
    return class_counts, class_weights


def create_balanced_dataset(target_samples_per_class=200):
    print("\n" + "=" * 60)
    print("Creating Balanced Dataset")
    print("=" * 60)
    
    source_train_imgs = DATASET_DIR / "images" / "train"
    source_train_labels = DATASET_DIR / "labels" / "train"
    
    balanced_dir = DATASET_DIR / "balanced"
    balanced_train_imgs = balanced_dir / "images" / "train"
    balanced_train_labels = balanced_dir / "labels" / "train"
    balanced_val_imgs = balanced_dir / "images" / "val"
    balanced_val_labels = balanced_dir / "labels" / "val"
    balanced_test_imgs = balanced_dir / "images" / "test"
    balanced_test_labels = balanced_dir / "labels" / "test"
    
    for d in [balanced_train_imgs, balanced_train_labels, 
              balanced_val_imgs, balanced_val_labels,
              balanced_test_imgs, balanced_test_labels]:
        d.mkdir(parents=True, exist_ok=True)
    
    class_to_images = defaultdict(list)
    for img_file in source_train_imgs.glob("*.jpg"):
        lbl_file = source_train_labels / f"{img_file.stem}.txt"
        if lbl_file.exists():
            with open(lbl_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 1:
                            cls_id = int(parts[0])
                            class_to_images[cls_id].append((img_file, lbl_file))
    
    print(f"\nOriginal class distribution in training set:")
    for cls_id in sorted(class_to_images.keys()):
        print(f"  Class {cls_id}: {len(class_to_images[cls_id])} images")
    
    selected_pairs = []
    for cls_id, pairs in class_to_images.items():
        count = len(pairs)
        if count >= target_samples_per_class:
            selected = random.sample(pairs, target_samples_per_class)
        else:
            selected = pairs.copy()
            while len(selected) < target_samples_per_class:
                selected.append(random.choice(pairs))
        selected_pairs.extend(selected)
    
    random.shuffle(selected_pairs)
    
    val_split = int(len(selected_pairs) * 0.15)
    val_pairs = selected_pairs[:val_split]
    train_pairs = selected_pairs[val_split:]
    
    for img_path, lbl_path in train_pairs:
        shutil.copy2(img_path, balanced_train_imgs / img_path.name)
        shutil.copy2(lbl_path, balanced_train_labels / lbl_path.name)
    
    for img_path, lbl_path in val_pairs:
        shutil.copy2(img_path, balanced_val_imgs / img_path.name)
        shutil.copy2(lbl_path, balanced_val_labels / lbl_path.name)
    
    source_test_imgs = DATASET_DIR / "images" / "test"
    source_test_labels = DATASET_DIR / "labels" / "test"
    for img_file in source_test_imgs.glob("*.jpg"):
        lbl_file = source_test_labels / f"{img_file.stem}.txt"
        if lbl_file.exists():
            shutil.copy2(img_file, balanced_test_imgs / img_file.name)
            shutil.copy2(lbl_file, balanced_test_labels / lbl_file.name)
    
    print(f"\nBalanced dataset created:")
    print(f"  Training: {len(train_pairs)} image-label pairs")
    print(f"  Validation: {len(val_pairs)} image-label pairs")
    print(f"  Test: {len(list(balanced_test_imgs.glob('*.jpg')))} image-label pairs")
    
    balanced_yaml = balanced_dir / "data.yaml"
    with open(balanced_yaml, "w") as f:
        f.write(f"""path: ../datasets/floating_objects/balanced
train: images/train
val: images/val
test: images/test

names:
  0: domestic_waste
  1: branches_leaves
  2: unknown_float
  3: aquatic_weeds
  4: plastic_waste
  5: industrial_waste
""")
    
    print(f"\nBalanced data.yaml created at: {balanced_yaml}")
    
    return balanced_yaml


def enhance_rare_classes():
    print("\n" + "=" * 60)
    print("Enhancing Rare Classes")
    print("=" * 60)
    
    import cv2
    import numpy as np
    
    source_train_imgs = DATASET_DIR / "images" / "train"
    source_train_labels = DATASET_DIR / "labels" / "train"
    
    enhanced_dir = DATASET_DIR / "enhanced"
    enhanced_train_imgs = enhanced_dir / "images" / "train"
    enhanced_train_labels = enhanced_dir / "labels" / "train"
    
    for d in [enhanced_train_imgs, enhanced_train_labels]:
        d.mkdir(parents=True, exist_ok=True)
    
    class_to_images = defaultdict(list)
    for img_file in source_train_imgs.glob("*.jpg"):
        lbl_file = source_train_labels / f"{img_file.stem}.txt"
        if lbl_file.exists():
            with open(lbl_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 1:
                            cls_id = int(parts[0])
                            class_to_images[cls_id].append((img_file, lbl_file))
    
    rare_classes = [2, 3, 4, 5]
    
    augmentation_count = 3
    
    for cls_id in rare_classes:
        pairs = class_to_images.get(cls_id, [])
        print(f"Enhancing class {cls_id}: {len(pairs)} original images, creating {len(pairs) * augmentation_count} augmentations")
        
        for idx, (img_path, lbl_path) in enumerate(pairs):
            img = cv2.imread(str(img_path))
            
            for aug_idx in range(augmentation_count):
                augmented = img.copy()
                
                if aug_idx == 0:
                    augmented = cv2.flip(augmented, 1)
                elif aug_idx == 1:
                    brightness = random.uniform(0.8, 1.2)
                    augmented = cv2.convertScaleAbs(augmented, alpha=brightness, beta=0)
                elif aug_idx == 2:
                    contrast = random.uniform(0.8, 1.2)
                    augmented = cv2.convertScaleAbs(augmented, alpha=contrast, beta=0)
                
                new_name = f"{img_path.stem}_aug{aug_idx}.jpg"
                cv2.imwrite(str(enhanced_train_imgs / new_name), augmented)
                
                shutil.copy2(lbl_path, enhanced_train_labels / f"{img_path.stem}_aug{aug_idx}.txt")
    
    for img_file in source_train_imgs.glob("*.jpg"):
        lbl_file = source_train_labels / f"{img_file.stem}.txt"
        if lbl_file.exists():
            if not (enhanced_train_imgs / img_file.name).exists():
                shutil.copy2(img_file, enhanced_train_imgs / img_file.name)
                shutil.copy2(lbl_file, enhanced_train_labels / lbl_file.name)
    
    source_val_imgs = DATASET_DIR / "images" / "val"
    source_val_labels = DATASET_DIR / "labels" / "val"
    enhanced_val_imgs = enhanced_dir / "images" / "val"
    enhanced_val_labels = enhanced_dir / "labels" / "val"
    for d in [enhanced_val_imgs, enhanced_val_labels]:
        d.mkdir(parents=True, exist_ok=True)
    
    for img_file in source_val_imgs.glob("*.jpg"):
        lbl_file = source_val_labels / f"{img_file.stem}.txt"
        if lbl_file.exists():
            shutil.copy2(img_file, enhanced_val_imgs / img_file.name)
            shutil.copy2(lbl_file, enhanced_val_labels / lbl_file.name)
    
    source_test_imgs = DATASET_DIR / "images" / "test"
    source_test_labels = DATASET_DIR / "labels" / "test"
    enhanced_test_imgs = enhanced_dir / "images" / "test"
    enhanced_test_labels = enhanced_dir / "labels" / "test"
    for d in [enhanced_test_imgs, enhanced_test_labels]:
        d.mkdir(parents=True, exist_ok=True)
    
    for img_file in source_test_imgs.glob("*.jpg"):
        lbl_file = source_test_labels / f"{img_file.stem}.txt"
        if lbl_file.exists():
            shutil.copy2(img_file, enhanced_test_imgs / img_file.name)
            shutil.copy2(lbl_file, enhanced_test_labels / lbl_file.name)
    
    enhanced_yaml = enhanced_dir / "data.yaml"
    with open(enhanced_yaml, "w") as f:
        f.write(f"""path: ../datasets/floating_objects/enhanced
train: images/train
val: images/val
test: images/test

names:
  0: domestic_waste
  1: branches_leaves
  2: unknown_float
  3: aquatic_weeds
  4: plastic_waste
  5: industrial_waste
""")
    
    print(f"\nEnhanced dataset created at: {enhanced_dir}")
    print(f"Enhanced data.yaml: {enhanced_yaml}")
    
    return enhanced_yaml


def main():
    class_counts, class_weights = analyze_class_distribution()
    
    print("\nOptions:")
    print("1. Create balanced dataset (oversample rare classes)")
    print("2. Create enhanced dataset (augment rare classes)")
    print("3. Create both")
    
    choice = input("\nEnter your choice (1/2/3): ").strip()
    
    if choice in ["1", "3"]:
        balanced_yaml = create_balanced_dataset()
    
    if choice in ["2", "3"]:
        enhanced_yaml = enhance_rare_classes()
    
    print("\n" + "=" * 60)
    print("Data Preprocessing Complete!")
    print("=" * 60)
    print("\nYou can now use the new datasets:")
    if choice in ["1", "3"]:
        print(f"  Balanced dataset: --data datasets/floating_objects/balanced/data.yaml")
    if choice in ["2", "3"]:
        print(f"  Enhanced dataset: --data datasets/floating_objects/enhanced/data.yaml")


if __name__ == "__main__":
    main()