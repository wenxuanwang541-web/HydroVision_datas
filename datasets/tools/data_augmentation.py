import os
import sys
import cv2
import numpy as np
import random
from pathlib import Path
from argparse import ArgumentParser

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_image(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Failed to load image: {path}")
    return img


def load_labels(label_path, img_w, img_h):
    labels = []
    if label_path.exists():
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls = int(parts[0])
                    x, y, w, h = map(float, parts[1:5])
                    labels.append({
                        "cls": cls,
                        "x": x * img_w,
                        "y": y * img_h,
                        "w": w * img_w,
                        "h": h * img_h,
                    })
    return labels


def save_labels(labels, save_path, img_w, img_h):
    with open(save_path, "w") as f:
        for label in labels:
            x = label["x"] / img_w
            y = label["y"] / img_h
            w = label["w"] / img_w
            h = label["h"] / img_h
            f.write(f"{label['cls']} {x} {y} {w} {h}\n")


def mosaic_augmentation(images, labels_list, output_size=640):
    mosaic = np.zeros((output_size, output_size, 3), dtype=np.uint8)
    
    indices = [0, 1, 2, 3]
    random.shuffle(indices)
    
    coords = [
        (0, 0),
        (output_size // 2, 0),
        (0, output_size // 2),
        (output_size // 2, output_size // 2),
    ]
    
    final_labels = []
    
    for i, idx in enumerate(indices):
        img = images[idx]
        labels = labels_list[idx]
        x_offset, y_offset = coords[i]
        target_w = output_size // 2
        target_h = output_size // 2
        
        scale_w = target_w / img.shape[1]
        scale_h = target_h / img.shape[0]
        scale = min(scale_w, scale_h)
        
        resized_w = int(img.shape[1] * scale)
        resized_h = int(img.shape[0] * scale)
        resized_img = cv2.resize(img, (resized_w, resized_h))
        
        paste_x = x_offset + (target_w - resized_w) // 2
        paste_y = y_offset + (target_h - resized_h) // 2
        
        mosaic[paste_y:paste_y + resized_h, paste_x:paste_x + resized_w] = resized_img
        
        for label in labels:
            new_x = label["x"] * scale + paste_x
            new_y = label["y"] * scale + paste_y
            new_w = label["w"] * scale
            new_h = label["h"] * scale
            
            if (new_x + new_w / 2 > 0 and 
                new_x - new_w / 2 < output_size and
                new_y + new_h / 2 > 0 and
                new_y - new_h / 2 < output_size):
                final_labels.append({
                    "cls": label["cls"],
                    "x": new_x,
                    "y": new_y,
                    "w": new_w,
                    "h": new_h,
                })
    
    return mosaic, final_labels


def copy_paste_augmentation(base_img, base_labels, paste_img, paste_labels, paste_ratio=0.5):
    result_img = base_img.copy()
    result_labels = base_labels.copy()
    
    if random.random() > paste_ratio:
        return result_img, result_labels
    
    paste_w, paste_h = paste_img.shape[1], paste_img.shape[0]
    base_w, base_h = base_img.shape[1], base_img.shape[0]
    
    scale = random.uniform(0.3, 0.8)
    new_w = int(paste_w * scale)
    new_h = int(paste_h * scale)
    
    resized_paste = cv2.resize(paste_img, (new_w, new_h))
    
    x_offset = random.randint(0, max(0, base_w - new_w))
    y_offset = random.randint(0, max(0, base_h - new_h))
    
    mask = np.ones((new_h, new_w, 3), dtype=np.uint8) * 255
    
    for y in range(new_h):
        for x in range(new_w):
            if np.mean(resized_paste[y, x]) > 50:
                result_img[y_offset + y, x_offset + x] = resized_paste[y, x]
    
    for label in paste_labels:
        new_x = label["x"] * scale + x_offset
        new_y = label["y"] * scale + y_offset
        new_w = label["w"] * scale
        new_h = label["h"] * scale
        
        result_labels.append({
            "cls": label["cls"],
            "x": new_x,
            "y": new_y,
            "w": new_w,
            "h": new_h,
        })
    
    return result_img, result_labels


def main():
    parser = ArgumentParser(description="Mosaic + Copy-Paste data augmentation")
    parser.add_argument("--input-dir", default="datasets/floating_objects", help="Input dataset directory")
    parser.add_argument("--output-dir", default="datasets/floating_objects_augmented", help="Output directory")
    parser.add_argument("--mosaic-count", type=int, default=200, help="Number of mosaic images")
    parser.add_argument("--copy-paste-count", type=int, default=200, help="Number of copy-paste images")
    parser.add_argument("--img-size", type=int, default=640, help="Output image size")
    args = parser.parse_args()

    base_dir = PROJECT_ROOT
    input_dir = base_dir / args.input_dir
    output_dir = base_dir / args.output_dir
    
    train_img_dir = input_dir / "images" / "train"
    train_label_dir = input_dir / "labels" / "train"
    
    aug_img_dir = output_dir / "images" / "train"
    aug_label_dir = output_dir / "labels" / "train"
    aug_img_dir.mkdir(parents=True, exist_ok=True)
    aug_label_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(train_img_dir.glob("*.jpg"))
    image_files += sorted(train_img_dir.glob("*.png"))
    print(f"Found {len(image_files)} training images")

    print("\nGenerating Mosaic augmented images...")
    for i in range(args.mosaic_count):
        selected = random.sample(image_files, min(4, len(image_files)))
        images = []
        labels_list = []
        
        for f in selected:
            img = load_image(f)
            label_path = train_label_dir / f"{f.stem}.txt"
            labels = load_labels(label_path, img.shape[1], img.shape[0])
            images.append(img)
            labels_list.append(labels)
        
        mosaic, final_labels = mosaic_augmentation(images, labels_list, args.img_size)
        
        save_img_path = aug_img_dir / f"mosaic_{i:06d}.jpg"
        save_label_path = aug_label_dir / f"mosaic_{i:06d}.txt"
        
        cv2.imwrite(str(save_img_path), mosaic)
        save_labels(final_labels, save_label_path, args.img_size, args.img_size)
        
        if (i + 1) % 50 == 0:
            print(f"  Generated {i + 1}/{args.mosaic_count} mosaic images")

    print("\nGenerating Copy-Paste augmented images...")
    for i in range(args.copy_paste_count):
        base_idx = random.randint(0, len(image_files) - 1)
        paste_idx = random.randint(0, len(image_files) - 1)
        
        base_file = image_files[base_idx]
        paste_file = image_files[paste_idx]
        
        base_img = load_image(base_file)
        base_label_path = train_label_dir / f"{base_file.stem}.txt"
        base_labels = load_labels(base_label_path, base_img.shape[1], base_img.shape[0])
        
        paste_img = load_image(paste_file)
        paste_label_path = train_label_dir / f"{paste_file.stem}.txt"
        paste_labels = load_labels(paste_label_path, paste_img.shape[1], paste_img.shape[0])
        
        result_img, result_labels = copy_paste_augmentation(base_img, base_labels, paste_img, paste_labels)
        
        result_img = cv2.resize(result_img, (args.img_size, args.img_size))
        
        scale_w = args.img_size / base_img.shape[1]
        scale_h = args.img_size / base_img.shape[0]
        
        scaled_labels = []
        for label in result_labels:
            scaled_labels.append({
                "cls": label["cls"],
                "x": label["x"] * scale_w,
                "y": label["y"] * scale_h,
                "w": label["w"] * scale_w,
                "h": label["h"] * scale_h,
            })
        
        save_img_path = aug_img_dir / f"copypaste_{i:06d}.jpg"
        save_label_path = aug_label_dir / f"copypaste_{i:06d}.txt"
        
        cv2.imwrite(str(save_img_path), result_img)
        save_labels(scaled_labels, save_label_path, args.img_size, args.img_size)
        
        if (i + 1) % 50 == 0:
            print(f"  Generated {i + 1}/{args.copy_paste_count} copy-paste images")

    print(f"\nAugmentation completed!")
    print(f"  Total augmented images: {args.mosaic_count + args.copy_paste_count}")
    print(f"  Output directory: {output_dir}")


if __name__ == "__main__":
    main()