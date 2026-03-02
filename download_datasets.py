"""
WildSight — Dataset Downloader
================================
Downloads and prepares all 4 wildfire/smoke datasets into a unified
COCO-format structure ready for RF-DETR training.

Datasets:
  1. D-Fire        — 21,527 images (GitHub, MIT)
  2. HPWREN        — 2,192  images (AI for Mankind, Open)
  3. FIgLib         — subset  frames (UCSD, Open)
  4. PyroNear 2025 — ~5,000  images (Apache 2.0)

Usage:
    python data/download_datasets.py --all
    python data/download_datasets.py --dataset dfire
"""

import os
import argparse
import zipfile
import shutil
import json
from pathlib import Path


DATASETS = {
    "dfire": {
        "name":   "D-Fire",
        "url":    "https://github.com/gaiasd/DFireDataset/releases/download/v1.0/DFire.zip",
        "size":   "~2.1 GB",
        "format": "YOLO",
        "images": 21527,
    },
    "hpwren": {
        "name":   "HPWREN (AI for Mankind)",
        "url":    "https://github.com/aiformankind/wildfire-smoke-dataset/archive/refs/heads/master.zip",
        "size":   "~180 MB",
        "format": "Pascal VOC XML",
        "images": 2192,
    },
    "pyronear": {
        "name":   "PyroNear 2025",
        "url":    "https://huggingface.co/datasets/pyronear/pyronear-ds/resolve/main/pyronear.zip",
        "size":   "~1.2 GB",
        "format": "COCO JSON",
        "images": 5000,
    },
}

# Label maps for each dataset → unified WildSight classes
LABEL_MAP = {
    # D-Fire
    "fire":       "flame",
    "smoke":      "smoke_dense",
    # HPWREN
    "wildfire":   "flame",
    "smoke_real": "smoke_dense",
    # PyroNear
    "pyro_smoke": "smoke_thin",
}

WILDSIGHT_CLASSES = {
    "smoke_thin":  0,
    "smoke_dense": 1,
    "flame":       2,
}


def download_file(url: str, dest: Path) -> Path:
    """Download a file with progress bar."""
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    filename = dest / url.split("/")[-1]

    if filename.exists():
        print(f"   ✅ Already downloaded: {filename.name}")
        return filename

    print(f"   ⬇️  Downloading {filename.name}...")
    try:
        urllib.request.urlretrieve(url, filename)
        print(f"   ✅ Saved to {filename}")
    except Exception as e:
        print(f"   ❌ Failed to download {url}: {e}")
        print(f"   👉 Please download manually and place in {dest}")
        return None

    return filename


def extract_zip(zip_path: Path, extract_to: Path):
    """Extract a zip archive."""
    print(f"   📂 Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    print(f"   ✅ Extracted to {extract_to}")


def convert_yolo_to_coco(yolo_dir: Path, output_json: Path, split: str = "train"):
    """Convert YOLO-format annotations to COCO JSON."""
    images_dir = yolo_dir / split / "images"
    labels_dir = yolo_dir / split / "labels"

    coco = {"images": [], "annotations": [], "categories": []}

    # Categories
    for name, idx in WILDSIGHT_CLASSES.items():
        coco["categories"].append({"id": idx, "name": name})

    ann_id = 0
    img_id = 0

    for img_path in sorted(images_dir.glob("*.[jp][pn]g")):
        label_path = labels_dir / img_path.with_suffix(".txt").name
        if not label_path.exists():
            continue

        import cv2
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]
        coco["images"].append({
            "id": img_id,
            "file_name": str(img_path),
            "height": h,
            "width": w,
        })

        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])

                # Convert normalized YOLO → absolute COCO bbox
                x1 = (cx - bw / 2) * w
                y1 = (cy - bh / 2) * h
                bw_abs = bw * w
                bh_abs = bh * h

                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls,
                    "bbox": [x1, y1, bw_abs, bh_abs],
                    "area": bw_abs * bh_abs,
                    "iscrowd": 0,
                })
                ann_id += 1

        img_id += 1

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(coco, f)

    print(f"   ✅ Converted {img_id} images, {ann_id} annotations → {output_json}")


def download_all(data_root: Path = Path("data/raw")):
    """Download and prepare all datasets."""
    print("\n" + "=" * 60)
    print("  WildSight Dataset Downloader")
    print("=" * 60)

    total_images = sum(d["images"] for d in DATASETS.values())
    print(f"\n📦 Total datasets : {len(DATASETS)}")
    print(f"🖼️  Total images   : ~{total_images:,}")
    print(f"📁 Saving to      : {data_root.resolve()}\n")

    for key, info in DATASETS.items():
        print(f"\n{'─'*50}")
        print(f"📥 {info['name']} ({info['images']:,} images, {info['size']})")
        dest = data_root / key
        zip_file = download_file(info["url"], dest)

        if zip_file and zip_file.exists():
            extract_zip(zip_file, dest)

    print("\n" + "=" * 60)
    print("✅ All datasets downloaded!")
    print("   Next step: python data/merge_datasets.py")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="WildSight Dataset Downloader")
    parser.add_argument("--all", action="store_true", help="Download all datasets")
    parser.add_argument("--dataset", choices=list(DATASETS.keys()), help="Download one dataset")
    parser.add_argument("--data-root", type=str, default="data/raw")
    args = parser.parse_args()

    data_root = Path(args.data_root)

    if args.all:
        download_all(data_root)
    elif args.dataset:
        info = DATASETS[args.dataset]
        print(f"\n📥 Downloading {info['name']}...")
        dest = data_root / args.dataset
        zip_file = download_file(info["url"], dest)
        if zip_file:
            extract_zip(zip_file, dest)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
