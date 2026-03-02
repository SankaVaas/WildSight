"""
WildSight — RF-DETR Fine-Tuning on Wildfire Smoke Dataset
==========================================================
Fine-tunes RF-DETR (DINOv2 backbone) on the merged WildSight dataset
of ~50,000 annotated smoke/fire images.

Usage:
    python model/train.py --config configs/wildsight.yaml
    python model/train.py --config configs/wildsight.yaml --resume checkpoints/last.pt
"""

import argparse
import os
import yaml
import torch
from pathlib import Path
from datetime import datetime


def parse_args():
    parser = argparse.ArgumentParser(description="WildSight RF-DETR Training")
    parser.add_argument("--config", type=str, default="configs/wildsight.yaml")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def train(cfg: dict, resume: str = None, device: str = "cuda"):
    """
    Fine-tune RF-DETR on the WildSight smoke dataset.

    RF-DETR key properties:
    - DINOv2 backbone (ViT-B/14) pretrained on LVD-142M
    - Deformable attention decoder
    - Real-time capable: 60+ mAP on COCO at competitive FPS
    - Especially strong on small objects → perfect for distant smoke plumes
    """
    print(f"\n{'='*60}")
    print(f"  WildSight RF-DETR Training")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Device: {device}")
    print(f"{'='*60}\n")

    # ── 1. Install RF-DETR if not present ──────────────────────────
    try:
        from rfdetr import RFDETRBase, RFDETRLarge
        print("✅ RF-DETR loaded")
    except ImportError:
        print("Installing RF-DETR...")
        os.system("pip install rfdetr -q")
        from rfdetr import RFDETRBase, RFDETRLarge

    # ── 2. Select model variant ─────────────────────────────────────
    model_variant = cfg["model"]["variant"]  # "base" or "large"
    num_classes   = cfg["model"]["num_classes"]  # 3: smoke_thin, smoke_dense, flame

    print(f"📦 Model variant  : RF-DETR-{model_variant.upper()}")
    print(f"🎯 Classes        : {cfg['model']['class_names']}")
    print(f"📁 Dataset root   : {cfg['data']['dataset_dir']}")
    print(f"🔢 Epochs         : {cfg['training']['epochs']}")
    print(f"📐 Image size     : {cfg['data']['image_size']}")
    print(f"📦 Batch size     : {cfg['training']['batch_size']}\n")

    ModelClass = RFDETRBase if model_variant == "base" else RFDETRLarge

    model = ModelClass(
        pretrain_weights="DINOv2",      # Start from DINOv2 pretrained
        num_classes=num_classes,
    )

    # ── 3. Training ─────────────────────────────────────────────────
    # RF-DETR uses a clean .train() API compatible with COCO-format datasets
    model.train(
        dataset_dir=cfg["data"]["dataset_dir"],        # expects /train, /valid, /test
        epochs=cfg["training"]["epochs"],
        batch_size=cfg["training"]["batch_size"],
        lr=cfg["training"]["lr"],
        output_dir=cfg["training"]["output_dir"],
        resume=resume,
    )

    print(f"\n✅ Training complete. Weights saved to: {cfg['training']['output_dir']}")


def main():
    args = parse_args()
    cfg  = load_config(args.config)
    train(cfg, resume=args.resume, device=args.device)


if __name__ == "__main__":
    main()
