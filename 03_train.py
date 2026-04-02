"""
STEP 3: Train YOLOv8-OBB
==========================
Uses Ultralytics YOLOv8 Oriented Bounding Box model.
Handles rectangular plots at any angle including 90° rotations.

Install:
    pip install ultralytics albumentations opencv-python-headless

Run:
    python 03_train.py
"""

from ultralytics import YOLO
from pathlib import Path
import torch
import matplotlib.pyplot as plt
from ultralytics import YOLO
from shapely.geometry import Polygon
from shapely.validation import make_valid
import numpy as np
import shutil
# ── CONFIG ───────────────────────────────────────────────────────────────────
DATASET_YAML = "dataset/yolo_dataset/dataset.yaml"
MODEL_SIZE   = "yolov8m-obb"   # m is a good balance — bump to 'l' if mAP plateaus

EPOCHS       = 150             # more room than before; early stopping handles the rest
IMG_SIZE     = 1024            # match your tile size — was 512 before, bigger lets
                               # the model see plot structure more clearly

# RTX 5070 Ti has 16GB VRAM — batch 16 at imgsz=1024 should sit around 10-12GB.
# If you get OOM errors drop to 12, if you have headroom try 20.
BATCH        = 16

DEVICE       = 0 if torch.cuda.is_available() else "cpu"

# New path — won't conflict with your previous run
PROJECT      = "runs/obb/crop_plot"
RUN_NAME     = "yolov8m_obb_v2"
# ─────────────────────────────────────────────────────────────────────────────


def train():
    print(f"▶  Using device: {'GPU ' + str(DEVICE) if DEVICE != 'cpu' else 'CPU'}")
    print(f"▶  Loading pretrained {MODEL_SIZE} weights …")

    model = YOLO(f"{MODEL_SIZE}.pt")

    results = model.train(
        data    = DATASET_YAML,
        epochs  = EPOCHS,
        imgsz   = IMG_SIZE,
        batch   = BATCH,
        device  = DEVICE,
        project = PROJECT,
        name    = RUN_NAME,

        # ── Optimiser ────────────────────────────────────────────────────────
        # Slightly lower LR than default — more stable with the larger augmented
        # dataset and gives the cosine decay more room to work with
        optimizer     = "AdamW",
        lr0           = 5e-4,
        lrf           = 0.01,        # final LR = lr0 * lrf via cosine schedule
        weight_decay  = 1e-4,
        warmup_epochs = 5,
        warmup_bias_lr = 0.1,
        hsv_h      = 0.015,
        hsv_s      = 0.7,
        hsv_v      = 0.4,
        translate  = 0.1,        # small positional jitter is fine
        scale      = 0.4,        # random zoom — helps with plots at different
                                 # altitudes / zoom levels
        mosaic     = 0.5,        # stitches 4 tiles together per batch item —
                                 # great for small datasets, teaches context
        copy_paste = 0.1,        # copies plot instances across tiles

        # ── Regularisation ────────────────────────────────────────────────────
        dropout         = 0.1,   # small dropout to reduce overfitting — was 0.0
        label_smoothing = 0.1,   # prevents overconfident predictions

        # ── Early stopping ────────────────────────────────────────────────────
        patience    = 25,        # epochs without val improvement before stopping
                                 # slightly more patient than 20 to survive LR warmdown

        # ── Checkpointing & logging ───────────────────────────────────────────
        save        = True,
        save_period = 10,
        plots       = True,
        verbose     = True,
        degrees=45,      # random rotation up to ±45°
        fliplr=0.5,
        flipud=0.5,

        # ── Performance ───────────────────────────────────────────────────────
        # cache=True loads all images into RAM at the start — trades ~8-16GB RAM
        # for much faster epoch times since there's no disk I/O per batch.
        # If your machine has 32GB+ RAM, leave this on.
        # If you're tight on RAM, change to cache="disk" or False.
        cache   = True,
        workers = 4,             # dataloader threads — 8 is right for your CPU core count
    )

    print(f"\n✅  Training complete.")
    print(f"   Best weights: {Path(PROJECT) / RUN_NAME / 'weights/best.pt'}")
    return results


def evaluate():
    """Run validation with high-precision mAP@0.90 metrics and organize OBB graphs."""
    output_dir = Path("graph_metrics")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Path setup (Ensure PROJECT and RUN_NAME are defined in your script)
    best_weights = Path(PROJECT) / RUN_NAME / "weights/best.pt"
    if not best_weights.exists():
        print(f"⚠ No weights found at {best_weights}.")
        return

    model = YOLO(str(best_weights))
    
    # Run validation
    metrics = model.val(
        data=DATASET_YAML,
        imgsz=IMG_SIZE,
        device=DEVICE,
        plots=True 
    )

    # Access OBB metrics
    m_obb = metrics.obb if hasattr(metrics, 'obb') else metrics.box
    
    # --- FIXED: Accessing the specific IoU threshold ---
    # m_obb.ap is a matrix of shape (number_of_classes, 10)
    # Index 8 corresponds to IoU threshold 0.90
    try:
        # Mean across all classes at the 0.90 threshold
        map90 = m_obb.ap[:, 8].mean() 
    except (IndexError, AttributeError):
        # Fallback if the AP matrix isn't populated as expected
        map90 = 0.0
        print("⚠ Could not calculate mAP@0.90 from the AP matrix.")

    # Calculate Strict Dice based on the 0.90 overlap
    strict_dice = (2 * map90) / (1 + map90) if map90 > 0 else 0

    print("\n── Strict Validation Metrics (OBB) ─────────────────")
    print(f"  mAP@0.50 (Easy)  : {m_obb.map50:.4f}")
    print(f"  mAP@0.50-0.95    : {m_obb.map:.4f}")
    print(f"  mAP@0.90 (STRICT): {map90:.4f}")
    print(f"  Precision        : {m_obb.mp:.4f}")
    print(f"  Recall           : {m_obb.mr:.4f}")
    print(f"  Strict Dice (@90): {strict_dice:.4f}")
    print("────────────────────────────────────────────────────")

    # Move OBB graphs
    yolo_output_path = Path(metrics.save_dir)
    patterns = ["*PR_curve.png", "*F1_curve.png", "*P_curve.png", "*R_curve.png", "confusion_matrix.png"]
    
    print(f"\nMoving OBB graphs to {output_dir}...")
    files_found = 0
    for pattern in patterns:
        for found_file in yolo_output_path.glob(pattern):
            shutil.copy(found_file, output_dir / found_file.name)
            print(f"  ✓ Copied: {found_file.name}")
            files_found += 1

    print(f"\nDone! All metrics and {files_found} graphs are in: {output_dir.absolute()}")
    
def export():
    """Export best model to ONNX for deployment."""
    best_weights = Path(PROJECT) / RUN_NAME / "weights/best.pt"
    if not best_weights.exists():
        print(f"⚠  No weights found at {best_weights} — run train() first.")
        return

    model = YOLO(str(best_weights))
    model.export(format="onnx", imgsz=IMG_SIZE, simplify=True)
    print("✅  Exported to ONNX")


if __name__ == "__main__":
    #train()
    evaluate()
    # Uncomment when ready to deploy:
    # export()