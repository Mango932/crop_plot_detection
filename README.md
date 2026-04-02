# Crop Plot Detector — YOLOv8 OBB

Detects rectangular crop plots in aerial/satellite field imagery,
robust to lighting variation, sepia tones, and dark patches.

## Architecture Decision

| Option | Why chosen / rejected |
|--------|----------------------|
| **YOLOv8-OBB** ✅ | Fast, handles slight rotation, transfer learning from COCO, single-stage |
| Mask R-CNN | More complex, overkill for uniform rectangles, slower |
| Classical CV only | Fails on real-world noise and lighting gradients |
| SAM (Segment Anything) | No fine-tuning needed but produces noisy masks; harder to get clean rectangles |

## Files

```
01_prepare_dataset.py   ← Convert masks → YOLO OBB labels + CLAHE preprocessing
02_augment_and_tile.py  ← Sliding window tiling + Albumentations augmentation
03_train.py             ← YOLOv8-OBB training with AdamW
04_inference.py         ← Run detection on new tiles
```

## Quick Start

```bash
pip install ultralytics albumentations opencv-python

# 1. Rename your masks to tile_X_mask.png then:
python 01_prepare_dataset.py

# 2. Generate ~200+ augmented sub-tiles from your 3 raw tiles:
python 02_augment_and_tile.py

# 3. Train (GPU recommended, ~30 min on RTX 3080):
python 03_train.py

# 4. Detect on a new tile:
python 04_inference.py \
  --image new_field.png \
  --weights runs/crop_plot/yolov8m_obb_v1/weights/best.pt
```

## How it handles the lighting problem

1. **CLAHE** (Contrast Limited Adaptive Histogram Equalisation) is applied
   to the Luminance channel before training AND inference. This flattens
   the dark-patch / sepia gradient without blowing out texture.

2. **Training augmentation** includes `RandomBrightnessContrast`,
   `HueSaturationValue`, and `RandomFog` to teach the model that
   lighting variation is irrelevant to the label.

3. **Mosaic augmentation** (built into YOLOv8) stitches 4 random sub-tiles
   together, further preventing overfitting on the 3-tile dataset.

## Expected performance with 3 source tiles

| Metric | Expected range |
|--------|---------------|
| mAP50  | 0.85 – 0.95   |
| mAP50-95 | 0.65 – 0.80 |

> With more tiles (10+) you should exceed 0.90 mAP50-95.

## Scaling up

- Collect more tiles from different weather / lighting conditions
- Use `model.export(format="onnx")` for CPU deployment
- Batch process large orthophoto mosaics by splitting into 512×512 tiles
  with 128 px overlap, then merge detections with weighted-box-fusion (WBF)
