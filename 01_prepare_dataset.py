import cv2
import numpy as np
from pathlib import Path
import random

# ── CONFIG ──────────────────────────────────────────────────────────────────
DATASET_DIR = Path("dataset")

# Original big field image — always tiled first, re-tiled if the mask changes.
# Update these two paths if you rename or move the files.
SOURCE_IMG  = DATASET_DIR / "field.jpg"
SOURCE_MASK = DATASET_DIR / "field_mask.png"

# Additional images reviewed in the mask editor:
#   dataset/to_label/{name}/{name}.jpg
#   dataset/to_label/{name}/{name}_mask.png
TO_LABEL_DIR = DATASET_DIR / "to_label"

# Tiles from all sources land here
TILED_DIR  = DATASET_DIR / "tiled_data"
IMG_DIR    = TILED_DIR / "images"
MASK_DIR   = TILED_DIR / "masks"

OUTPUT_DIR = DATASET_DIR / "yolo_dataset"

VAL_SPLIT         = 0.2
CLASS_ID          = 0
MIN_AREA          = 500
TILE_SIZE         = 1024
OVERLAP           = 128
MIN_MASK_COVERAGE = 0.001
# ────────────────────────────────────────────────────────────────────────────


def find_image_in_folder(folder: Path, stem: str) -> Path | None:
    """Find the source image regardless of extension case."""
    for ext in [".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"]:
        candidate = folder / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def tile_image_and_mask(
    img_path: Path,
    mask_path: Path,
    out_img_dir: Path,
    out_mask_dir: Path,
    prefix: str,
    tile_size: int = TILE_SIZE,
    overlap: int = OVERLAP,
):
    """
    Slice one image+mask pair into overlapping tiles.
    Named {prefix}_tile_1, {prefix}_tile_2 … so nothing ever collides.
    """
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_mask_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"  ⚠ Cannot read image: {img_path} — skipping.")
        return 0

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"  ⚠ Cannot read mask: {mask_path} — skipping.")
        return 0

    ih, iw = img.shape[:2]
    mh, mw = mask.shape[:2]
    if (mh, mw) != (ih, iw):
        print(f"  ⚠ Mask/image size mismatch for {prefix} — resizing mask.")
        mask = cv2.resize(mask, (iw, ih), interpolation=cv2.INTER_NEAREST)

    stride   = tile_size - overlap
    total_px = tile_size * tile_size
    saved    = 0
    skipped  = 0

    y = 0
    while y < ih:
        y_end   = min(y + tile_size, ih)
        y_start = y_end - tile_size
        x = 0
        while x < iw:
            x_end   = min(x + tile_size, iw)
            x_start = x_end - tile_size

            img_tile  = img [y_start:y_end, x_start:x_end]
            mask_tile = mask[y_start:y_end, x_start:x_end]

            if np.count_nonzero(mask_tile > 127) / total_px < MIN_MASK_COVERAGE:
                skipped += 1
            else:
                saved += 1
                name = f"{prefix}_tile_{saved}"
                cv2.imwrite(str(out_img_dir  / f"{name}.png"), img_tile)
                cv2.imwrite(str(out_mask_dir / f"{name}.png"), mask_tile)

            if x_end >= iw:
                break
            x = x_start + stride
        if y_end >= ih:
            break
        y = y_start + stride

    print(f"  ✓ {prefix}: {saved} tiles saved, {skipped} skipped")
    return saved


def tile_field_image():
    """
    Tile the original field.jpg + field_mask.png.
    Automatically re-tiles if field_mask.png has been updated since the
    last run — so you can edit the mask and just re-run the script.
    """
    if not SOURCE_IMG.exists():
        print(f"ℹ  {SOURCE_IMG} not found — skipping original field tiling.")
        return 0
    if not SOURCE_MASK.exists():
        print(f"⚠  {SOURCE_MASK} not found — skipping original field tiling.")
        return 0

    existing = sorted(IMG_DIR.glob("field_tile_*.png"))

    if existing:
        mask_mtime = SOURCE_MASK.stat().st_mtime
        tile_mtime = existing[-1].stat().st_mtime
        if mask_mtime <= tile_mtime:
            print(f"ℹ  field.jpg already tiled ({len(existing)} tiles) — skipping.")
            return len(existing)
        else:
            print(f"⚠  field_mask.png has changed — clearing old tiles and re-tiling …")
            for t in IMG_DIR.glob("field_tile_*.png"):
                t.unlink()
            for t in MASK_DIR.glob("field_tile_*.png"):
                t.unlink()

    print(f"\n── Tiling original field image ──")
    return tile_image_and_mask(SOURCE_IMG, SOURCE_MASK,
                               IMG_DIR, MASK_DIR, prefix="field")


def tile_all_sources():
    """
    Walk every subfolder in to_label/ and tile any that haven't been
    tiled yet. Existing tiles are detected by prefix so re-running is safe.
    """
    if not TO_LABEL_DIR.exists():
        print(f"ℹ  {TO_LABEL_DIR} not found — skipping to_label tiling.")
        return 0

    subfolders = sorted([d for d in TO_LABEL_DIR.iterdir() if d.is_dir()])
    if not subfolders:
        print(f"ℹ  {TO_LABEL_DIR} is empty — skipping.")
        return 0

    print(f"\n── Tiling {len(subfolders)} image(s) from {TO_LABEL_DIR} ──")
    total = 0

    for folder in subfolders:
        stem = folder.name

        existing = list(IMG_DIR.glob(f"{stem}_tile_*.png"))
        if existing:
            print(f"  ↷ {stem}: already tiled ({len(existing)} tiles) — skipping.")
            total += len(existing)
            continue

        img_path  = find_image_in_folder(folder, stem)
        mask_path = folder / f"{stem}_mask.png"

        if img_path is None:
            print(f"  ⚠ No image found in {folder} — skipping.")
            continue
        if not mask_path.exists():
            print(f"  ⚠ No mask found for {stem} — skipping.")
            continue

        total += tile_image_and_mask(img_path, mask_path,
                                     IMG_DIR, MASK_DIR, prefix=stem)
    return total


def mask_to_yolo_obb(mask_path: str, img_w: int, img_h: int) -> list[str]:
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_AREA:
            continue
        rect    = cv2.minAreaRect(cnt)
        box_pts = cv2.boxPoints(rect).astype(np.float32)
        box_pts[:, 0] /= img_w
        box_pts[:, 1] /= img_h
        box_pts = np.clip(box_pts, 0.0, 1.0)
        coords  = " ".join(f"{v:.6f}" for v in box_pts.flatten())
        lines.append(f"{CLASS_ID} {coords}")
    return lines


def preprocess_raw_image(img_path: str) -> np.ndarray:
    img = cv2.imread(img_path)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L = clahe.apply(L)
    return cv2.cvtColor(cv2.merge([L, a, b]), cv2.COLOR_LAB2BGR)


def build_dataset():
    all_tiles = sorted(IMG_DIR.glob("*.png"))

    pairs = []
    for raw in all_tiles:
        mask = MASK_DIR / f"{raw.stem}.png"
        if not mask.exists():
            print(f"⚠ No mask for {raw.name} — skipping.")
            continue
        pairs.append((raw, mask))

    if not pairs:
        print("✖ No tiles found. Make sure tiling ran successfully.")
        return

    print(f"\n── Building dataset from {len(pairs)} total tiles ──")
    sources = {}
    for raw, _ in pairs:
        prefix = raw.stem.rsplit("_tile_", 1)[0]
        sources[prefix] = sources.get(prefix, 0) + 1
    for src, count in sorted(sources.items()):
        print(f"   {src}: {count} tiles")

    random.shuffle(pairs)
    split_idx   = max(1, int(len(pairs) * (1 - VAL_SPLIT)))
    train_pairs = pairs[:split_idx]
    val_pairs   = pairs[split_idx:]
    print(f"\n   Train: {len(train_pairs)}  Val: {len(val_pairs)}\n")

    for split, pair_list in [("train", train_pairs), ("val", val_pairs)]:
        img_out = OUTPUT_DIR / "images" / split
        lbl_out = OUTPUT_DIR / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for raw, mask in pair_list:
            stem      = raw.stem
            processed = preprocess_raw_image(str(raw))
            cv2.imwrite(str(img_out / f"{stem}.png"), processed)

            h, w   = processed.shape[:2]
            labels = mask_to_yolo_obb(str(mask), w, h)
            if not labels:
                print(f"⚠ No contours in {mask.name} — skipping.")
                continue

            (lbl_out / f"{stem}.txt").write_text("\n".join(labels))
            print(f"✓ {stem}: {len(labels)} plots → {split}")

    yaml_content = f"""# Crop Plot Detection — YOLOv8 OBB Dataset
path: {OUTPUT_DIR.resolve()}
train: images/train
val:   images/val

nc: 1
names:
  0: crop_plot
"""
    (OUTPUT_DIR / "dataset.yaml").write_text(yaml_content)
    print(f"\n✅ Dataset built — YAML: {OUTPUT_DIR / 'dataset.yaml'}")


if __name__ == "__main__":
    # Step 1: tile the original field.jpg (re-tiles if mask has changed)
    tile_field_image()

    # Step 2: tile any new images from to_label/
    tile_all_sources()

    # Step 3: build the combined YOLO dataset
    build_dataset()