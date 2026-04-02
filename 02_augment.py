import cv2
import numpy as np
import albumentations as A
from pathlib import Path
from tqdm import tqdm
import multiprocessing as mp

# ── CONFIG ───────────────────────────────────────────────────────────────────
INPUT_IMGS  = Path("dataset/yolo_dataset/images/train")
INPUT_LBLS  = Path("dataset/yolo_dataset/labels/train")

OUTPUT_IMGS = Path("dataset/yolo_dataset/images/train")
OUTPUT_LBLS = Path("dataset/yolo_dataset/labels/train")

# Number of random colour augmentations per geometric variant.
# Set to 1 and let YOLO handle colour jitter at training time — much faster.
AUG_PER_TILE = 1

NUM_WORKERS  = max(1, mp.cpu_count() - 1)  # leave one core free
# ─────────────────────────────────────────────────────────────────────────────


def read_obb_labels(label_path: Path):
    labels = []
    if not label_path.exists():
        return []
    for line in label_path.read_text().strip().splitlines():
        parts = list(map(float, line.split()))
        cls   = int(parts[0])
        pts   = np.array(parts[1:]).reshape(4, 2)
        labels.append((cls, pts))
    return labels


def write_obb_labels(label_path: Path, labels):
    lines = []
    for cls, pts in labels:
        coords = " ".join(f"{v:.6f}" for v in pts.flatten())
        lines.append(f"{cls} {coords}")
    label_path.write_text("\n".join(lines))


def rotate_image_and_labels(image, labels, angle):
    if angle == 0:
        return image, labels
    elif angle == 90:
        rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        new_labels = [(cls, np.stack([1.0 - pts[:, 1], pts[:, 0]], axis=1))
                      for cls, pts in labels]
        return rotated, new_labels
    elif angle == 180:
        rotated = cv2.rotate(image, cv2.ROTATE_180)
        new_labels = [(cls, 1.0 - pts) for cls, pts in labels]
        return rotated, new_labels
    elif angle == 270:
        rotated = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        new_labels = [(cls, np.stack([pts[:, 1], 1.0 - pts[:, 0]], axis=1))
                      for cls, pts in labels]
        return rotated, new_labels
    raise ValueError(f"angle must be 0, 90, 180 or 270 — got {angle}")


def flip_image_and_labels(image, labels, horizontal: bool):
    if horizontal:
        flipped    = cv2.flip(image, 1)
        new_labels = [(cls, np.stack([1.0 - pts[:, 0], pts[:, 1]], axis=1))
                      for cls, pts in labels]
    else:
        flipped    = cv2.flip(image, 0)
        new_labels = [(cls, np.stack([pts[:, 0], 1.0 - pts[:, 1]], axis=1))
                      for cls, pts in labels]
    return flipped, new_labels


# Colour-only augmentation — no geometry so labels need no adjustment
color_augment = A.Compose([
    A.RandomBrightnessContrast(brightness_limit=0.3,
                               contrast_limit=0.3, p=0.8),
    A.HueSaturationValue(hue_shift_limit=10,
                         sat_shift_limit=30,
                         val_shift_limit=20, p=0.5),
    A.RandomFog(fog_coef_range=(0.05, 0.2), p=0.3),
    A.GaussNoise((0.01, 0.05), p=0.4),
    A.MotionBlur(blur_limit=3, p=0.2),
    A.CoarseDropout(num_holes_range=(1, 6),
                    hole_height_range=(20, 60),
                    hole_width_range=(20, 80), p=0.3),
])


def process_tile(args):
    """
    Worker function — runs in a subprocess.
    Generates all geometric variants + colour augs for one tile.
    Returns number of samples written.
    """
    img_path, lbl_path, out_imgs, out_lbls, aug_per_tile, tile_index = args

    out_imgs = Path(out_imgs)
    out_lbls = Path(out_lbls)

    labels = read_obb_labels(Path(lbl_path))
    if not labels:
        return 0

    image = cv2.imread(str(img_path))
    if image is None:
        return 0

    angles = [0, 90, 180, 270]
    flips  = [None, "h", "v"]

    written = 0
    variant = 0

    for angle in angles:
        rot_img, rot_lbls = rotate_image_and_labels(image, labels, angle)

        for flip in flips:
            if flip == "h":
                var_img, var_lbls = flip_image_and_labels(rot_img, rot_lbls, horizontal=True)
            elif flip == "v":
                var_img, var_lbls = flip_image_and_labels(rot_img, rot_lbls, horizontal=False)
            else:
                var_img, var_lbls = rot_img, rot_lbls

            for _ in range(aug_per_tile):
                aug_img = color_augment(image=var_img)["image"]

                # Name encodes tile index + variant — no counter race condition
                name = f"aug_{tile_index:05d}_{variant:03d}"
                cv2.imwrite(str(out_imgs / f"{name}.png"), aug_img,
                            [cv2.IMWRITE_PNG_COMPRESSION, 1])  # level 1 = fast write
                write_obb_labels(out_lbls / f"{name}.txt", var_lbls)

                variant += 1
                written += 1

    return written


def run_augmentation():
    image_paths = sorted(INPUT_IMGS.glob("*.png"))
    image_paths = [p for p in image_paths if not p.stem.startswith("aug_")]

    total_variants = 4 * 3 * AUG_PER_TILE
    print(f"\n🔍 Found {len(image_paths)} base training tiles")
    print(f"   Each tile → 4 rotations × 3 flip variants × {AUG_PER_TILE} colour aug(s)")
    print(f"   = {total_variants} samples per tile")
    print(f"   = {len(image_paths) * total_variants} total samples")
    print(f"   Running on {NUM_WORKERS} CPU workers\n")

    OUTPUT_IMGS.mkdir(parents=True, exist_ok=True)
    OUTPUT_LBLS.mkdir(parents=True, exist_ok=True)

    args_list = [
        (
            str(img_path),
            str(INPUT_LBLS / img_path.with_suffix(".txt").name),
            str(OUTPUT_IMGS),
            str(OUTPUT_LBLS),
            AUG_PER_TILE,
            i,
        )
        for i, img_path in enumerate(image_paths)
    ]

    total_written = 0
    with mp.Pool(processes=NUM_WORKERS) as pool:
        for count in tqdm(pool.imap_unordered(process_tile, args_list),
                          total=len(args_list),
                          desc="Augmenting tiles"):
            total_written += count

    print(f"\n✅ Done! Generated {total_written} augmented training samples.")
    print(f"\n💡 Add these to your YOLO training args to get colour jitter for free at train time:")
    print(f"     hsv_h: 0.015  hsv_s: 0.7  hsv_v: 0.4")
    print(f"     fliplr: 0.0   flipud: 0.0  degrees: 0.0  # geometry already handled")


if __name__ == "__main__":
    mp.freeze_support()  # required on Windows
    run_augmentation()