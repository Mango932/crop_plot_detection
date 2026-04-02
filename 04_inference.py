from pathlib import Path
import argparse
import cv2
import numpy as np
import json
from ultralytics import YOLO
from shapely.geometry import Polygon
from shapely.ops import unary_union

CONF_THRESHOLD = 0.5  # 80% confidence

def preprocess(img_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L = clahe.apply(L)
    lab = cv2.merge([L, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def tile_image(img: np.ndarray, tile_size: int = 1024, overlap: int = 128):
    h, w = img.shape[:2]
    step = tile_size - overlap
    for y in range(0, h, step):
        for x in range(0, w, step):
            tile = img[y:y + tile_size, x:x + tile_size]
            yield tile, x, y

def run_inference(image_path: str, weights: str,
                  conf_threshold: float = CONF_THRESHOLD,
                  iou_threshold: float = 0.4):

    model = YOLO(weights)
    raw_img = cv2.imread(image_path)
    if raw_img is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")
    proc_img = preprocess(raw_img)

    # Collect high-confidence boxes
    all_polygons = []
    for tile, offset_x, offset_y in tile_image(proc_img):
        results = model.predict(
            source=tile, imgsz=512,
            conf=conf_threshold, iou=iou_threshold,
            verbose=False
        )[0]

        for box in results.obb:
            conf = float(box.conf.cpu())
            if conf < conf_threshold:
                continue
            pts = box.xyxyxyxy.cpu().numpy().reshape(4, 2)
            pts[:, 0] += offset_x
            pts[:, 1] += offset_y
            all_polygons.append((Polygon(pts), conf))

    # Merge polygons
    if not all_polygons:
        print("⚠  No polygons above threshold detected")
        return []

    merged_polys = unary_union([p for p, c in all_polygons])
    if merged_polys.geom_type == "Polygon":
        merged_polys = [merged_polys]
    elif merged_polys.geom_type == "MultiPolygon":
        merged_polys = list(merged_polys.geoms)
    else:
        merged_polys = []

    # Only keep polygons with max confidence above threshold
    final_polys = []
    final_confs = []
    for poly in merged_polys:
        contributing_conf = [c for p, c in all_polygons if p.intersects(poly)]
        if not contributing_conf:
            continue
        max_conf = max(contributing_conf)
        if max_conf >= conf_threshold:
            final_polys.append(poly)
            final_confs.append(max_conf)

    # Draw final polygons
    annotated = raw_img.copy()
    plot_data = []
    for i, (poly, conf) in enumerate(zip(final_polys, final_confs)):
        pts = np.array(poly.exterior.coords, np.int32)
        cv2.polylines(annotated, [pts], isClosed=True, color=(0, 255, 80), thickness=2)
        cx = int(np.mean(pts[:, 0]))
        cy = int(np.mean(pts[:, 1]))
        cv2.putText(annotated, f"{conf:.2f}", (cx - 15, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 80), 1)
        plot_data.append({
            "id": i,
            "confidence": round(conf, 2),
            "corners_px": pts.tolist()
        })

    # Save results
    stem = Path(image_path).stem
    out_img = f"{stem}_detected.png"
    out_json = f"{stem}_detected.json"
    cv2.imwrite(out_img, annotated)
    Path(out_json).write_text(json.dumps(plot_data, indent=2))

    print(f"✅ Detected {len(plot_data)} merged plots (≥{conf_threshold*100:.0f}% confidence)")
    print(f"Image: {out_img}")
    print(f"JSON : {out_json}")

    return plot_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",   required=True,
                        help="Path to input tile image")
    parser.add_argument("--weights", required=True,
                        help="Path to best.pt checkpoint")
    parser.add_argument("--conf",    type=float, default=CONF_THRESHOLD,
                        help=f"Confidence threshold (default {CONF_THRESHOLD})")
    parser.add_argument("--iou",     type=float, default=CONF_THRESHOLD,
                        help="NMS IoU threshold (default {CONF_THRESHOLD})")
    args = parser.parse_args()

    run_inference(args.image, args.weights, args.conf, args.iou)
