import argparse
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO
from shapely.geometry import Polygon
from shapely.validation import make_valid
import matplotlib.pyplot as plt
import seaborn as sns

# ── CONFIG ─────────────────────────────────────────────
CONF_SWEEP       = np.linspace(0.01, 0.99, 50)
IOU_THRESHOLDS   = [0.5, 0.75, 0.9, 0.95]
OUTPUT_DIR       = Path("graph_metrics")
# ──────────────────────────────────────────────────────

def load_gt_labels(label_path, img_w, img_h):
    polys = []
    cls_ids = []
    if not label_path.exists():
        return polys, cls_ids
    for line in label_path.read_text().strip().splitlines():
        parts = list(map(float, line.split()))
        if len(parts) < 9: continue
        cls_ids.append(int(parts[0]))
        pts = np.array(parts[1:]).reshape(4, 2)
        pts[:, 0] *= img_w
        pts[:, 1] *= img_h
        poly = Polygon(pts)
        if not poly.is_valid: poly = make_valid(poly)
        if poly.area > 0: polys.append(poly)
    return polys, cls_ids


def pred_to_polys(result):
    polys = []
    cls_ids = []
    if result.obb is None: return polys, cls_ids
    for box in result.obb:
        cls_ids.append(int(box.cls[0]))
        pts = box.xyxyxyxy.cpu().numpy().reshape(4, 2)
        poly = Polygon(pts)
        if not poly.is_valid: poly = make_valid(poly)
        if poly.area > 0: polys.append(poly)
    return polys, cls_ids


def polygon_iou(a, b):
    try:
        return a.intersection(b).area / a.union(b).area
    except:
        return 0.0


def match_predictions(gt_polys, pred_polys, gt_cls, pred_cls, thresh):
    if not gt_polys: return [], list(range(len(pred_polys))), []
    if not pred_polys: return [], [], list(range(len(gt_polys)))

    iou_mat = np.zeros((len(pred_polys), len(gt_polys)))
    for i, p in enumerate(pred_polys):
        for j, g in enumerate(gt_polys):
            iou_mat[i, j] = polygon_iou(p, g)

    matched_pairs = []
    unmatched_preds = list(range(len(pred_polys)))
    unmatched_gts = list(range(len(gt_polys)))

    temp_iou = iou_mat.copy()
    while True:
        if temp_iou.size == 0 or temp_iou.max() < thresh:
            break
        p_idx, g_idx = np.unravel_index(temp_iou.argmax(), temp_iou.shape)
        matched_pairs.append((g_idx, p_idx))
        if p_idx in unmatched_preds: unmatched_preds.remove(p_idx)
        if g_idx in unmatched_gts: unmatched_gts.remove(g_idx)
        temp_iou[p_idx, :] = -1
        temp_iou[:, g_idx] = -1

    return matched_pairs, unmatched_preds, unmatched_gts


def evaluate(weights, img_dir, lbl_dir):
    OUTPUT_DIR.mkdir(exist_ok=True)
    model = YOLO(weights)
    img_paths = list(Path(img_dir).glob("*.jpg")) + list(Path(img_dir).glob("*.png"))
    
    class_names = model.names
    num_classes = len(class_names)

    results_data = {t: {"p": [], "r": [], "f1": []} for t in IOU_THRESHOLDS}
    
    # Rows = True, Cols = Predicted (Extra column/row for Background)
    cm = np.zeros((num_classes + 1, num_classes + 1))

    # Safely find the EXACT confidence step closest to 0.5 to trigger the Confusion Matrix
    TARGET_CONF = CONF_SWEEP[np.argmin(np.abs(CONF_SWEEP - 0.5))]

    print(f"🚀 Starting evaluation on {len(img_paths)} images...")
    
    for conf in tqdm(CONF_SWEEP, desc="Confidence Sweep"):
        metrics_per_conf = {t: {"tp": 0, "fp": 0, "fn": 0} for t in IOU_THRESHOLDS}

        for img_path in img_paths:
            img = cv2.imread(str(img_path))
            if img is None: continue
            h, w = img.shape[:2]
            gt_polys, gt_cls = load_gt_labels(Path(lbl_dir) / (img_path.stem + ".txt"), w, h)
            
            result = model.predict(img, conf=conf, verbose=False)[0]
            pred_polys, pred_cls = pred_to_polys(result)

            for t in IOU_THRESHOLDS:
                matches, fps, fns = match_predictions(gt_polys, pred_polys, gt_cls, pred_cls, t)
                
                metrics_per_conf[t]["tp"] += len(matches)
                metrics_per_conf[t]["fp"] += len(fps)
                metrics_per_conf[t]["fn"] += len(fns)

                # Capture Confusion Matrix exactly once per image (at the ~0.5 conf step and 0.5 IoU)
                if t == 0.5 and conf == TARGET_CONF:
                    for g_idx, p_idx in matches:
                        cm[gt_cls[g_idx], pred_cls[p_idx]] += 1
                    for g_idx in fns:
                        cm[gt_cls[g_idx], num_classes] += 1 # FN: True object missed
                    for p_idx in fps:
                        cm[num_classes, pred_cls[p_idx]] += 1 # FP: Background predicted as object

        # Calculate metrics for the current confidence slice
        for t in IOU_THRESHOLDS:
            tp = metrics_per_conf[t]["tp"]
            fp = metrics_per_conf[t]["fp"]
            fn = metrics_per_conf[t]["fn"]
            
            p = tp / (tp + fp + 1e-8)
            r = tp / (tp + fn + 1e-8)
            f1 = 2 * p * r / (p + r + 1e-8)
            
            results_data[t]["p"].append(p)
            results_data[t]["r"].append(r)
            results_data[t]["f1"].append(f1)

    # ── GENERATE GRAPHS ──────────────────────────────────
    def save_plot(title, ylabel, data_key, filename, x_vals=CONF_SWEEP, xlabel="Confidence"):
        plt.figure(figsize=(10, 6))
        for t in IOU_THRESHOLDS:
            plt.plot(x_vals, results_data[t][data_key], label=f"IoU {t}")
        plt.title(title); plt.xlabel(xlabel); plt.ylabel(ylabel)
        plt.ylim(0, 1.05); plt.legend(); plt.grid(True, linestyle='--', alpha=0.7)
        plt.savefig(OUTPUT_DIR / filename); plt.close()

    print("\n📊 Generating Graphs...")
    save_plot("F1 Score vs Confidence", "F1 Score", "f1", "f1_confidence.png")
    save_plot("Precision vs Confidence", "Precision", "p", "precision_confidence.png")
    save_plot("Recall vs Confidence", "Recall", "r", "recall_confidence.png")

    # PR Curve
    plt.figure(figsize=(10, 6))
    for t in IOU_THRESHOLDS:
        plt.plot(results_data[t]["r"], results_data[t]["p"], label=f"IoU {t}")
    plt.title("Precision-Recall Curve"); plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.xlim(0, 1); plt.ylim(0, 1.05); plt.legend(); plt.grid(True); 
    plt.savefig(OUTPUT_DIR / "pr_curve_strict.png"); plt.close()

    # ── CONFUSION MATRIX PLOT ────────────────────────────
    plt.figure(figsize=(10, 8))
    # Normalize by row (True Label) to get percentages
    row_sums = cm.sum(axis=1, keepdims=True)
    # Avoid division by zero for empty rows
    row_sums[row_sums == 0] = 1 
    cm_norm = cm / row_sums

    labels = [class_names[i] for i in range(num_classes)] + ["background"]
    
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", 
                xticklabels=labels, yticklabels=labels, vmin=0, vmax=1)
    
    plt.title(f"Normalized Confusion Matrix (IoU=0.5, Conf={TARGET_CONF:.2f})")
    plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png"); plt.close()

    # ── SUMMARY ────────────────────────────────────────
    best_f1_90 = max(results_data[0.9]["f1"])
    print("\n" + "═"*40)
    print("        STRICT EVALUATION RESULTS")
    print("═"*40)
    print(f"  Strict Dice (@0.90 IoU): {best_f1_90:.4f}")
    print(f"  Max Precision (@0.90):   {max(results_data[0.9]['p']):.4f}")
    print(f"  Max Recall (@0.90):      {max(results_data[0.9]['r']):.4f}")
    print("═"*40)
    print(f"All graphs saved to: {OUTPUT_DIR.absolute()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--img_dir", required=True)
    parser.add_argument("--lbl_dir", required=True)
    args = parser.parse_args()
    evaluate(args.weights, args.img_dir, args.lbl_dir)