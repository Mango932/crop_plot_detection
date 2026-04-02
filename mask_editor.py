"""
Mask Review & Editor — Batch Mode
===================================
Walks through DJI_0010.JPG → DJI_1000.JPG (100 images, step 10),
runs inference on each, lets you paint corrections, then saves
image + mask to dataset/to_label/ ready for prepare_dataset.py.

Usage:
    python mask_editor.py --folder dataset/other_images \
                          --weights runs/obb/runs/crop_plot/yolov8m_obb_v1/weights/best.pt

Requirements:
    pip install ultralytics opencv-python shapely pillow
"""

import argparse
import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageTk
from ultralytics import YOLO
from shapely.geometry import Polygon
from shapely.ops import unary_union
import threading

# ── CONFIG ───────────────────────────────────────────────────────────────────
TILE_SIZE      = 1024
OVERLAP        = 128
CONF_THRESHOLD = 0.5
IOU_THRESHOLD  = 0.4
MIN_AREA_PX    = 500
OUTPUT_DIR     = Path("dataset/to_label")

START_NUM      = 10
END_NUM        = 1000   # 100 images × step 10
STEP           = 10
# ─────────────────────────────────────────────────────────────────────────────


def build_image_list(folder: Path):
    """Build the ordered list of DJI_0010 → DJI_1000, skipping missing files."""
    paths = []
    for n in range(START_NUM, END_NUM + STEP, STEP):
        p = folder / f"DJI_{n:04d}.JPG"
        if not p.exists():
            # try lowercase extension
            p2 = folder / f"DJI_{n:04d}.jpg"
            if p2.exists():
                p = p2
            else:
                continue
        paths.append(p)
    return paths


# ── Inference helpers ─────────────────────────────────────────────────────────

def preprocess(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L = clahe.apply(L)
    return cv2.cvtColor(cv2.merge([L, a, b]), cv2.COLOR_LAB2BGR)


def tile_image(img):
    h, w = img.shape[:2]
    stride = TILE_SIZE - OVERLAP
    y = 0
    while y < h:
        y_end = min(y + TILE_SIZE, h)
        y_start = y_end - TILE_SIZE
        x = 0
        while x < w:
            x_end = min(x + TILE_SIZE, w)
            x_start = x_end - TILE_SIZE
            yield img[y_start:y_end, x_start:x_end], x_start, y_start
            if x_end >= w:
                break
            x = x_start + stride
        if y_end >= h:
            break
        y = y_start + stride


def run_inference(model, proc_img):
    all_polygons = []
    for tile, ox, oy in tile_image(proc_img):
        results = model.predict(source=tile, imgsz=TILE_SIZE,
                                conf=CONF_THRESHOLD, iou=IOU_THRESHOLD,
                                verbose=False)[0]
        if results.obb is None:
            continue
        for box in results.obb:
            pts = box.xyxyxyxy.cpu().numpy().reshape(4, 2)
            pts[:, 0] += ox
            pts[:, 1] += oy
            poly = Polygon(pts)
            if poly.area >= MIN_AREA_PX and poly.is_valid:
                all_polygons.append((poly, float(box.conf.cpu())))
    return all_polygons


def merge_polygons(all_polygons):
    if not all_polygons:
        return []
    merged = unary_union([p for p, _ in all_polygons])
    if merged.geom_type == "Polygon":
        return [merged]
    elif merged.geom_type == "MultiPolygon":
        return [g for g in merged.geoms if g.area >= MIN_AREA_PX]
    return []


def polys_to_mask(polys, h, w):
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in polys:
        pts = np.array(poly.exterior.coords, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask


# ── App ───────────────────────────────────────────────────────────────────────

class MaskEditor:
    def __init__(self, root, folder, weights):
        self.root    = root
        self.folder  = Path(folder)
        self.weights = weights

        self.image_list  = build_image_list(self.folder)
        self.total       = len(self.image_list)
        self.current_idx = 0

        if self.total == 0:
            messagebox.showerror("No images found",
                f"No DJI_XXXX.JPG files found in {folder}")
            root.quit()
            return

        # Per-image state
        self.raw_img       = None
        self.mask          = None
        self.original_mask = None
        self.history       = []
        self.drawing       = False
        self.scale         = 1.0
        self.brush_size    = 20
        self.mode          = "erase"

        # Load model once — reused across all images
        self.status_var = tk.StringVar(value="Loading model …")
        self._build_ui()

        self.model = None
        threading.Thread(target=self._load_model, daemon=True).start()

        

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.root.title("Mask Editor — Batch Labeler")
        self.root.configure(bg="#0f0f0f")

        # ── Top bar ───────────────────────────────────────────────────────────
        top = tk.Frame(self.root, bg="#0f0f0f", pady=8, padx=12)
        top.pack(side=tk.TOP, fill=tk.X)

        tk.Label(top, text="MASK EDITOR", fg="#e8ff5a", bg="#0f0f0f",
                 font=("Courier", 13, "bold")).pack(side=tk.LEFT)

        self.progress_var = tk.StringVar(value="")
        tk.Label(top, textvariable=self.progress_var, fg="#e8ff5a", bg="#0f0f0f",
                 font=("Courier", 11, "bold")).pack(side=tk.LEFT, padx=16)

        self.status_var = tk.StringVar(value="")
        tk.Label(top, textvariable=self.status_var, fg="#888", bg="#0f0f0f",
                 font=("Courier", 10)).pack(side=tk.LEFT, padx=8)

        # ── Canvas ────────────────────────────────────────────────────────────
        canvas_frame = tk.Frame(self.root, bg="#0f0f0f")
        canvas_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=12)

        self.canvas = tk.Canvas(canvas_frame, bg="#1a1a1a",
                                cursor="crosshair",
                                highlightthickness=1,
                                highlightbackground="#333")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self.canvas.bind("<ButtonPress-1>",   self._on_press)
        self.canvas.bind("<B1-Motion>",       self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Configure>",       self._on_resize)

        # ── Bottom toolbar ────────────────────────────────────────────────────
        bar = tk.Frame(self.root, bg="#181818", pady=10, padx=12)
        bar.pack(side=tk.BOTTOM, fill=tk.X)

        # Mode
        mode_frame = tk.LabelFrame(bar, text="BRUSH MODE", fg="#666",
                                   bg="#181818", font=("Courier", 8),
                                   labelanchor="n", bd=1, relief=tk.SOLID)
        mode_frame.pack(side=tk.LEFT, padx=(0, 12))

        self.mode_var = tk.StringVar(value="erase")
        for label, val in [("⬛ ERASE", "erase"), ("⬜ PAINT", "paint")]:
            tk.Radiobutton(mode_frame, text=label, variable=self.mode_var,
                           value=val, command=self._update_mode,
                           bg="#181818", fg="#ccc", selectcolor="#2a2a2a",
                           activebackground="#181818", font=("Courier", 9),
                           indicatoron=0, relief=tk.FLAT, padx=8, pady=4,
                           cursor="hand2").pack(side=tk.LEFT, padx=3)

        # Brush size
        brush_frame = tk.LabelFrame(bar, text="BRUSH SIZE", fg="#666",
                                    bg="#181818", font=("Courier", 8),
                                    labelanchor="n", bd=1, relief=tk.SOLID)
        brush_frame.pack(side=tk.LEFT, padx=(0, 12))

        self.brush_var = tk.IntVar(value=self.brush_size)
        tk.Scale(brush_frame, from_=5, to=120, variable=self.brush_var,
                 orient=tk.HORIZONTAL, bg="#181818", fg="#ccc",
                 troughcolor="#333", highlightthickness=0, length=130,
                 command=lambda v: setattr(self, "brush_size", int(v))
                 ).pack(padx=6, pady=2)

        # Undo / Reset
        for label, cmd in [("↩ UNDO", self._undo), ("⟳ RESET", self._reset_mask)]:
            tk.Button(bar, text=label, command=cmd,
                      bg="#2a2a2a", fg="#ccc", font=("Courier", 9, "bold"),
                      relief=tk.FLAT, padx=10, pady=6, cursor="hand2",
                      activebackground="#3a3a3a").pack(side=tk.LEFT, padx=(0, 6))

        # Separator
        tk.Frame(bar, bg="#333", width=1).pack(side=tk.LEFT, fill=tk.Y,
                                               padx=12, pady=4)

        # Skip
        tk.Button(bar, text="SKIP →", command=self._skip,
                  bg="#2a2a2a", fg="#888", font=("Courier", 9),
                  relief=tk.FLAT, padx=10, pady=6, cursor="hand2",
                  activebackground="#3a3a3a").pack(side=tk.LEFT, padx=(0, 6))

        # Save & Next
        tk.Button(bar, text="✓  SAVE & NEXT →",
                  command=self._save_and_next,
                  bg="#e8ff5a", fg="#0f0f0f",
                  font=("Courier", 10, "bold"),
                  relief=tk.FLAT, padx=16, pady=6, cursor="hand2",
                  activebackground="#d4eb3a").pack(side=tk.LEFT)

        # Saved counter (right side)
        self.saved_var = tk.StringVar(value="saved: 0")
        tk.Label(bar, textvariable=self.saved_var, fg="#5aff8f", bg="#181818",
                 font=("Courier", 10, "bold")).pack(side=tk.RIGHT, padx=8)

        self.saved_count = 0

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_model(self):
        try:
            self.status_var.set("Loading model …")
            self.model = YOLO(self.weights)
            self.status_var.set("Model loaded.")
            self.root.after(0, self._load_current_image)
        except Exception as e:
            self.status_var.set(f"Error loading model: {e}")

    # ── Image cycling ─────────────────────────────────────────────────────────

    def _load_current_image(self):
        if self.current_idx >= self.total:
            self._finish()
            return

        path = self.image_list[self.current_idx]
        self.progress_var.set(
            f"[{self.current_idx + 1}/{self.total}]  {path.name}")
        self.status_var.set("Running inference …")

        # Clear canvas while loading
        self.raw_img = None
        self.mask    = None
        self.history = []
        self.canvas.delete("all")
        self.canvas.create_text(
            self.canvas.winfo_width() // 2,
            self.canvas.winfo_height() // 2,
            text=f"Running inference on {path.name} …",
            fill="#555", font=("Courier", 13))

        threading.Thread(target=self._run_inference,
                         args=(path,), daemon=True).start()

    def _run_inference(self, path):
        try:
            raw = cv2.imread(str(path))
            if raw is None:
                raise FileNotFoundError(f"Cannot read {path}")
            self.raw_img = raw
            ih, iw = raw.shape[:2]

            proc  = preprocess(raw)
            polys = merge_polygons(run_inference(self.model, proc))

            self.mask          = polys_to_mask(polys, ih, iw)
            self.original_mask = self.mask.copy()

            self.status_var.set(
                f"✓ {len(polys)} plots detected — paint corrections then save or skip")
            self.root.after(0, self._refresh_display)

        except Exception as e:
            self.status_var.set(f"Error: {e}")

    def _advance(self):
        """Move to the next image."""
        self.current_idx += 1
        self._load_current_image()

    def _finish(self):
        self.canvas.delete("all")
        self.canvas.create_text(
            self.canvas.winfo_width() // 2,
            self.canvas.winfo_height() // 2,
            text=f"All done!  {self.saved_count} images saved to {OUTPUT_DIR}",
            fill="#e8ff5a", font=("Courier", 14, "bold"))
        self.progress_var.set("COMPLETE")
        self.status_var.set(
            f"Run prepare_dataset.py with SOURCE_DIR = {OUTPUT_DIR}")

    # ── Display ───────────────────────────────────────────────────────────────

    def _composite(self):
        if self.raw_img is None or self.mask is None:
            return None
        ih, iw = self.raw_img.shape[:2]
        cw = max(self.canvas.winfo_width(),  1)
        ch = max(self.canvas.winfo_height(), 1)
        self.scale = min(cw / iw, ch / ih)
        dw, dh = int(iw * self.scale), int(ih * self.scale)

        small_img  = cv2.resize(self.raw_img, (dw, dh), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(self.mask,    (dw, dh), interpolation=cv2.INTER_NEAREST)

        overlay     = small_img.copy()
        mask_bool   = small_mask > 127
        green_layer = np.full_like(overlay, (0, 220, 80))
        overlay[mask_bool] = cv2.addWeighted(
            small_img, 0.6, green_layer, 0.4, 0)[mask_bool]

        contours, _ = cv2.findContours(small_mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 80), 1)

        return Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))

    def _refresh_display(self):
        img = self._composite()
        if img is None:
            return
        self._tk_img = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self._tk_img)

    def _on_resize(self, event):
        self._refresh_display()

    # ── Painting ──────────────────────────────────────────────────────────────

    def _update_mode(self):
        self.mode = self.mode_var.get()

    def _canvas_to_mask(self, cx, cy):
        if self.scale == 0:
            return 0, 0
        return int(cx / self.scale), int(cy / self.scale)

    def _paint(self, cx, cy):
        if self.mask is None:
            return
        mx, my = self._canvas_to_mask(cx, cy)
        r      = max(1, int(self.brush_size / self.scale))
        color  = 255 if self.mode == "paint" else 0
        cv2.circle(self.mask, (mx, my), r, color, -1)
        self._refresh_display()

    def _on_press(self, event):
        if self.mask is None:
            return
        self.history.append(self.mask.copy())
        if len(self.history) > 30:
            self.history.pop(0)
        self.drawing = True
        self._paint(event.x, event.y)

    def _on_drag(self, event):
        if self.drawing:
            self._paint(event.x, event.y)

    def _on_release(self, event):
        self.drawing = False

    def _undo(self):
        if self.history:
            self.mask = self.history.pop()
            self._refresh_display()

    def _reset_mask(self):
        if self.original_mask is not None:
            self.history.append(self.mask.copy())
            self.mask = self.original_mask.copy()
            self._refresh_display()

    # ── Save / Skip ───────────────────────────────────────────────────────────

    def _save_and_next(self):
        if self.mask is None or self.raw_img is None:
            messagebox.showwarning("Not ready", "Inference hasn't finished yet.")
            return

        path = self.image_list[self.current_idx]
        stem = path.stem.lower()   # e.g. dji_0010
        out  = OUTPUT_DIR / stem
        out.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(out / f"{stem}.jpg"),       self.raw_img)
        cv2.imwrite(str(out / f"{stem}_mask.png"),  self.mask)

        self.saved_count += 1
        self.saved_var.set(f"saved: {self.saved_count}")
        self.status_var.set(f"✓ Saved {stem}")

        self._advance()

    def _skip(self):
        path = self.image_list[self.current_idx]
        self.status_var.set(f"Skipped {path.name}")
        self._advance()


# ── Entry ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder",  required=True, help="Folder containing DJI_XXXX.JPG images")
    parser.add_argument("--weights", required=True, help="Path to best.pt")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    parser.add_argument("--iou",  type=float, default=IOU_THRESHOLD)
    args = parser.parse_args()

    root = tk.Tk()
    root.geometry("1280x820")
    root.minsize(900, 600)

    MaskEditor(root, args.folder, args.weights)
    root.mainloop()


if __name__ == "__main__":
    main()