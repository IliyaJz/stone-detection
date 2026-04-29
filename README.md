# 🪨 Stone Counter

> **AI-powered stone detection and counting** — bootstrap on synthetic data, fine-tune on hand-labeled realistic images, run with a slick mobile-ready GUI.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple?logo=ultralytics)
![Kivy](https://img.shields.io/badge/GUI-Kivy-brightgreen?logo=kivy)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-red?logo=opencv)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## 📌 Overview

Stone Counter is an end-to-end computer vision pipeline that:

1. **Generates** a fully synthetic training dataset of stones on wooden backgrounds
2. **Pre-trains** a YOLOv8 object detector on that synthetic data to learn stone shapes and textures
3. **Fine-tunes** the pre-trained model on a hand-labeled realistic dataset (AI-generated images, annotated manually) to close the domain gap
4. **Detects & counts** stones in real images using confidence-based filtering and spatial merging
5. **Displays** results in a dark-themed Kivy desktop/mobile GUI

The two-stage training strategy means you can bootstrap quickly with zero manual labeling, then incrementally improve accuracy by adding real annotated images.

---

## 🗂️ Project Structure

```
stone-counter/
├── generate_synthetic_stones.py   # Synthetic dataset generator
├── stone_ml_infer.py              # Inference engine (YOLO + post-processing)
├── main.py                        # Kivy GUI application
│
├── synthetic_dataset/             # Stage 1 — procedurally generated
│   ├── data.yaml
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
│
├── real_dataset/                  # Stage 2 — AI-generated images, hand-labeled
│   ├── data.yaml
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/                    # YOLO .txt format (normalized xywh per line)
│       ├── train/
│       └── val/
│
├── runs/
│   └── detect/
│       ├── train_synthetic/weights/best.pt   # After stage 1
│       └── train4/weights/best.pt            # After stage 2 fine-tune (used by app)
│
└── output/                        # Annotated output images
```

---

## ⚙️ Methods & Technical Details

### 🖼️ Synthetic Dataset Generation (`generate_synthetic_stones.py`)

Because real annotated stone images are hard to come by, the project generates training data procedurally:

| Step | Method | Details |
|------|--------|---------|
| **Background** | Procedural wood texture | Random Gaussian-blurred circles on a warm-toned base; normalized to `[100, 200]` intensity range |
| **Stone shape** | Random ellipse | Width & height sampled from `[60, 180]px`; random rotation angle `[0°, 180°]` |
| **Stone color** | Gaussian jitter on grey base | Base color `[150–220]` per channel; ±30 per-channel jitter clipped to `[80, 230]` |
| **Surface texture** | Random line strokes | 2–6 short lines per stone with subtle color variation; blurred with a `21×21` Gaussian kernel |
| **Label format** | YOLO `.txt` (normalized xywh) | One `class x_center y_center width height` row per stone |
| **Dataset size** | Configurable | Default: 200 train / 50 val images, 2–8 stones per image |

---

### 📸 Real Dataset (`real_dataset/`)

To close the gap between synthetic ellipses and real-world stones, a second dataset was built using **AI-generated photorealistic stone images** and labeled manually with an online annotation tool.

**Label format** — standard YOLO normalized `xywh`, one object per line:
```
<class_id>  <x_center>  <y_center>  <width>  <height>
0 0.262213 0.494354 0.386008 0.268913
0 0.656569 0.528669 0.398520 0.163861
...
```
All values are normalized to `[0, 1]` relative to image width/height. Class `0` is always `stone`.

Each image in `real_dataset/images/{train,val}/` has a corresponding `.txt` file in `real_dataset/labels/{train,val}/` with the same base filename.

---

### 🏋️ Two-Stage Training Strategy

The model is trained in two sequential stages to get the best of both worlds — large-scale synthetic variety and photorealistic accuracy:

```
Stage 1 — Synthetic Pre-training
  yolov8n.pt (ImageNet weights)
       │
       ▼
  synthetic_dataset/          (200 train / 50 val procedural images)
       │
       ▼
  train_synthetic/weights/best.pt   ← learned basic stone geometry

Stage 2 — Realistic Fine-tuning
  train_synthetic/weights/best.pt
       │
       ▼
  real_dataset/               (hand-labeled AI-generated photos)
       │
       ▼
  train4/weights/best.pt      ← used by the app ✅
```

| Aspect | Stage 1 (Synthetic) | Stage 2 (Fine-tune) |
|--------|---------------------|---------------------|
| **Starting weights** | `yolov8n.pt` (ImageNet) | Stage 1 `best.pt` |
| **Data** | Procedural ellipses on wood | Realistic photos, manual labels |
| **Purpose** | Learn stone shape & size priors | Adapt to real textures & lighting |
| **Risk** | Domain gap to real images | Overfitting if dataset is small |
| **Epochs** | ~50 | ~30–50 (lower LR recommended) |

Using stage 1 weights as the starting point for stage 2 converges faster and generalizes better than training on the small real dataset from scratch.

---

### 🔍 Inference & Post-Processing (`stone_ml_infer.py`)

The `StoneDetector` class wraps YOLOv8 inference with two post-processing passes to suppress duplicate detections:

#### 1. YOLOv8 Object Detection
- Uses `ultralytics.YOLO` to load a trained `.pt` weights file
- Runs `model.predict()` with a configurable confidence threshold (default `0.5`)
- Extracts raw bounding boxes in `[x1, y1, x2, y2, conf]` format

#### 2. `boxes_almost_nested` — Overlap-Based Suppression
```
inter_area / smaller_box_area > frac (default 0.8)
```
Flags pairs of boxes where the smaller box is mostly contained within the larger one — a sign the same stone was double-detected at different scales.

#### 3. `merge_by_center` — Center-Distance Clustering
```
euclidean_distance(center_A, center_B) < center_dist_frac × max(w1, h1, w2, h2)
```
Groups detections whose centers are close relative to their size. Within each cluster, only the **highest-confidence** box is kept. This handles cases where nearby detections share no overlap but still refer to the same physical stone.

**Why not standard NMS?** Standard Non-Maximum Suppression (IoU threshold) works well for tightly overlapping boxes but misses near-duplicate detections that are slightly offset. The center-distance approach is more robust for roughly circular objects like stones.

#### 4. Debug Visualization
When `debug=True`, the detector draws numbered bounding boxes with confidence scores and a total count overlay using OpenCV, and returns the annotated image array.

---

### 🖥️ GUI Application (`main.py`)

Built with **Kivy** for cross-platform (desktop + Android) compatibility:

| Component | Description |
|-----------|-------------|
| `StoneAppLayout` | Root layout; dark `#121212` background; orchestrates model loading, file selection, and detection |
| `GlassPanel` | Semi-transparent dark card (`rgba(0.12, 0.12, 0.12, 0.75)`) with rounded corners for the image preview area |
| `GreenButton` | Custom button with canvas-drawn rounded rectangle; changes to grey when disabled |
| `FileChooserIconView` | Native-style file picker filtered to `.jpg/.jpeg/.png` |
| Detection flow | Runs `StoneDetector.count_stones()` → saves annotated image to `output/` → reloads `Image` widget in-place |

---

## 🚀 Getting Started

### 1. Install dependencies

```bash
pip install ultralytics opencv-python kivy numpy
```

### 2. Generate synthetic training data

```bash
python generate_synthetic_stones.py
# → Creates synthetic_dataset/ with 200 train + 50 val images
```

### 3. Stage 1 — Pre-train on synthetic data

```bash
yolo detect train \
  data=synthetic_dataset/data.yaml \
  model=yolov8n.pt \
  epochs=50 \
  imgsz=640 \
  project=runs/detect \
  name=train_synthetic
# → Saves best weights to runs/detect/train_synthetic/weights/best.pt
```

### 4. Stage 2 — Fine-tune on real dataset

```bash
yolo detect train \
  data=real_dataset/data.yaml \
  model=runs/detect/train_synthetic/weights/best.pt \
  epochs=40 \
  imgsz=640 \
  lr0=0.001 \
  project=runs/detect \
  name=train4
# → Saves best weights to runs/detect/train4/weights/best.pt
```

> 💡 Using a lower learning rate (`lr0=0.001`) for fine-tuning helps preserve the priors learned in stage 1.

### 5. Run inference (CLI)

```bash
python stone_ml_infer.py path/to/image.jpg --conf 0.5 --show
```

### 6. Launch the GUI

```bash
python main.py
```

---

## 🎛️ Configuration

| Parameter | Location | Default | Description |
|-----------|----------|---------|-------------|
| `WEIGHTS_PATH` | `main.py` | `runs/detect/train4/weights/best.pt` | Path to trained YOLO weights |
| `conf` | `stone_ml_infer.py` | `0.5` | Minimum detection confidence |
| `center_dist_frac` | `merge_by_center()` | `0.6` | Merging sensitivity (lower = more aggressive merging) |
| `TRAIN_IMAGES` | `generate_synthetic_stones.py` | `200` | Number of training images to generate |
| `VAL_IMAGES` | `generate_synthetic_stones.py` | `50` | Number of validation images to generate |

---

## 🧪 Limitations & Future Work

- 🔸 Stage 1 background is always wood texture — the model may need more real data to handle highly varied surfaces
- 🔸 Synthetic stones are perfect ellipses — complex irregular shapes benefit most from the fine-tuning stage
- 🔸 Real dataset size is limited by manual labeling effort — more labeled images will directly improve recall
- 💡 Data augmentation (flips, brightness jitter, mosaic) on the real dataset can multiply its effective size
- 💡 The merging logic could be replaced with a learned NMS variant for better generalization
- 💡 Active learning — using model uncertainty to prioritize which new images to label — could make labeling effort more efficient

---

## 📄 License

MIT — see [LICENSE](LICENSE) for details.
