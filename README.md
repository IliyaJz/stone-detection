# 🪨 Stone Detection

A computer vision app that automatically **counts stones in images** using a custom-trained YOLOv8 model. Built with a clean Kivy GUI for mobile-friendly desktop use.

---

## ✨ Features

- 🔍 **Accurate Detection** — Custom YOLOv8 model trained on real + synthetic stone datasets
- 🔢 **Automatic Counting** — Detects and counts each stone with confidence scores
- 🧩 **Duplicate Merging** — Smart center-distance merging removes overlapping predictions
- 🖼️ **Annotated Output** — Saves bounding-box images to `output/`
- 📱 **Kivy GUI** — Clean dark-themed desktop app for easy image selection

---

## 📸 Demo

| 7 Stones Detected | 5 Stones Detected |
|:-----------------:|:-----------------:|
| ![7 stones](screenshots/demo1.jpg) | ![5 stones](screenshots/demo3.jpg) |

| 16 Stones Detected | 17 Stones Detected |
|:------------------:|:------------------:|
| ![16 stones](screenshots/demo2.jpg) | ![17 stones](screenshots/demo4.jpg) |

---

## 🗂️ Project Structure

```
stone-detection/
├── main.py                      # Kivy GUI application
├── stone_ml_infer.py            # YOLO inference + box merging logic
├── generate_synthetic_stones.py # Synthetic training data generator
├── runs/
│   └── detect/
│       └── train4/
│           └── weights/
│               └── best.pt      # Trained model weights
├── output/                      # Annotated detection results
└── screenshots/                 # Demo images for README
```

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install ultralytics opencv-python kivy numpy
```

### Run the GUI App

```bash
python main.py
```

1. Click **Select Image** to choose a photo
2. Click **Count Stones** to run detection
3. The annotated image with bounding boxes and count is displayed instantly

### Run via Command Line

```bash
python stone_ml_infer.py path/to/your/image.jpg --show
```

Options:
| Flag | Default | Description |
|------|---------|-------------|
| `--weights` | `runs/detect/train4/weights/best.pt` | Path to model weights |
| `--conf` | `0.5` | Confidence threshold (0–1) |
| `--show` | off | Display and save annotated image |

---

## 🧠 How It Works

```
Input Image
     │
     ▼
YOLOv8 Inference  ──►  Raw bounding boxes + confidence scores
     │
     ▼
Center-Distance Merging  ──►  Removes duplicate / overlapping boxes
     │
     ▼
Annotated Output  ──►  Count displayed + image saved to output/
```

1. **YOLOv8** runs inference and returns bounding boxes for all detected stone candidates.
2. **`merge_by_center()`** groups boxes whose centers are within 60% of the largest box dimension, keeping only the highest-confidence box per cluster.
3. The final count and annotated image are returned to the GUI or CLI.

---

## 🏋️ Training

The model was trained on a combination of:
- **Real dataset** — Hand-labeled photos of stones
- **Synthetic dataset** — Programmatically generated stone images (`generate_synthetic_stones.py`)

Training was done with YOLOv8 via [Ultralytics](https://github.com/ultralytics/ultralytics).

---

## 📦 Tech Stack

| Component | Library |
|-----------|---------|
| Object Detection | [YOLOv8 (Ultralytics)](https://github.com/ultralytics/ultralytics) |
| Image Processing | OpenCV |
| GUI Framework | Kivy |
| Numerical Computing | NumPy |

---

## 📄 License

MIT License — free to use, modify, and distribute.
