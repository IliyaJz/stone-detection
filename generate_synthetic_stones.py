import os
import random
import cv2
import numpy as np
import textwrap

DATASET_ROOT = "synthetic_dataset"
IMG_W, IMG_H = 640, 640

TRAIN_IMAGES = 200   
VAL_IMAGES = 50

def ensure_dirs():
    for split in ["train", "val"]:
        os.makedirs(os.path.join(DATASET_ROOT, "images", split), exist_ok=True)
        os.makedirs(os.path.join(DATASET_ROOT, "labels", split), exist_ok=True)

def write_data_yaml():

    yaml_path = os.path.join(DATASET_ROOT, "data.yaml")
    if os.path.exists(yaml_path):
        return

    content = textwrap.dedent(
        f"""
        path: .
        train: images/train
        val: images/val

        names:
          0: stone
        """
    ).strip()

    with open(yaml_path, "w") as f:
        f.write(content)
    print(f"Created {yaml_path}")

def random_wood_background():
 
    base = np.random.randint(120, 160, (IMG_H, IMG_W), dtype=np.uint8)

    for _ in range(40):
        x0 = random.randint(0, IMG_W)
        y0 = random.randint(0, IMG_H)
        radius = random.randint(50, 200)
        delta = random.randint(-25, 25)
        cv2.circle(base, (x0, y0), radius, int(140 + delta), -1)

    base = cv2.GaussianBlur(base, (101, 101), 0)
    base = cv2.normalize(base, None, 100, 200, cv2.NORM_MINMAX)


    bgr = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    bgr[:, :, 2] = base                      
    bgr[:, :, 1] = (base * 0.65).astype(np.uint8)
    bgr[:, :, 0] = (base * 0.35).astype(np.uint8)

    return bgr

def random_stone_color():

    base = np.array([
        random.randint(150, 220),
        random.randint(150, 220),
        random.randint(150, 220)
    ], dtype=np.uint8)

    jitter = np.random.randint(-30, 30, (3,), dtype=np.int16)
    color = base.astype(np.int16) + jitter
    color = np.clip(color, 80, 230).astype(np.uint8)
    return color

def draw_random_stone(img):

    h, w, _ = img.shape

    stone_w = random.randint(60, 180)
    stone_h = random.randint(60, 180)

    cx = random.randint(stone_w // 2 + 5, w - stone_w // 2 - 5)
    cy = random.randint(stone_h // 2 + 5, h - stone_h // 2 - 5)
    angle = random.randint(0, 180)

    color = random_stone_color()

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (stone_w // 2, stone_h // 2), angle, 0, 360, 255, -1)

    stone_layer = np.full((h, w, 3), color, dtype=np.uint8)

    for _ in range(random.randint(2, 6)):
        x0 = cx + random.randint(-stone_w // 3, stone_w // 3)
        y0 = cy + random.randint(-stone_h // 3, stone_h // 3)
        x1 = cx + random.randint(-stone_w // 3, stone_w // 3)
        y1 = cy + random.randint(-stone_h // 3, stone_h // 3)

        base_b = int(color[0])
        base_g = int(color[1])
        base_r = int(color[2])

        v0 = base_b + random.randint(-20, 20)
        v1 = base_g + random.randint(-20, 20)
        v2 = base_r + random.randint(-20, 20)

        c0 = max(0, min(255, v0))
        c1 = max(0, min(255, v1))
        c2 = max(0, min(255, v2))

        cv2.line(
            stone_layer,
            (x0, y0),
            (x1, y1),
            (c0, c1, c2),
            random.randint(1, 3)
        )

    stone_layer = cv2.GaussianBlur(stone_layer, (21, 21), 0)

    mask_3 = cv2.merge([mask, mask, mask])
    img[:] = np.where(mask_3 == 255, stone_layer, img)

    x1 = cx - stone_w // 2
    y1 = cy - stone_h // 2
    x2 = cx + stone_w // 2
    y2 = cy + stone_h // 2

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w - 1, x2)
    y2 = min(h - 1, y2)

    return x1, y1, x2, y2

def make_image_and_labels(index: int, split: str):
    img = random_wood_background()

    num_stones = random.randint(2, 8)
    bboxes = []

    for _ in range(num_stones):
        bbox = draw_random_stone(img)
        bboxes.append(bbox)

    img_name = f"stone_{index:04d}.jpg"
    img_path = os.path.join(DATASET_ROOT, "images", split, img_name)
    cv2.imwrite(img_path, img)

    label_path = os.path.join(DATASET_ROOT, "labels", split, img_name.replace(".jpg", ".txt"))

    with open(label_path, "w") as f:
        for (x1, y1, x2, y2) in bboxes:
            w = IMG_W
            h = IMG_H
            x_center = ((x1 + x2) / 2.0) / w
            y_center = ((y1 + y2) / 2.0) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            f.write(f"0 {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}\n")

def main():
    ensure_dirs()
    write_data_yaml()

    print("Generating training images...")
    for i in range(TRAIN_IMAGES):
        make_image_and_labels(i, "train")

    print("Generating validation images...")
    for i in range(VAL_IMAGES):
        make_image_and_labels(i, "val")

    print("Synthetic dataset successfully created in:", DATASET_ROOT)


if __name__ == "__main__":
    main()

