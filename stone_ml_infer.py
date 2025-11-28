import os
import cv2
import numpy as np
from ultralytics import YOLO

def boxes_almost_nested(a, b, frac=0.8):

    ax1, ay1, ax2, ay2, _ = a
    bx1, by1, bx2, by2, _ = b

    xx1 = max(ax1, bx1)
    yy1 = max(ay1, by1)
    xx2 = min(ax2, bx2)
    yy2 = min(ay2, by2)
    iw = max(0, xx2 - xx1)
    ih = max(0, yy2 - yy1)
    inter = iw * ih

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    if area_a <= 0 or area_b <= 0:
        return False

    smaller = min(area_a, area_b)
    return inter / smaller > frac

def merge_by_center(boxes, center_dist_frac=0.6):

    if not boxes:
        return []

    boxes = sorted(boxes, key=lambda b: b[4], reverse=True)
    used = [False] * len(boxes)
    merged = []

    for i, (x1, y1, x2, y2, conf) in enumerate(boxes):
        if used[i]:
            continue

        cluster = [(x1, y1, x2, y2, conf)]
        used[i] = True

        cx1 = (x1 + x2) / 2.0
        cy1 = (y1 + y2) / 2.0
        w1 = x2 - x1
        h1 = y2 - y1

        for j in range(i + 1, len(boxes)):
            if used[j]:
                continue

            bx1, by1, bx2, by2, bconf = boxes[j]
            cx2 = (bx1 + bx2) / 2.0
            cy2 = (by1 + by2) / 2.0
            w2 = bx2 - bx1
            h2 = by2 - by1

            dist = np.hypot(cx1 - cx2, cy1 - cy2)

            char_size = max(w1, h1, w2, h2, 1.0)
            max_dist = center_dist_frac * char_size

            if dist < max_dist:
                cluster.append((bx1, by1, bx2, by2, bconf))
                used[j] = True

        best = max(cluster, key=lambda b: b[4])
        merged.append(best)

    return merged

class StoneDetector:
    def __init__(self, weights_path: str):
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weights file not found: {weights_path}")
        self.model = YOLO(weights_path)

    def count_stones(self, image_path: str, conf: float = 0.5, debug: bool = False):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        results = self.model.predict(source=image_path, conf=conf, verbose=False)
        r = results[0]

        raw_boxes = []
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            score = float(box.conf[0])
            raw_boxes.append((x1, y1, x2, y2, score))

        merged_boxes = merge_by_center(raw_boxes, center_dist_frac=0.6)

        count = len(merged_boxes)

        debug_img = None
        if debug:
            img = r.orig_img.copy()
            for i, (x1, y1, x2, y2, score) in enumerate(merged_boxes):
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                cv2.putText(
                    img,
                    f"{i+1} ({score:.2f})",
                    (int(x1), int(y1) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
            cv2.putText(
                img,
                f"Stones: {count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            debug_img = img

        return count, debug_img

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stone counter with strong merging")
    parser.add_argument("image_path", help="Path to input image")
    parser.add_argument(
        "--weights",
        default="runs/detect/train4/weights/best.pt",  
        help="Path to YOLO weights",
    )
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--show", action="store_true")

    args = parser.parse_args()

    detector = StoneDetector(args.weights)
    count, dbg = detector.count_stones(args.image_path, conf=args.conf, debug=args.show)
    print(f"Detected stones: {count}")

    if args.show and dbg is not None:
        cv2.imshow("Stones detection", dbg)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        base, ext = os.path.splitext(args.image_path)
        out_path = f"{base}_detected{ext}"
        cv2.imwrite(out_path, dbg)
        print(f"Saved debug image to: {out_path}")
