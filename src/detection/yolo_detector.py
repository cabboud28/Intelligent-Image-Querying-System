"""
Object detection with YOLO (ultralytics): person, car and tree.

Hybrid setup, because no single small model does all three well:
  - "yolov8n.pt"       COCO weights: strong on person and car, but has NO tree class.
  - "yolov8n-oiv7.pt"  Open Images V7 weights: has a Tree class, but splits people
                       into Man/Woman/Person with low confidence.
So the COCO model finds people and cars, and the Open Images model is used
only for trees, with its own (lower) confidence threshold.

Every detection gets a lowercase project label in "label" ("person", "car", "tree").

Usage:
    from src.detection.yolo_detector import YOLODetector, draw_detections
    detector = YOLODetector()
    detections = detector.detect(img_bgr)   # or detector.detect("path/to/image.jpg")
"""
import cv2

from ultralytics import YOLO

# project label -> model class names that map to it (lowercased)
MAIN_CLASSES = {"person": "person", "car": "car"}
TREE_CLASSES = {"tree": "tree", "palm tree": "tree"}  # Open Images has a separate Palm tree class

# Duplicate removal (cars and trees only, never people, so hugging people stay
# two boxes): a box is a fragment of a bigger box with the same label when at
# least CONTAIN_RATIO of its area lies inside it AND it is at least HEIGHT_RATIO
# as tall. The height test keeps a real car parked behind another one: its box
# is inside the front car's box, but much shorter.
DEDUP_LABELS = {"car", "tree"}

# detect_people(): settings for pairs of interacting people (see its docstring)
PAIR_PERSON_CONF = 0.25
PAIR_NMS_IOU = 0.9
CONTAIN_RATIO = 0.85
HEIGHT_RATIO = 0.7

COLORS = {  # BGR
    "person": (0, 200, 0),
    "car": (255, 120, 0),
    "tree": (0, 140, 255),
}


class YOLODetector:
    def __init__(self, model_name="yolov8n.pt", tree_model_name="yolov8n-oiv7.pt",
                 conf=0.4, tree_conf=0.03, use_plant_as_tree=False):
        """
        model_name        : weights for person and car (downloaded on first use)
        tree_model_name   : weights for tree; None disables tree detection
        conf              : minimum confidence for person / car
        tree_conf         : minimum confidence for tree (tune it on photos with
                            clearly visible trees and document the final value;
                            Open Images scores "Tree" low (0.03-0.29 on the test
                            photos), "Palm tree" higher (0.40-0.55); photos with no
                            trees peaked at 0.017, below the threshold)
        use_plant_as_tree : without a tree model, treat COCO "potted plant" as a
                            stand-in for tree (document as a limitation if used)
        """
        self.model = YOLO(model_name)
        self.conf = conf
        self.name_to_label = dict(MAIN_CLASSES)
        if use_plant_as_tree:
            self.name_to_label["potted plant"] = "tree"

        self.tree_model = YOLO(tree_model_name) if tree_model_name else None
        self.tree_conf = tree_conf

    @staticmethod
    def _run(model, image, conf, name_to_label):
        detections = []
        for result in model(image, conf=conf, verbose=False):
            for box in result.boxes:
                class_name = model.names[int(box.cls[0])]
                label = name_to_label.get(class_name.lower())
                if label is None:
                    continue  # not one of the classes this model is used for
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detections.append({
                    "label": label,
                    "class_name": class_name,
                    "confidence": float(box.conf[0]),
                    "bbox": (x1, y1, x2, y2),
                })
        return detections

    def detect(self, image):
        """
        image: BGR numpy array (cv2.imread) or an image path.

        Returns a list of dicts, one per kept detection:
            {"label": "person" | "car" | "tree",
             "class_name": the model's own class name,
             "confidence": float,
             "bbox": (x1, y1, x2, y2) in pixels}
        """
        if isinstance(image, str):
            path = image
            image = cv2.imread(path)
            if image is None:
                raise ValueError(f"Could not load image: {path}")

        detections = self._run(self.model, image, self.conf, self.name_to_label)
        if self.tree_model is not None:
            detections += self._run(self.tree_model, image, self.tree_conf, TREE_CLASSES)
        return remove_fragments(detections)

    def detect_people(self, image, conf=PAIR_PERSON_CONF, nms_iou=PAIR_NMS_IOU):
        """
        People only, with settings for INTERACTING people (used by the semantic
        model, in training and at prediction time). Two hugging people have
        boxes that overlap a lot, and YOLO's duplicate removal (NMS, IoU 0.7)
        then drops one of them; the person behind is also partly hidden, so
        scores lower. On HII hug photos where detect() found 1 person,
        conf 0.25 + NMS IoU 0.9 found both people in 41 of 82.
        """
        if isinstance(image, str):
            image = cv2.imread(image)
        people = []
        for result in self.model(image, conf=conf, iou=nms_iou, classes=[0], verbose=False):
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                people.append({"label": "person", "class_name": "person",
                               "confidence": float(box.conf[0]), "bbox": (x1, y1, x2, y2)})
        return people


def _area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def remove_fragments(detections):
    """Drop car/tree boxes that are fragments of a bigger box with the same label."""
    kept = []
    # biggest boxes first, so each box is only compared with bigger ones
    for det in sorted(detections, key=lambda d: _area(d["bbox"]), reverse=True):
        if det["label"] in DEDUP_LABELS and _area(det["bbox"]) > 0:
            x1, y1, x2, y2 = det["bbox"]
            is_fragment = False
            for big in kept:
                if big["label"] != det["label"]:
                    continue
                bx1, by1, bx2, by2 = big["bbox"]
                inter = _area((max(x1, bx1), max(y1, by1), min(x2, bx2), min(y2, by2)))
                contained = inter / _area(det["bbox"])
                height_ratio = (y2 - y1) / max(1, by2 - by1)
                if contained >= CONTAIN_RATIO and height_ratio >= HEIGHT_RATIO:
                    is_fragment = True
                    break
            if is_fragment:
                continue
        kept.append(det)
    return kept


def draw_detections(image, detections):
    """Draw boxes with numbered labels (e.g. 'person 1 0.87') onto image (in place)."""
    counts = {}
    for det in detections:
        label = det["label"]
        counts[label] = counts.get(label, 0) + 1
        x1, y1, x2, y2 = det["bbox"]
        color = COLORS.get(label, (0, 255, 0))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {counts[label]} {det['confidence']:.2f}"
        cv2.putText(image, text, (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return image


if __name__ == "__main__":
    # Test: python -m src.detection.yolo_detector <image_path> [--tree-conf 0.03]
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Detect person / car / tree in one image.")
    parser.add_argument("image")
    parser.add_argument("--model", default="yolov8n.pt", help="weights for person and car")
    parser.add_argument("--tree-model", default="yolov8n-oiv7.pt",
                        help="weights for tree ('none' to disable)")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--tree-conf", type=float, default=0.03)
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Cannot read image: {args.image}")

    tree_model = None if args.tree_model.lower() == "none" else args.tree_model
    detector = YOLODetector(args.model, tree_model, conf=args.conf, tree_conf=args.tree_conf)
    dets = detector.detect(img)

    print(f"{len(dets)} detection(s):")
    for d in dets:
        print(f"  {d['label']:7s} ({d['class_name']}) conf={d['confidence']:.2f} bbox={d['bbox']}")

    out = Path("outputs") / f"detect_{Path(args.image).stem}.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), draw_detections(img, dets))
    print(f"Saved {out}")
