"""
Step 3 of the brief: apply both trained models to a new image.

    python -m src.classification.validate "data/validation/images/test 4.jpg" [more images...]

For one image:
  1. detect persons, cars and trees (Phase 0 detector); at most MAX_OBJECTS (25)
     are kept (person > car > tree, then the largest)
  2. objects are named per label from left to right: person 1, person 2, car 1, ...
  3. spatial relation for EVERY pair of objects (Phase 1 model): A = the left
     object (smaller x-center), B = the right one -> (direction, distance)
  4. semantic relation for every pair of PERSONS (Phase 2 model):
       - body_dist > FAR_BODY_DIST (more than 2 body heights apart) -> no_interaction,
         without running the model
       - no usable skeletons (MediaPipe, then the YOLO-pose fallback) -> unknown
       - model confidence below MIN_CONFIDENCE (50%) -> unknown
  5. prints a table  A | B | Type | Relation  (by default only relations with a
     person and near pairs; --all prints every one) and saves an annotated image in
     outputs/validation/ (numbered boxes; grey lines for near pairs involving a
     person; magenta lines with the label for interactions)

analyze_image() returns the same results as a dict, reused in Phase 4 (database).
"""
import argparse
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import cv2

from src.feature_extraction.features import box_center, iou

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "validation"
MAX_OBJECTS = 25            # 10 dropped most trees in tree-rich photos (test 6: 21 trees detected)
FAR_BODY_DIST = 2.0         # person centers more than 2 average heights apart
YOLO_POSE_MATCH_IOU = 0.5   # a YOLO-pose skeleton belongs to a person box if their boxes overlap this much
MIN_CONFIDENCE = 0.5        # below this the semantic model is guessing -> "unknown" (not stored as a fact)
PRIORITY = {"person": 0, "car": 1, "tree": 2}
COLORS = {"person": (0, 200, 0), "car": (255, 120, 0), "tree": (0, 140, 255)}   # BGR
SEMANTIC_COLOR = (255, 0, 255)


# --------------------------------------------------------------------------
# pure helpers (tested in tests/test_validate.py)
# --------------------------------------------------------------------------
def select_objects(detections, max_objects=MAX_OBJECTS):
    """Keep at most max_objects: person > car > tree, then the largest first."""
    def key(d):
        x1, y1, x2, y2 = d["bbox"]
        return PRIORITY.get(d["label"], 99), -(x2 - x1) * (y2 - y1)
    return sorted(detections, key=key)[:max_objects]


def name_objects(detections):
    """[{name, label, bbox, confidence}] with names numbered per label from left to right."""
    out, counts = [], {}
    for d in sorted(detections, key=lambda d: (d["label"], box_center(d["bbox"])[0])):
        counts[d["label"]] = counts.get(d["label"], 0) + 1
        out.append({"name": f"{d['label']} {counts[d['label']]}", "label": d["label"],
                    "bbox": tuple(int(v) for v in d["bbox"]), "confidence": d.get("confidence")})
    return sorted(out, key=lambda o: (PRIORITY.get(o["label"], 99), int(o["name"].split()[-1])))


def left_right(a, b):
    """(A, B) with A the object whose center is further left."""
    return (a, b) if box_center(a["bbox"])[0] <= box_center(b["bbox"])[0] else (b, a)


def body_distance(box_a, box_b):
    """Center distance divided by the average box height (as body_dist in training)."""
    (ax, ay), (bx, by) = box_center(box_a), box_center(box_b)
    avg_h = ((box_a[3] - box_a[1]) + (box_b[3] - box_b[1])) / 2
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 / avg_h if avg_h > 0 else float("inf")


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _detector():
    from src.detection.yolo_detector import YOLODetector
    return YOLODetector()


class _Poses:
    """Skeletons for the person boxes of one image, computed once and reused."""

    def __init__(self, img):
        self.img, self.cache, self._yolo = img, {}, None

    def mediapipe(self, box):
        from src.pose_estimation.pose import estimate_pose
        if box not in self.cache:
            self.cache[box] = estimate_pose(self.img, box)
        return self.cache[box]

    def yolo(self, box):
        """YOLO-pose skeleton whose box best matches this person box, or None."""
        from src.pose_estimation.pose import yolo_pose_people
        if self._yolo is None:
            self._yolo = yolo_pose_people(self.img)
        best = max(self._yolo, key=lambda p: iou(p[0], box), default=None)
        return best[1] if best and iou(best[0], box) >= YOLO_POSE_MATCH_IOU else None


def semantic_pair(poses, a, b):
    """Semantic relation of two persons: (relation, confidence, pose_source)."""
    from src.classification.semantic_model import predict_semantic
    from src.feature_extraction.extract_semantic import same_person

    if body_distance(a["bbox"], b["bbox"]) > FAR_BODY_DIST:
        return "no_interaction", None, "rule: far apart"
    for source, get in (("mediapipe", poses.mediapipe), ("yolo_pose", poses.yolo)):
        kp_a, kp_b = get(a["bbox"]), get(b["bbox"])
        if kp_a is not None and kp_b is not None and not same_person(kp_a, kp_b, a["bbox"], b["bbox"]):
            label, conf, _ = predict_semantic(kp_a, a["bbox"], kp_b, b["bbox"])
            if conf is not None and conf < MIN_CONFIDENCE:
                return "unknown", conf, f"{source}, low confidence: {label} {conf:.0%}"
            return label, conf, source
    return "unknown", None, "no usable skeletons"


def analyze_image(image, max_objects=MAX_OBJECTS):
    """
    Returns {"image", "W", "H", "objects": [...], "relations": [...]}.
    Each relation: {"a", "b", "type": "spatial"|"semantic", "relation",
                    "distance" (spatial) or "confidence"/"pose_source" (semantic)}.
    Spatial relations describe A relative to B, A being the left object.
    """
    from src.classification.spatial_model import predict_spatial

    img = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image
    if img is None:
        raise ValueError(f"Cannot read image: {image}")
    H, W = img.shape[:2]
    objects = name_objects(select_objects(_detector().detect(img), max_objects))

    relations = []
    for o1, o2 in combinations(objects, 2):
        a, b = left_right(o1, o2)
        direction, distance = predict_spatial(a["bbox"], b["bbox"], W, H)
        relations.append({"a": a["name"], "b": b["name"], "type": "spatial",
                          "relation": direction, "distance": distance})

    poses = _Poses(img)
    persons = [o for o in objects if o["label"] == "person"]
    for o1, o2 in combinations(persons, 2):
        a, b = left_right(o1, o2)
        relation, conf, source = semantic_pair(poses, a, b)
        relations.append({"a": a["name"], "b": b["name"], "type": "semantic",
                          "relation": relation, "confidence": conf, "pose_source": source})

    return {"image": str(image) if isinstance(image, (str, Path)) else None,
            "W": W, "H": H, "objects": objects, "relations": relations}


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
def describe(r):
    if r["type"] == "spatial":
        return f"{r['relation']}, {r['distance']}"
    conf = f" ({r['confidence']:.0%})" if r.get("confidence") is not None else ""
    note = f"  [{r['pose_source']}]" if r["pose_source"] not in ("mediapipe",) else ""
    return f"{r['relation']}{conf}{note}"


def is_main(r, labels):
    """Relations worth printing by default: anything with a person, or a near pair."""
    return (r["type"] == "semantic" or "person" in (labels[r["a"]], labels[r["b"]])
            or r.get("distance") == "near")


def print_table(result, show_all=False):
    labels = {o["name"]: o["label"] for o in result["objects"]}
    shown = [r for r in result["relations"] if show_all or is_main(r, labels)]
    rows = [(r["a"], r["b"], r["type"], describe(r)) for r in shown]
    header = ("A", "B", "Type", "Relation")
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)] if rows else [len(h) for h in header]
    line = " | ".join(h.ljust(w) for h, w in zip(header, widths))
    print(line)
    print("-" * len(line))
    for row in rows:
        print(" | ".join(str(x).ljust(w) for x, w in zip(row, widths)))
    hidden = len(result["relations"]) - len(shown)
    if hidden:
        print(f"(+ {hidden} far object-object relations without a person; --all to print them)")


def draw(img, result):
    img = img.copy()
    t = max(2, img.shape[1] // 400)
    scale = max(0.5, img.shape[1] / 1600)
    boxes = {o["name"]: o for o in result["objects"]}
    center = lambda name: tuple(int(v) for v in box_center(boxes[name]["bbox"]))

    for r in result["relations"]:   # lines first, boxes on top; only near pairs with a person
        if (r["type"] == "spatial" and r["distance"] == "near"
                and "person" in (boxes[r["a"]]["label"], boxes[r["b"]]["label"])):
            cv2.line(img, center(r["a"]), center(r["b"]), (200, 200, 200), max(1, t // 2))
    for r in result["relations"]:
        if r["type"] == "semantic" and r["relation"] not in ("no_interaction", "unknown"):
            (ax, ay), (bx, by) = center(r["a"]), center(r["b"])
            cv2.line(img, (ax, ay), (bx, by), SEMANTIC_COLOR, t + 1)
            mid = ((ax + bx) // 2, (ay + by) // 2)
            cv2.putText(img, r["relation"], mid, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8, (0, 0, 0), t + 2)
            cv2.putText(img, r["relation"], mid, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8, SEMANTIC_COLOR, t)
    for o in result["objects"]:
        x1, y1, x2, y2 = o["bbox"]
        color = COLORS.get(o["label"], (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
        cv2.putText(img, o["name"], (x1 + 3, max(18, y1 + int(22 * scale))), cv2.FONT_HERSHEY_SIMPLEX,
                    scale * 0.7, (0, 0, 0), t + 2)
        cv2.putText(img, o["name"], (x1 + 3, max(18, y1 + int(22 * scale))), cv2.FONT_HERSHEY_SIMPLEX,
                    scale * 0.7, color, t)
    return img


def main():
    parser = argparse.ArgumentParser(description="Spatial + semantic relations of one or more images")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--max-objects", type=int, default=MAX_OBJECTS)
    parser.add_argument("--all", action="store_true", help="print every relation, also far object-object pairs")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in args.images:
        img = cv2.imread(path)
        if img is None:
            print(f"\n{path}: cannot read image")
            continue
        result = analyze_image(img, args.max_objects)
        result["image"] = path
        n_sem = sum(r["type"] == "semantic" for r in result["relations"])
        print(f"\n{Path(path).name}: {len(result['objects'])} objects "
              f"({', '.join(o['name'] for o in result['objects'])}), "
              f"{len(result['relations']) - n_sem} spatial + {n_sem} semantic relations")
        print_table(result, args.all)
        out = OUT_DIR / f"{Path(path).stem}.jpg"
        cv2.imwrite(str(out), draw(img, result))
        print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
