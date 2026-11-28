"""
Build the spatial training set (SET2): data/spatial/set2.csv

Two sources:
  1. Synthetic box pairs in a 1 x 1 image, generated until every
     (direction, distance) combination has its quota, so classes are balanced.
  2. Real box pairs: our YOLO detector on COCO128 (data/coco128) and the
     validation photos (data/validation/images). Every pair is used in BOTH
     orders (A, B) and (B, A), so the model sees left and right equally.

Every pair is labeled by the rule in spatial_rules.py.
YOLO results are cached in data/spatial/real_detections.json, so changing a
threshold and re-labeling doesn't re-run detection (use --redetect to force it).

Run from the project root:
    python -m src.feature_extraction.make_spatial_data
"""
import argparse
import json
import random
from itertools import permutations
from pathlib import Path

import pandas as pd

from src.feature_extraction.features import SPATIAL_FEATURES, spatial_features
from src.feature_extraction.spatial_rules import label_pair

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "spatial"
CACHE = OUT_DIR / "real_detections.json"
IMAGE_DIRS = [ROOT / "data" / "coco128" / "images" / "train2017",
              ROOT / "data" / "validation" / "images"]

# quota per (direction, distance). Overlapping boxes always touch, so
# "overlap" is always "near" and gets the full direction quota there.
def quotas(n_per_direction):
    q = {("overlap", "near"): n_per_direction}
    for d in ["left", "right", "above", "below"]:
        q[(d, "near")] = n_per_direction // 2
        q[(d, "far")] = n_per_direction - n_per_direction // 2
    return q


def random_box(rng):
    """Random box inside a 1 x 1 image; log-uniform sizes from tiny to half the image."""
    w = 10 ** rng.uniform(-1.5, -0.3)   # ~0.03 .. 0.5
    h = 10 ** rng.uniform(-1.5, -0.3)
    cx = rng.uniform(w / 2, 1 - w / 2)
    cy = rng.uniform(h / 2, 1 - h / 2)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def nearby_box(rng, box):
    """Random box placed close to `box`, so near and overlap cases are common enough."""
    w = 10 ** rng.uniform(-1.5, -0.3)
    h = 10 ** rng.uniform(-1.5, -0.3)
    x1, y1, x2, y2 = box
    cx = rng.uniform(x1 - w, x2 + w)
    cy = rng.uniform(y1 - h, y2 + h)
    cx = min(max(cx, w / 2), 1 - w / 2)
    cy = min(max(cy, h / 2), 1 - h / 2)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def make_synthetic(n_per_direction, seed):
    rng = random.Random(seed)
    need = quotas(n_per_direction)
    rows = []
    for _ in range(2_000_000):
        if not any(need.values()):
            break
        a = random_box(rng)
        b = nearby_box(rng, a) if rng.random() < 0.5 else random_box(rng)
        f = spatial_features(a, b, 1, 1)
        direction, distance = label_pair(f)
        if need.get((direction, distance), 0) > 0:
            need[(direction, distance)] -= 1
            rows.append({**f, "direction": direction, "distance": distance,
                         "source": "synthetic"})
    missing = {k: v for k, v in need.items() if v}
    if missing:
        print(f"Warning: synthetic quotas not filled: {missing}")
    return rows


def detect_real(redetect):
    """Run the detector on all real images (or load the cache)."""
    if CACHE.exists() and not redetect:
        return json.loads(CACHE.read_text())

    import cv2
    from src.detection.yolo_detector import YOLODetector

    detector = YOLODetector()
    images = []
    paths = [p for d in IMAGE_DIRS if d.exists()
             for p in sorted(d.iterdir()) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    for i, path in enumerate(paths, 1):
        img = cv2.imread(str(path))
        if img is None:
            print(f"Skipped (unreadable): {path.name}")
            continue
        H, W = img.shape[:2]
        dets = detector.detect(img)      # all objects are cached; the cap is applied later
        images.append({"image": str(path.relative_to(ROOT)).replace("\\", "/"),
                       "W": W, "H": H,
                       "objects": [{"label": d["label"], "bbox": list(d["bbox"])} for d in dets]})
        if i % 20 == 0:
            print(f"  detected {i}/{len(paths)} images")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(images, indent=1))
    return images


PRIORITY = {"person": 0, "car": 1, "tree": 2}   # people first, then cars, then trees


def top_objects(objects, max_objects):
    """Keep at most max_objects per image: by class priority, then largest first."""
    def key(o):
        x1, y1, x2, y2 = o["bbox"]
        return PRIORITY.get(o["label"], 99), -(x2 - x1) * (y2 - y1)
    return sorted(objects, key=key)[:max_objects]


def make_real(images, max_objects):
    rows = []
    for img in images:
        objs = top_objects(img["objects"], max_objects)
        for i, j in permutations(range(len(objs)), 2):   # both orders
            a, b = objs[i], objs[j]
            f = spatial_features(a["bbox"], b["bbox"], img["W"], img["H"])
            direction, distance = label_pair(f)
            rows.append({**f, "direction": direction, "distance": distance,
                         "source": img["image"],
                         "objA": a["label"], "objB": b["label"],
                         "boxA": a["bbox"], "boxB": b["bbox"],
                         "W": img["W"], "H": img["H"]})
    return rows


def summarize(df, name):
    print(f"\n{name}: {len(df)} pairs")
    print(pd.crosstab(df["direction"], df["distance"], margins=True).to_string())


def main():
    parser = argparse.ArgumentParser(description="Build data/spatial/set2.csv")
    parser.add_argument("--n-per-direction", type=int, default=400)
    parser.add_argument("--max-objects", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--redetect", action="store_true", help="re-run YOLO instead of using the cache")
    args = parser.parse_args()

    synthetic = pd.DataFrame(make_synthetic(args.n_per_direction, args.seed))
    images = detect_real(args.redetect)
    real = pd.DataFrame(make_real(images, args.max_objects))

    summarize(synthetic, "Synthetic")
    summarize(real, f"Real ({len(images)} images, "
                    f"{sum(len(top_objects(i['objects'], args.max_objects)) for i in images)} objects)")

    df = pd.concat([synthetic, real], ignore_index=True)
    columns = SPATIAL_FEATURES + ["direction", "distance", "source",
                                  "objA", "objB", "boxA", "boxB", "W", "H"]
    df = df.reindex(columns=columns)
    out = OUT_DIR / "set2.csv"
    df.to_csv(out, index=False, float_format="%.5f")
    print(f"\nSaved {out.relative_to(ROOT)} ({len(df)} rows)")


if __name__ == "__main__":
    main()
