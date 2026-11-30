"""
Use the trained semantic model (models/semantic.pkl).

    from src.classification.semantic_model import predict_semantic, predict_image
    label, confidence = predict_semantic(kp_a, box_a, kp_b, box_b)
    result = predict_image("photo.jpg")      # finds the pair itself
    # {"label": "hug", "confidence": 0.81, "probabilities": {...},
    #  "box1": ..., "box2": ..., "pose_source": "yolo_pose"}  or None

Keypoints are {name: (x, y, visibility)} as returned by estimate_pose /
yolo_pose_people. The order of the two people doesn't matter (person 1 is
always the left one, as in training).

predict_image uses exactly the training pipeline (find_pair: YOLO + MediaPipe,
YOLO-pose fallback for overlapping people), so features are computed the same
way at prediction time as in training.

Quick test from the project root:
    python -m src.classification.semantic_model "data/validation/images/test 4.jpg"
"""
from functools import lru_cache
from pathlib import Path

import joblib

from src.feature_extraction.features import order_people, semantic_features

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "semantic.pkl"


@lru_cache(maxsize=1)
def _load():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found; run: python -m src.classification.train_semantic")
    return joblib.load(MODEL_PATH)


def predict_semantic(kp_a, box_a, kp_b, box_b):
    """(label, confidence) for one pair of people."""
    bundle = _load()
    f = semantic_features(kp_a, box_a, kp_b, box_b)
    x = [[f[name] for name in bundle["features"]]]
    model = bundle["model"]
    if hasattr(model, "predict_proba"):
        probs = dict(zip(model.classes_, model.predict_proba(x)[0]))
        label = max(probs, key=probs.get)
        return label, float(probs[label]), {k: float(v) for k, v in probs.items()}
    label = model.predict(x)[0]
    return label, None, {}


@lru_cache(maxsize=1)
def _detector():
    from src.detection.yolo_detector import YOLODetector
    return YOLODetector()


def predict_image(image):
    """Find the interacting pair in an image (path or BGR array) and classify it; None if no pair."""
    import cv2

    from src.feature_extraction.extract_semantic import find_pair

    img = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image
    pair, n_people, source = find_pair(_detector(), img)
    if source is None:
        return None
    kp1, box1, kp2, box2 = order_people(*pair)
    label, conf, probs = predict_semantic(kp1, box1, kp2, box2)
    return {"label": label, "confidence": conf, "probabilities": probs,
            "box1": tuple(box1), "box2": tuple(box2), "pose_source": source, "n_people": n_people}


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:] or ["data/validation/images/test 4.jpg"]:
        r = predict_image(path)
        if r is None:
            print(f"{Path(path).name}: no pair of people found")
        else:
            top = sorted(r["probabilities"].items(), key=lambda kv: -kv[1])[:3]
            print(f"{Path(path).name}: {r['label']} ({r['confidence']:.0%})  "
                  f"[{', '.join(f'{k} {v:.0%}' for k, v in top)}]  via {r['pose_source']}")
