"""
Use the trained spatial model (models/spatial.pkl).

    from src.classification.spatial_model import predict_spatial
    direction, distance = predict_spatial(boxA, boxB, W, H)
    # e.g. ("left", "near")  ->  A is left of B, and they are near

Boxes are (x1, y1, x2, y2) in pixels, W and H the image size.
The relation of B to A is the inverse: inverse(direction), same distance
(see spatial_relations), so both directions of a pair always agree.

Quick test from the project root:
    python -m src.classification.spatial_model
"""
from functools import lru_cache
from pathlib import Path

import joblib

from src.feature_extraction.features import feature_vector, spatial_features
from src.feature_extraction.spatial_rules import inverse

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "spatial.pkl"


@lru_cache(maxsize=1)
def _load():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found; run: python -m src.classification.train_spatial")
    return joblib.load(MODEL_PATH)


def predict_spatial(box_a, box_b, W, H):
    """(direction, distance) of A relative to B."""
    f = spatial_features(box_a, box_b, W, H)
    direction, distance = _load()["model"].predict([feature_vector(f)])[0]
    return str(direction), str(distance)


def spatial_relations(box_a, box_b, W, H):
    """Both orders from ONE prediction: {'A->B': (dir, dist), 'B->A': (inverse dir, dist)}."""
    direction, distance = predict_spatial(box_a, box_b, W, H)
    return {"A->B": (direction, distance), "B->A": (inverse(direction), distance)}


if __name__ == "__main__":
    # the brief's example: A center (150, 200), B center (350, 250) in a 640 x 480 image
    print("brief example :", predict_spatial((100, 100, 200, 300), (300, 150, 400, 350), 640, 480))
    # test 4 photo: person standing in front of a car
    print("person + car  :", spatial_relations((194, 37, 346, 482), (0, 141, 645, 400), 800, 534))
    print("far apart     :", predict_spatial((10, 200, 60, 300), (580, 200, 630, 300), 640, 480))
