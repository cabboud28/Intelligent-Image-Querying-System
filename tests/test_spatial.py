"""
Tests for the spatial features and labeling rule.

Run from the project root:
    python -m tests.test_spatial
"""
import random

from src.feature_extraction.features import (cover, edge_gap, iou,
                                             spatial_features)
from src.feature_extraction.spatial_rules import inverse, label_pair


def close(a, b, tol=1e-6):
    return abs(a - b) < tol


def box_at(cx, cy, w=0.1, h=0.1):
    """Box centered at (cx, cy) in a 1 x 1 image."""
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def test_iou():
    assert close(iou((0, 0, 2, 2), (0, 0, 2, 2)), 1.0)        # identical
    assert close(iou((0, 0, 1, 1), (2, 2, 3, 3)), 0.0)        # separate
    assert close(iou((0, 0, 1, 1), (1, 0, 2, 1)), 0.0)        # touching edges
    assert close(iou((0, 0, 2, 2), (1, 0, 3, 2)), 2 / 6)      # half overlap: 2 / (4 + 4 - 2)


def test_cover():
    assert close(cover((0, 0, 10, 10), (2, 2, 4, 4)), 1.0)    # small box fully inside
    assert close(cover((0, 0, 2, 2), (1, 0, 3, 2)), 0.5)      # half of the smaller box


def test_brief_example():
    # The brief's own example: A center (150, 200), B center (350, 250)
    f = spatial_features((100, 100, 200, 300), (300, 150, 400, 350), W=1, H=1)
    assert close(f["dx"], 200) and close(f["dy"], 50)
    assert (f["Ax"], f["Ay"], f["Bx"], f["By"]) == (150, 200, 350, 250)
    assert label_pair(f)[0] == "left"


def test_normalization():
    # same layout in a 1000 x 500 image -> divided by W and H
    f = spatial_features((100, 100, 200, 300), (300, 150, 400, 350), W=1000, H=500)
    assert close(f["dx"], 0.2) and close(f["dy"], 0.1)
    assert close(f["wA"], 0.1) and close(f["hA"], 0.4)


def test_brief_table():
    # The five rows of the brief's example training set (A center -> B center)
    rows = [
        ((0.20, 0.40), (0.70, 0.45), "left"),
        ((0.70, 0.40), (0.20, 0.45), "right"),
        ((0.40, 0.20), (0.45, 0.70), "above"),
        ((0.40, 0.70), (0.45, 0.20), "below"),
        ((0.40, 0.40), (0.45, 0.45), "overlap"),
    ]
    for a, b, expected in rows:
        f = spatial_features(box_at(*a), box_at(*b), W=1, H=1)
        assert label_pair(f)[0] == expected, (a, b, expected, label_pair(f))


def test_person_in_front_of_car():
    # test 4 photo: person box inside the car box. IoU alone is small, cover is not.
    person, car = (194, 37, 346, 482), (0, 141, 645, 400)
    f = spatial_features(person, car, W=800, H=534)
    assert f["cover"] > 0.5
    assert label_pair(f)[0] == "overlap"


def test_distance():
    touching = spatial_features(box_at(0.3, 0.5), box_at(0.4, 0.5), W=1, H=1)
    assert close(edge_gap(touching), 0.0) and label_pair(touching)[1] == "near"
    apart = spatial_features(box_at(0.1, 0.5), box_at(0.9, 0.5), W=1, H=1)
    assert close(edge_gap(apart), 0.7) and label_pair(apart)[1] == "far"
    # same gap (0.1), different object sizes: near for big objects, far for small ones
    big = spatial_features(box_at(0.25, 0.5, 0.4, 0.4), box_at(0.75, 0.5, 0.4, 0.4), W=1, H=1)
    small = spatial_features(box_at(0.45, 0.5, 0.05, 0.05), box_at(0.6, 0.5, 0.05, 0.05), W=1, H=1)
    assert close(edge_gap(big), 0.1) and close(edge_gap(small), 0.1)
    assert label_pair(big)[1] == "near" and label_pair(small)[1] == "far"


def test_swap_gives_inverse():
    # Swapping A and B must give the inverse direction and the same distance
    rng = random.Random(0)
    for _ in range(2000):
        a = box_at(rng.random(), rng.random(), rng.uniform(0.02, 0.5), rng.uniform(0.02, 0.5))
        b = box_at(rng.random(), rng.random(), rng.uniform(0.02, 0.5), rng.uniform(0.02, 0.5))
        d_ab, n_ab = label_pair(spatial_features(a, b, 1, 1))
        d_ba, n_ba = label_pair(spatial_features(b, a, 1, 1))
        assert d_ba == inverse(d_ab), (a, b, d_ab, d_ba)
        assert n_ab == n_ba


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"All {len(tests)} tests passed.")
