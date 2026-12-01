"""
Tests for the pair logic of the validation step (no models needed).

Run from the project root:
    python -m tests.test_validate
"""
from src.classification.validate import (body_distance, left_right,
                                         name_objects, select_objects)


def det(label, x1, y1, x2, y2):
    return {"label": label, "bbox": (x1, y1, x2, y2), "confidence": 0.9}


def test_select_objects_priority():
    dets = [det("tree", 0, 0, 500, 500)] * 3 + [det("car", 0, 0, 100, 100)] * 3 + \
           [det("person", 0, 0, 10, 20)] * 3
    kept = select_objects(dets, max_objects=5)
    assert [d["label"] for d in kept] == ["person"] * 3 + ["car"] * 2   # people first, small or not


def test_select_objects_largest_first():
    small, big = det("car", 0, 0, 10, 10), det("car", 0, 0, 100, 100)
    assert select_objects([small, big], max_objects=1) == [big]


def test_name_objects_left_to_right():
    objs = name_objects([det("person", 300, 0, 400, 200), det("car", 50, 0, 150, 80),
                         det("person", 10, 0, 100, 200)])
    names = {o["name"]: o["bbox"][0] for o in objs}
    assert names["person 1"] == 10 and names["person 2"] == 300 and names["car 1"] == 50
    assert [o["name"] for o in objs] == ["person 1", "person 2", "car 1"]    # persons listed first


def test_left_right():
    a, b = {"bbox": (300, 0, 400, 100)}, {"bbox": (0, 0, 100, 100)}
    assert left_right(a, b) == (b, a) and left_right(b, a) == (b, a)


def test_body_distance():
    # two 200 px tall people whose centers are 300 px apart -> 1.5 body heights
    assert abs(body_distance((0, 0, 100, 200), (300, 0, 400, 200)) - 1.5) < 1e-9
    assert body_distance((0, 0, 100, 200), (1000, 0, 1100, 200)) > 2.0     # far -> no_interaction rule


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"All {len(tests)} tests passed.")
