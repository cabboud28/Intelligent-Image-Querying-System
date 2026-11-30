"""
Tests for the semantic (pose) features.

Run from the project root:
    python -m tests.test_semantic
"""
import random

from src.feature_extraction.features import (SEMANTIC_FEATURES, joint_angle,
                                             mirror_semantic, semantic_features)


def close(a, b, tol=1e-6):
    return abs(a - b) < tol


def person(cx, wrist_l, wrist_r, top=100, height=400):
    """
    Simple stick person facing the camera, box center x = cx.
    Their own LEFT side is on the image's RIGHT (facing the camera).
    wrist_l / wrist_r: (x, y) of each wrist; elbows sit halfway to the shoulder.
    """
    sy = top + 0.2 * height
    ls, rs = (cx + 40, sy), (cx - 40, sy)
    kp = {"nose": (cx, top + 0.08 * height, 1.0),
          "l_shoulder": (*ls, 1.0), "r_shoulder": (*rs, 1.0),
          "l_wrist": (*wrist_l, 1.0), "r_wrist": (*wrist_r, 1.0),
          "l_elbow": ((ls[0] + wrist_l[0]) / 2, (ls[1] + wrist_l[1]) / 2, 1.0),
          "r_elbow": ((rs[0] + wrist_r[0]) / 2, (rs[1] + wrist_r[1]) / 2, 1.0),
          "l_hip": (cx + 30, top + 0.55 * height, 1.0),
          "r_hip": (cx - 30, top + 0.55 * height, 1.0)}
    box = (cx - 80, top, cx + 80, top + height)
    return kp, box


def handshake_scene():
    # left person reaches right, right person reaches left; hands meet below the shoulders
    p1 = person(200, wrist_l=(300, 300), wrist_r=(150, 330))
    p2 = person(420, wrist_l=(470, 330), wrist_r=(320, 300))
    return p1, p2


def test_joint_angle():
    assert close(joint_angle((0, 0), (1, 0), (2, 0)), 180)    # straight arm
    assert close(joint_angle((0, 0), (1, 0), (1, 1)), 90)     # right angle
    assert joint_angle((0, 0), (1, 0), (0, 0.01)) < 1         # fully folded


def test_order_does_not_matter():
    (k1, b1), (k2, b2) = handshake_scene()
    assert semantic_features(k1, b1, k2, b2) == semantic_features(k2, b2, k1, b1)


def test_scale_invariance():
    (k1, b1), (k2, b2) = handshake_scene()
    f = semantic_features(k1, b1, k2, b2)

    def scale(kp, box, s):
        return ({n: (x * s, y * s, v) for n, (x, y, v) in kp.items()}, tuple(c * s for c in box))
    g = semantic_features(*scale(k1, b1, 3), *scale(k2, b2, 3))
    for name in SEMANTIC_FEATURES:
        assert close(f[name], g[name], 1e-9), name


def test_handshake_values():
    (k1, b1), (k2, b2) = handshake_scene()
    f = semantic_features(k1, b1, k2, b2)
    assert close(f["wrist_dist"], 20 / 400)          # wrists (300,300) and (320,300)
    assert close(f["body_dist"], 220 / 400)
    assert f["box_iou"] == 0                         # boxes 120-280 and 340-500
    assert close(f["wrist_height"], 120 / 400)       # wrists y 300, shoulders y 180: below


def test_high_five_is_above_shoulders():
    p1 = person(200, wrist_l=(300, 40), wrist_r=(150, 330))
    p2 = person(420, wrist_l=(470, 330), wrist_r=(320, 40))
    f = semantic_features(*p1, *p2)
    assert f["wrist_height"] < 0


def test_mirror_matches_flipped_image():
    # Flip the image: x -> W - x, and each person's own left/right labels swap
    # (what MediaPipe would report on the flipped photo).
    rng = random.Random(0)
    W = 800
    for _ in range(200):
        p1 = person(rng.uniform(150, 350), (rng.uniform(0, W), rng.uniform(0, 600)),
                    (rng.uniform(0, W), rng.uniform(0, 600)), height=rng.uniform(200, 500))
        p2 = person(rng.uniform(450, 650), (rng.uniform(0, W), rng.uniform(0, 600)),
                    (rng.uniform(0, W), rng.uniform(0, 600)), height=rng.uniform(200, 500))
        for kp, _ in (p1, p2):        # bend the elbows, so the 4 angles all differ
            for e in ("l_elbow", "r_elbow"):
                x, y, v = kp[e]
                kp[e] = (x + rng.uniform(-60, 60), y + rng.uniform(-60, 60), v)

        def flip(kp, box):
            swap = {"l_": "r_", "r_": "l_"}
            fk = {(swap[n[:2]] + n[2:] if n[:2] in swap else n): (W - x, y, v)
                  for n, (x, y, v) in kp.items()}
            return fk, (W - box[2], box[1], W - box[0], box[3])

        f = semantic_features(*p1, *p2)
        g = semantic_features(*flip(*p1), *flip(*p2))
        m = mirror_semantic(f)
        for name in SEMANTIC_FEATURES:
            assert close(m[name], g[name], 1e-4), (name, m[name], g[name])


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"All {len(tests)} tests passed.")
