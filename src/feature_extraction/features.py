"""
Feature extraction.

Semantic features (Phase 2) are further down: SEMANTIC_FEATURES,
semantic_features(), mirror_semantic().

Spatial features (Phase 1): describe where box B is relative to box A,
normalized by the image size, as in the brief:

    Ax, Ay, Bx, By : box centers           / W or H
    dx, dy         : B center - A center   / W or H   (Δ = B − A)
    wA, hA, wB, hB : box widths and heights / W or H
    iou            : intersection / union  (the brief's overlap_ratio)
    cover          : intersection / area of the SMALLER box

`cover` is one extra feature beyond the brief. IoU stays small when a small
box sits on a big one (a person standing in front of a car: IoU ≈ 0.08), even
though the two clearly overlap in the image; `cover` is ≈ 1 in that case.

Boxes are (x1, y1, x2, y2) in pixels; image y grows downward.
"""
import math

SPATIAL_FEATURES = ["Ax", "Ay", "Bx", "By", "dx", "dy",
                    "wA", "hA", "wB", "hB", "iou", "cover"]


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def intersection_area(box_a, box_b):
    w = min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])
    h = min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])
    return max(0.0, w) * max(0.0, h)


def iou(box_a, box_b):
    """Intersection over union: 1 for identical boxes, 0 for separate ones."""
    inter = intersection_area(box_a, box_b)
    union = box_area(box_a) + box_area(box_b) - inter
    return inter / union if union > 0 else 0.0


def cover(box_a, box_b):
    """Intersection / area of the smaller box: 1 when one box is inside the other."""
    smaller = min(box_area(box_a), box_area(box_b))
    return intersection_area(box_a, box_b) / smaller if smaller > 0 else 0.0


def spatial_features(box_a, box_b, W, H):
    """
    Feature dict for the ordered pair (A, B) in an image of size W x H.
    The relation is directional: swapping A and B flips the signs of dx and dy.
    """
    ax, ay = box_center(box_a)
    bx, by = box_center(box_b)
    return {
        "Ax": ax / W, "Ay": ay / H,
        "Bx": bx / W, "By": by / H,
        "dx": (bx - ax) / W, "dy": (by - ay) / H,
        "wA": (box_a[2] - box_a[0]) / W, "hA": (box_a[3] - box_a[1]) / H,
        "wB": (box_b[2] - box_b[0]) / W, "hB": (box_b[3] - box_b[1]) / H,
        "iou": iou(box_a, box_b),
        "cover": cover(box_a, box_b),
    }


def feature_vector(features):
    """Dict -> list in the fixed SPATIAL_FEATURES order (what the model sees)."""
    return [features[name] for name in SPATIAL_FEATURES]


def edge_gap(features):
    """
    Normalized empty space between the two boxes (0 if they touch or overlap),
    computed from the features alone:
        horizontal gap = |dx| - (wA + wB) / 2, vertical gap likewise.
    """
    gx = max(0.0, abs(features["dx"]) - (features["wA"] + features["wB"]) / 2)
    gy = max(0.0, abs(features["dy"]) - (features["hA"] + features["hB"]) / 2)
    return math.hypot(gx, gy)


def relative_gap(features):
    """
    edge_gap divided by the average object size, where an object's size is
    sqrt(width * height). The same gap means "near" for two big objects and
    "far" for two small ones, which is closer to real-world distance.
    """
    size_a = math.sqrt(features["wA"] * features["hA"])
    size_b = math.sqrt(features["wB"] * features["hB"])
    size = (size_a + size_b) / 2
    return edge_gap(features) / size if size > 0 else float("inf")


# ---------------------------------------------------------------------------
# Semantic features (Phase 2): what two people are doing, from their poses.
#
# Person 1 = the LEFT person in the image (smaller box center x), person 2 =
# the right one. Keypoints are {name: (x, y, visibility)} in image pixels, as
# returned by estimate_pose; "l_" / "r_" are the person's OWN left / right.
#
# The brief's 6 features (distances divided by the average person height, so
# the image size and the camera distance don't matter):
#   wrist_dist   : smallest of the 4 wrist-to-wrist distances
#   p1_l_angle, p1_r_angle, p2_l_angle, p2_r_angle :
#                  elbow angle shoulder-elbow-wrist in degrees (180 = straight arm)
#   body_dist    : distance between the two box centers
# 2 extra features:
#   box_iou      : overlap of the two person boxes (high for hugs)
#   wrist_height : height of the closest wrists relative to the shoulders,
#                  (wrists y - shoulders y) / avg_h; negative = above the
#                  shoulders (high five), small positive = handshake,
#                  larger positive = hands held low (holding hands)
# ---------------------------------------------------------------------------
SEMANTIC_FEATURES = ["wrist_dist", "p1_l_angle", "p1_r_angle", "p2_l_angle", "p2_r_angle",
                     "body_dist", "box_iou", "wrist_height", "same_hand", "shoulder_width"]
# same_hand      : 1 if the two closest wrists are the same side (right-right or
#                  left-left: a handshake), 0 if opposite sides (side by side,
#                  holding hands). Added after the first training round confused
#                  holding_hands with handshake.
# shoulder_width : mean shoulder width / avg_h; small when the two people face
#                  each other (seen from the side), large when they both face
#                  the camera or walk away from it.


def joint_angle(a, b, c):
    """Angle ABC in degrees (at point b), between 0 and 180."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return 180.0
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def _dist(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def order_people(kp_a, box_a, kp_b, box_b):
    """Return (kp1, box1, kp2, box2) with person 1 = the left person."""
    if box_center(box_a)[0] <= box_center(box_b)[0]:
        return kp_a, box_a, kp_b, box_b
    return kp_b, box_b, kp_a, box_a


def semantic_features(kp_a, box_a, kp_b, box_b):
    """Feature dict for two people; the order of the arguments doesn't matter."""
    kp1, box1, kp2, box2 = order_people(kp_a, box_a, kp_b, box_b)
    h1, h2 = box1[3] - box1[1], box2[3] - box2[1]
    avg_h = (h1 + h2) / 2

    # closest of the 4 wrist pairs
    pairs = [(w1, w2) for w1 in ("l_wrist", "r_wrist") for w2 in ("l_wrist", "r_wrist")]
    w1, w2 = min(pairs, key=lambda p: _dist(kp1[p[0]], kp2[p[1]]))
    wrist_dist = _dist(kp1[w1], kp2[w2])

    wrists_y = (kp1[w1][1] + kp2[w2][1]) / 2
    shoulders_y = (kp1["l_shoulder"][1] + kp1["r_shoulder"][1] +
                   kp2["l_shoulder"][1] + kp2["r_shoulder"][1]) / 4

    def angle(kp, side):
        return joint_angle(kp[f"{side}_shoulder"], kp[f"{side}_elbow"], kp[f"{side}_wrist"])

    return {
        "wrist_dist": wrist_dist / avg_h,
        "p1_l_angle": angle(kp1, "l"), "p1_r_angle": angle(kp1, "r"),
        "p2_l_angle": angle(kp2, "l"), "p2_r_angle": angle(kp2, "r"),
        "body_dist": _dist(box_center(box1), box_center(box2)) / avg_h,
        "box_iou": iou(box1, box2),
        "wrist_height": (wrists_y - shoulders_y) / avg_h,
        "same_hand": 1.0 if w1[:2] == w2[:2] else 0.0,
        "shoulder_width": (_dist(kp1["l_shoulder"], kp1["r_shoulder"]) +
                           _dist(kp2["l_shoulder"], kp2["r_shoulder"])) / 2 / avg_h,
    }


def mirror_semantic(f):
    """
    Features of the horizontally flipped image (data augmentation, same label).
    Flipping makes the right person the new person 1, and each person's own
    left arm becomes their right arm, so the 4 angles move around; the
    distances, overlap and heights stay the same.
    """
    return {**f,
            "p1_l_angle": f["p2_r_angle"], "p1_r_angle": f["p2_l_angle"],
            "p2_l_angle": f["p1_r_angle"], "p2_r_angle": f["p1_l_angle"]}


def arm_visibility(kp_a, kp_b):
    """Lowest visibility of the 12 arm keypoints (logged, not a model feature)."""
    names = [f"{s}_{j}" for s in ("l", "r") for j in ("shoulder", "elbow", "wrist")]
    return min(kp[n][2] for kp in (kp_a, kp_b) for n in names)
