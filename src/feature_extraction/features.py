"""
Feature extraction.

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
