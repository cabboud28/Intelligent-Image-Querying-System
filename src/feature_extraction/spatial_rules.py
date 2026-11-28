"""
Labeling rule for the spatial dataset (SET2).

The rule turns a pair's features into the two labels the spatial model learns:

  direction (describes A relative to B, Δ = B − A as in the brief):
    1. overlap  if iou > OVERLAP_IOU or cover > OVERLAP_COVER
    2. otherwise the dominant axis decides:
         |dx| >= |dy| :  dx > 0 -> left   (B is to the right, so A is left of B)
                         dx < 0 -> right
         |dy| >  |dx| :  dy > 0 -> above  (image y grows downward)
                         dy < 0 -> below

  distance:
    near  if the empty gap between the box edges is smaller than
          NEAR_RELATIVE_GAP x the average object size (sqrt(w * h))
    far   otherwise

  The gap is relative to object size, not to the image: on real photos, an
  image-relative gap called two soldiers sitting on the same bench "far"
  (gap 0.12 of the image, but less than one person wide).
"""
from src.feature_extraction.features import relative_gap

OVERLAP_IOU = 0.1          # the brief's overlap_ratio
OVERLAP_COVER = 0.5        # half of the smaller box lies on the other one
NEAR_RELATIVE_GAP = 0.5    # gap < half an object's size -> near (checked on real photos)

DIRECTIONS = ["overlap", "left", "right", "above", "below"]
DISTANCES = ["near", "far"]

INVERSE = {"overlap": "overlap", "left": "right", "right": "left",
           "above": "below", "below": "above"}


def direction_label(f):
    if f["iou"] > OVERLAP_IOU or f["cover"] > OVERLAP_COVER:
        return "overlap"
    if abs(f["dx"]) >= abs(f["dy"]):
        return "left" if f["dx"] > 0 else "right"
    return "above" if f["dy"] > 0 else "below"


def distance_label(f):
    return "near" if relative_gap(f) < NEAR_RELATIVE_GAP else "far"


def label_pair(f):
    """Return (direction, distance) for the ordered pair described by f."""
    return direction_label(f), distance_label(f)


def inverse(direction):
    """Relation of B relative to A, given the relation of A relative to B."""
    return INVERSE[direction]
