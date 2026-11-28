"""
Pick real pairs for the hand-checked spatial test set.

  - 8 pairs per direction (40 in total), half near / half far where possible
  - real pairs only, at most 2 pairs per image, each pair in ONE order only
  - one image per pair in outputs/spatial_check/: A in green, B in red,
    with the rule's labels written on top

Output: data/spatial/test_real.csv with empty direction_checked and
distance_checked columns, to be filled by hand. The training script keeps
every image used here out of training.

Run from the project root (after make_spatial_data):
    python -m src.feature_extraction.make_spatial_testset
"""
import argparse
import ast
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SET2 = ROOT / "data" / "spatial" / "set2.csv"
OUT_CSV = ROOT / "data" / "spatial" / "test_real.csv"
OUT_IMG = ROOT / "outputs" / "spatial_check"

DIRECTIONS = ["overlap", "left", "right", "above", "below"]


def pick_pairs(real, per_direction, seed):
    real = real.sample(frac=1, random_state=seed)      # shuffle
    chosen, used_pairs, per_image = [], set(), {}
    for direction in DIRECTIONS:
        # near and far alternate, so each direction gets a mix
        targets = ["near"] * per_direction if direction == "overlap" else \
                  ["near", "far"] * (per_direction // 2)
        for distance in targets:
            pool = real[(real.direction == direction) & (real.distance == distance)]
            for _, r in pool.iterrows():
                key = (r.source, *sorted([r.boxA, r.boxB]))   # same pair in either order
                if key in used_pairs or per_image.get(r.source, 0) >= 2:
                    continue
                used_pairs.add(key)
                per_image[r.source] = per_image.get(r.source, 0) + 1
                chosen.append(r)
                break
    return pd.DataFrame(chosen)


def draw(row, pair_id):
    img = cv2.imread(str(ROOT / row.source))
    a, b = ast.literal_eval(row.boxA), ast.literal_eval(row.boxB)
    t = max(2, img.shape[1] // 250)
    cv2.rectangle(img, tuple(a[:2]), tuple(a[2:]), (0, 200, 0), t)
    cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), (0, 0, 255), t)
    bar = 60
    img = cv2.copyMakeBorder(img, bar, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    scale = max(0.5, img.shape[1] / 1000)
    line1 = f"{pair_id}: A = {row.objA} (green), B = {row.objB} (red)"
    phrase = {"overlap": "OVERLAPPING", "left": "LEFT of", "right": "RIGHT of",
              "above": "ABOVE", "below": "BELOW"}[row.direction]
    line2 = f"rule says: A is {phrase} B, {row.distance.upper()}"
    cv2.putText(img, line1, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.6, (255, 255, 255), 1)
    cv2.putText(img, line2, (8, 50), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.6, (0, 255, 255), 1)
    path = OUT_IMG / f"{pair_id}.jpg"
    cv2.imwrite(str(path), img)
    return path


def main():
    parser = argparse.ArgumentParser(description="Build data/spatial/test_real.csv")
    parser.add_argument("--per-direction", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing test_real.csv (loses your checks!)")
    args = parser.parse_args()

    if OUT_CSV.exists() and not args.force:
        raise SystemExit(f"{OUT_CSV.name} already exists; use --force to overwrite it.")

    df = pd.read_csv(SET2)
    real = df[df.source != "synthetic"]
    test = pick_pairs(real, args.per_direction, args.seed).reset_index(drop=True)

    OUT_IMG.mkdir(parents=True, exist_ok=True)
    test.insert(0, "pair_id", [f"pair_{i + 1:02d}" for i in range(len(test))])
    test["check_image"] = [str(draw(r, r.pair_id).relative_to(ROOT)).replace("\\", "/")
                           for _, r in test.iterrows()]
    test["direction_checked"] = ""
    test["distance_checked"] = ""
    test.to_csv(OUT_CSV, index=False, float_format="%.5f")

    print(pd.crosstab(test.direction, test.distance, margins=True).to_string())
    print(f"\n{len(test)} pairs from {test.source.nunique()} images")
    print(f"Saved {OUT_CSV.relative_to(ROOT)} and {len(test)} images in {OUT_IMG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
