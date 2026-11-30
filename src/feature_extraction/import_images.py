"""
Copy a sample of an external dataset into the SET1 class folders.

Works for any dataset that keeps one folder per class (searched recursively):

    python -m src.feature_extraction.import_images C:/Users/<you>/datasets/hii/extracted ^
        --map handshake=handshake highfive=high_five hug=hug --n 100 --prefix hii

  --map     dataset folder name = our class (folders not listed are ignored, e.g. kiss)
  --n       images per class to copy (random, fixed seed); already imported ones count
  --prefix  short dataset tag put in front of every file name

Every copied file is named <prefix>_<class>_<subfolder>-<original name>.<ext> with NO
double underscore, so each web photo is its own source (see extract_semantic).
Near-duplicates (same picture at another size or compression, common in web
datasets) are skipped, also against the photos already in the class folders.
A log data/semantic/imported.csv keeps where every file came from (for the report).
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IMG_DIR = ROOT / "data" / "semantic" / "images"
LOG = ROOT / "data" / "semantic" / "imported.csv"
REJECTED = ROOT / "data" / "semantic" / "rejected"   # photos removed in the visual check
CLASSES = ["no_interaction", "handshake", "high_five", "hug", "holding_hands"]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
HASH_MAX_DIFF = 4      # of 64 bits; smaller = only near-identical pictures count as duplicates


def dhash(path):
    """64-bit difference hash: robust to resizing and recompression."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def is_duplicate(h, hashes):
    return any(np.count_nonzero(h != other) <= HASH_MAX_DIFF for other in hashes)


def find_class_dirs(src, name):
    """All folders under src whose name is `name` (case-insensitive), e.g. train/hug and test/hug."""
    return [d for d in src.rglob("*") if d.is_dir() and d.name.lower() == name.lower()]


def main():
    parser = argparse.ArgumentParser(description="Import external images into data/semantic/images")
    parser.add_argument("src", type=Path)
    parser.add_argument("--map", nargs="+", required=True, metavar="FOLDER=CLASS")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if "__" in args.prefix:
        raise SystemExit("prefix must not contain '__'")

    mapping = dict(m.split("=", 1) for m in args.map)
    bad = [c for c in mapping.values() if c not in CLASSES]
    if bad:
        raise SystemExit(f"unknown class(es) {bad}; use one of {CLASSES}")

    rng = random.Random(args.seed)
    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
    new_log = []

    for folder, label in mapping.items():
        dirs = find_class_dirs(args.src, folder)
        files = sorted(p for d in dirs for p in d.iterdir() if p.suffix.lower() in IMAGE_EXT)
        rng.shuffle(files)
        out_dir = IMG_DIR / label
        out_dir.mkdir(parents=True, exist_ok=True)

        existing = [p for p in out_dir.iterdir() if p.suffix.lower() in IMAGE_EXT]
        hashes = [h for h in map(dhash, existing) if h is not None]
        have = sum(p.name.startswith(f"{args.prefix}_") for p in existing)
        copied = dup = unreadable = 0
        for p in files:
            if have + copied >= args.n:
                break
            # keep the sub-folders (e.g. train / test) in the name: they reuse the same numbers
            sub = [s for s in p.relative_to(args.src).parent.parts if s.lower() != folder.lower()]
            stem = "-".join(sub + [p.stem])
            name = f"{args.prefix}_{label}_{stem}{p.suffix.lower()}".replace("__", "_")
            target = out_dir / name
            if target.exists() or (REJECTED / label / name).exists():
                continue          # already imported, or rejected in the visual check
            h = dhash(p)
            if h is None:
                unreadable += 1
                continue
            if is_duplicate(h, hashes):
                dup += 1
                continue
            shutil.copy2(p, target)
            hashes.append(h)
            copied += 1
            new_log.append({"file": str(target.relative_to(ROOT)).replace("\\", "/"),
                            "dataset": args.prefix, "original": str(p.relative_to(args.src)).replace("\\", "/"),
                            "original_folder": folder, "class": label})
        print(f"{folder:>12s} -> {label:15s} {len(files):5d} available in {len(dirs)} folder(s) | "
              f"copied {copied}, now {have + copied} from {args.prefix} | "
              f"skipped {dup} near-duplicates, {unreadable} unreadable")

    if new_log:
        pd.concat([log, pd.DataFrame(new_log)], ignore_index=True).to_csv(LOG, index=False)
        print(f"Logged in {LOG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
