"""
Add your own / web photos to a SET1 class: convert, rename, de-duplicate.

Drop the files (any name; jpg, jfif, png, webp, avif, bmp, gif) in
    data/semantic/incoming/<class>/
Photos of the same video or photo series go in a sub-folder, e.g.
    data/semantic/incoming/hug/video1/
so they share one source and stay on the same side of every split.

    python -m src.feature_extraction.add_own_photos hug

Each file is:
  - rotated upright using its EXIF orientation (phone photos), converted to RGB JPEG
  - named own_<class>_NNN.jpg (its own source), or own_<subfolder>__NNN.jpg (shared source)
  - skipped if it is a near-duplicate of a photo already in the class (or rejected before)
  - moved, as the original, to data/semantic/incoming/_done/<class>/ once handled
and logged in data/semantic/imported.csv (dataset "own").
"""
import argparse
import re
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

from src.feature_extraction.import_images import (CLASSES, IMG_DIR, LOG, REJECTED, dhash,
                                                  is_duplicate)

ROOT = Path(__file__).resolve().parents[2]
INCOMING = ROOT / "data" / "semantic" / "incoming"
EXT = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".avif", ".bmp", ".gif"}


def next_number(folder, prefix):
    nums = [int(m.group(1)) for p in folder.glob(f"{prefix}*.jpg")
            if (m := re.search(r"(\d+)\.jpg$", p.name))]
    return max(nums, default=0) + 1


def main():
    parser = argparse.ArgumentParser(description="Add own photos to data/semantic/images/<class>")
    parser.add_argument("label", choices=CLASSES)
    args = parser.parse_args()

    src = INCOMING / args.label
    out_dir = IMG_DIR / args.label
    done_dir = INCOMING / "_done" / args.label
    files = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in EXT)
    if not files:
        raise SystemExit(f"No photos in {src.relative_to(ROOT)}")

    known = [p for d in (out_dir, REJECTED / args.label) if d.exists() for p in d.glob("*.jpg")]
    hashes = [h for h in map(dhash, known) if h is not None]
    log, added, dup, bad = [], 0, 0, 0

    for p in files:
        group = p.parent.relative_to(src).parts
        if group:   # sub-folder = one video / photo series = one source
            tag = re.sub(r"[^A-Za-z0-9]+", "-", "-".join(group)).strip("-")
            prefix = f"own_{tag}__"
        else:
            prefix = f"own_{args.label}_"
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                target = out_dir / f"{prefix}{next_number(out_dir, prefix):03d}.jpg"
                im.save(target, "JPEG", quality=95)
        except Exception as e:      # unreadable / unsupported file
            print(f"  cannot read {p.name}: {e}")
            bad += 1
            continue
        h = dhash(target)
        if h is None or is_duplicate(h, hashes):
            target.unlink()
            dup += 1
            print(f"  duplicate skipped: {p.name}")
        else:
            hashes.append(h)
            added += 1
            log.append({"file": str(target.relative_to(ROOT)).replace("\\", "/"), "dataset": "own",
                        "original": p.name, "original_folder": "/".join(group), "class": args.label})
        dest = done_dir / p.relative_to(src)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(dest))

    if log:
        old = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(log)], ignore_index=True).to_csv(LOG, index=False)
    print(f"{args.label}: added {added}, duplicates {dup}, unreadable {bad} "
          f"(originals moved to {done_dir.relative_to(ROOT)})")


if __name__ == "__main__":
    main()
