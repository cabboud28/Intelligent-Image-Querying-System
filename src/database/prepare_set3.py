"""
Prepare SET3 from the photos dropped in data/set3/incoming/:

    python -m src.database.prepare_set3

  - converts every photo to JPEG (EXIF rotation applied) as data/set3/set3_NN.jpg
  - skips near-duplicates, inside SET3 and against the training photos (SET1),
    so SET3 really is new data
  - moves the originals to data/set3/incoming/_done/
  - writes data/set3/t1.csv with ImageId and Path filled (Concept, Event,
    Location, Time to be filled by hand); existing rows are kept
  - saves a numbered contact sheet outputs/set3_contact_sheet.jpg
"""
import csv
import re
import shutil

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.database.populate import T1_COLUMNS, T1_CSV
from src.feature_extraction.import_images import IMG_DIR, REJECTED, dhash, is_duplicate

from src.database.db import ROOT

SET3 = ROOT / "data" / "set3"
INCOMING = SET3 / "incoming"
EXT = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".avif", ".bmp", ".gif"}


def number(path):
    """set3_07.jpg -> 7 (the number after the underscore, not the 3 of 'set3')."""
    return int(re.search(r"_(\d+)$", path.stem).group(1))


def main():
    files = sorted(p for p in INCOMING.rglob("*") if p.is_file() and p.suffix.lower() in EXT
                   and "_done" not in p.parts)
    training = [p for d in (IMG_DIR, REJECTED) for p in d.rglob("*.jpg")]
    train_hashes = [h for h in map(dhash, training) if h is not None]
    existing = sorted(SET3.glob("set3_*.jpg"))
    set3_hashes = [h for h in map(dhash, existing) if h is not None]
    n = max((number(p) for p in existing), default=0)

    added, skipped = [], []
    for p in files:
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                tmp = SET3 / "_tmp.jpg"
                im.save(tmp, "JPEG", quality=95)
        except Exception as e:
            skipped.append((p.name, f"unreadable: {e}"))
            continue
        h = dhash(tmp)
        if is_duplicate(h, train_hashes):
            reason = "already in the training set (SET1)"
        elif is_duplicate(h, set3_hashes):
            reason = "duplicate inside SET3"
        else:
            reason = None
        if reason:
            tmp.unlink()
            skipped.append((p.name, reason))
        else:
            n += 1
            target = SET3 / f"set3_{n:02d}.jpg"
            tmp.replace(target)
            set3_hashes.append(h)
            added.append((target, p.name))
        done = INCOMING / "_done" / p.relative_to(INCOMING)
        done.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(done))

    rows = []
    if T1_CSV.exists():
        with open(T1_CSV, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    known = {r["Path"] for r in rows}
    for target, _ in added:
        path = str(target.relative_to(ROOT)).replace("\\", "/")
        if path not in known:
            rows.append({"ImageId": number(target), "Path": path,
                         "Concept": "", "Event": "", "Location": "", "Time": ""})
    with open(T1_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=T1_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    all_imgs = sorted(SET3.glob("set3_*.jpg"))
    tiles = []
    for p in all_imgs:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        k = 360 / max(h, w)
        im = cv2.resize(im, (int(w * k), int(h * k)))
        t = np.full((370, 370, 3), 40, np.uint8)
        t[:im.shape[0], :im.shape[1]] = im
        cv2.rectangle(t, (0, 0), (70, 36), (0, 0, 0), -1)
        cv2.putText(t, p.stem.split("_")[1], (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        tiles.append(t)
    while tiles and len(tiles) % 5:
        tiles.append(np.full((370, 370, 3), 40, np.uint8))
    if tiles:
        sheet = np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)])
        out = ROOT / "outputs" / "set3_contact_sheet.jpg"
        out.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])

    for target, orig in added:
        print(f"  {target.name}  <-  {orig.encode('ascii', 'replace').decode()}")
    for name, reason in skipped:
        print(f"  skipped {name.encode('ascii', 'replace').decode()}: {reason}")
    print(f"{len(added)} added, {len(skipped)} skipped; SET3 now has {len(all_imgs)} photos; "
          f"t1.csv has {len(rows)} rows; contact sheet: outputs/set3_contact_sheet.jpg")


if __name__ == "__main__":
    main()
