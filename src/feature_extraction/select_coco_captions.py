"""
Find COCO 2017 photos whose human-written captions describe an interaction,
download only those photos, and copy them into data/semantic/images/<class>/.

COCO has 5 captions per image. A photo is a candidate when:
  - at least MIN_CAPTIONS of its captions contain the phrase (e.g. "holding hands")
  - it has exactly 2 annotated persons that are not tiny (box height >=
    MIN_HEIGHT of the image) and at most MAX_SMALL_PEOPLE other small persons

    python -m src.feature_extraction.select_coco_captions C:/Users/<you>/datasets/coco ^
        --phrase "holding hands" "hold hands" --label holding_hands --n 200

Images are downloaded from images.cocodataset.org (the official COCO host)
into <coco>/images/<label>/, then copied as coco_<label>_<id>.jpg (each photo
its own source) and logged in data/semantic/imported.csv with the matching
captions and the image license (COCO keeps the Flickr license per image).
Cite: Lin et al., Microsoft COCO: Common Objects in Context, ECCV 2014.
"""
import argparse
import json
import random
import re
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

from src.feature_extraction.import_images import IMG_DIR, LOG, REJECTED, dhash, is_duplicate

ROOT = Path(__file__).resolve().parents[2]
MIN_CAPTIONS = 2         # of 5: one stray caption is not enough evidence
MIN_HEIGHT = 0.30        # each of the 2 main persons >= 30% of the image height
MAX_SMALL_PEOPLE = 2     # tolerate a few small background people


def main():
    parser = argparse.ArgumentParser(description="Select COCO photos by caption phrase")
    parser.add_argument("coco", type=Path, help="folder with annotations/captions_*2017.json")
    parser.add_argument("--phrase", nargs="+", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-captions", type=int, default=MIN_CAPTIONS,
                        help="how many of the 5 captions must contain the phrase")
    args = parser.parse_args()
    min_captions = args.min_captions

    pattern = re.compile("|".join(re.escape(p) for p in args.phrase), re.IGNORECASE)
    candidates = []
    for split in ("train2017", "val2017"):
        caps = json.loads((args.coco / "annotations" / f"captions_{split}.json").read_text())
        inst = json.loads((args.coco / "annotations" / f"instances_{split}.json").read_text())
        images = {im["id"]: im for im in caps["images"]}
        licenses = {l["id"]: l["name"] for l in caps["licenses"]}
        hits = {}
        for c in caps["annotations"]:
            if pattern.search(c["caption"]):
                hits.setdefault(c["image_id"], []).append(c["caption"].strip())
        persons = {}
        for a in inst["annotations"]:
            if a["category_id"] == 1 and a["image_id"] in hits:
                persons.setdefault(a["image_id"], []).append(a["bbox"][3])
        n_hits = sum(len(v) >= min_captions for v in hits.values())
        kept = 0
        for img_id, texts in hits.items():
            if len(texts) < min_captions:
                continue
            im = images[img_id]
            heights = sorted((h / im["height"] for h in persons.get(img_id, [])), reverse=True)
            big = [h for h in heights if h >= MIN_HEIGHT]
            if len(big) != 2 or len(heights) - 2 > MAX_SMALL_PEOPLE:
                continue
            kept += 1
            candidates.append({"id": img_id, "split": split, "url": im["coco_url"],
                               "license": licenses.get(im["license"], ""), "captions": " | ".join(texts)})
        print(f"{split}: {len(hits)} images mention the phrase, {n_hits} in >= {min_captions} captions, "
              f"{kept} with exactly 2 main persons")

    random.Random(args.seed).shuffle(candidates)
    dl_dir = args.coco / "images" / args.label
    dl_dir.mkdir(parents=True, exist_ok=True)
    out_dir = IMG_DIR / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    known = [p for d in (out_dir, REJECTED / args.label) if d.exists() for p in d.glob("*.jpg")]
    hashes = [h for h in map(dhash, known) if h is not None]
    log, copied = [], 0
    for c in candidates:
        if copied >= args.n:
            break
        name = f"coco_{args.label}_{c['id']}.jpg".replace("__", "_")
        if (out_dir / name).exists() or (REJECTED / args.label / name).exists():
            continue
        local = dl_dir / f"{c['id']}.jpg"
        if not local.exists():
            try:
                urllib.request.urlretrieve(c["url"], local)
            except Exception as e:
                print(f"  download failed {c['url']}: {e}")
                continue
        h = dhash(local)
        if h is None or is_duplicate(h, hashes):
            continue
        shutil.copy2(local, out_dir / name)
        hashes.append(h)
        copied += 1
        log.append({"file": f"data/semantic/images/{args.label}/{name}", "dataset": "coco2017",
                    "original": c["url"], "original_folder": c["split"], "class": args.label,
                    "license": c["license"], "captions": c["captions"]})
    if log:
        old = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(log)], ignore_index=True).to_csv(LOG, index=False)
    print(f"{len(candidates)} candidates; copied {copied} to {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
