"""
Pick "no_interaction" candidates from PASCAL VOC 2012 (action task) and copy
them into data/semantic/images/no_interaction/.

VOC 2012 labels every annotated person in the action images with their own
individual action (walking, phoning, reading, ...). A photo is a candidate when:
  - it has exactly 2 annotated persons, both with an action label
  - neither person's only label is "other" (unknown activity, could be an interaction)
  - both people are reasonably large (box height >= MIN_HEIGHT of the image)
Two people each doing their own action is our definition of "no interaction".
Every copied photo still goes through extract_semantic and the visual check
(e.g. two "walking" people could be holding hands).

    python -m src.feature_extraction.select_voc_no_interaction C:/Users/<you>/datasets/voc2012/extracted --n 150

Files are named voc_no_interaction_<voc id>.jpg (each photo its own source) and
logged in data/semantic/imported.csv (dataset "voc2012").
Cite: Everingham et al., The PASCAL Visual Object Classes Challenge 2012 (VOC2012).
Images come from Flickr; their use follows the Flickr terms of use.
"""
import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from src.feature_extraction.import_images import IMG_DIR, LOG, REJECTED, dhash, is_duplicate

ROOT = Path(__file__).resolve().parents[2]
ACTIONS = ["jumping", "phoning", "playinginstrument", "reading", "ridingbike", "ridinghorse",
           "running", "takingphoto", "usingcomputer", "walking"]
MIN_HEIGHT = 0.35   # each person box at least 35% of the image height


def people_with_actions(xml_path):
    root = ET.parse(xml_path).getroot()
    H = float(root.find("size/height").text)
    people = []
    for obj in root.findall("object"):
        if obj.findtext("name") != "person":
            continue
        acts = obj.find("actions")
        labels = [a for a in ACTIONS + ["other"]
                  if acts is not None and acts.findtext(a, "0").strip() == "1"]
        b = obj.find("bndbox")
        y1, y2 = float(b.findtext("ymin")), float(b.findtext("ymax"))
        people.append({"actions": labels, "rel_height": (y2 - y1) / H})
    return people


def main():
    parser = argparse.ArgumentParser(description="Copy VOC 2012 no-interaction candidates")
    parser.add_argument("voc", type=Path, help="folder that contains VOCdevkit/")
    parser.add_argument("--n", type=int, default=150, help="photos to copy")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base = next(args.voc.rglob("VOC2012"))
    ids = (base / "ImageSets" / "Action" / "trainval.txt").read_text().split()
    candidates, stats = [], {"images": 0, "2 persons": 0, "has other": 0, "too small": 0}
    for img_id in sorted(set(ids)):
        stats["images"] += 1
        people = people_with_actions(base / "Annotations" / f"{img_id}.xml")
        if len(people) != 2 or not all(p["actions"] for p in people):
            continue
        stats["2 persons"] += 1
        if any("other" in p["actions"] for p in people):
            stats["has other"] += 1
            continue
        if min(p["rel_height"] for p in people) < MIN_HEIGHT:
            stats["too small"] += 1
            continue
        candidates.append((img_id, [p["actions"] for p in people]))
    print(f"{stats['images']} action images | {stats['2 persons']} with exactly 2 labelled persons | "
          f"{stats['has other']} dropped for 'other' | {stats['too small']} dropped as too small | "
          f"{len(candidates)} candidates")

    out_dir = IMG_DIR / "no_interaction"
    out_dir.mkdir(parents=True, exist_ok=True)
    known = [p for d in (out_dir, REJECTED / "no_interaction") if d.exists() for p in d.glob("*.jpg")]
    hashes = [h for h in map(dhash, known) if h is not None]
    random.Random(args.seed).shuffle(candidates)
    log, copied = [], 0
    for img_id, actions in candidates:
        if copied >= args.n:
            break
        name = f"voc_no_interaction_{img_id}.jpg".replace("__", "_")
        target = out_dir / name
        if target.exists() or (REJECTED / "no_interaction" / name).exists():
            continue
        src = base / "JPEGImages" / f"{img_id}.jpg"
        h = dhash(src)
        if h is None or is_duplicate(h, hashes):
            continue
        shutil.copy2(src, target)
        hashes.append(h)
        copied += 1
        log.append({"file": str(target.relative_to(ROOT)).replace("\\", "/"), "dataset": "voc2012",
                    "original": f"{img_id}.jpg",
                    "original_folder": " | ".join("+".join(a) for a in actions),
                    "class": "no_interaction"})
    if log:
        old = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(log)], ignore_index=True).to_csv(LOG, index=False)
    print(f"copied {copied} photos to {out_dir.relative_to(ROOT)} (actions logged in imported.csv)")


if __name__ == "__main__":
    main()
