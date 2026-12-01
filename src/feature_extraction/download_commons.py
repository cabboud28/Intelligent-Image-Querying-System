"""
Download free-licensed photos from Wikimedia Commons categories into
data/semantic/images/<label>/, with their license and author logged.

    python -m src.feature_extraction.download_commons holding_hands ^
        --categories "Walking with holding hands" "Men and women holding hands" ^
                     "Adults and children holding hands" --n 150

  - only JPEG photos (no SVG/PNG drawings, no GIFs)
  - downloads a 1024 px wide thumbnail (enough for YOLO / MediaPipe)
  - keeps only files whose license is CC BY / CC BY-SA / CC0 / public domain
  - skips near-duplicates and photos rejected before
  - files named commons_<label>_<pageid>.jpg (each photo its own source)
  - imported.csv gets: original page URL, license, author (attribution for the report)
"""
import argparse
import json
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from src.feature_extraction.import_images import IMG_DIR, LOG, REJECTED, dhash, is_duplicate

ROOT = Path(__file__).resolve().parents[2]
API = "https://commons.wikimedia.org/w/api.php"
UA = "IntelligentImageQueryingSystem/1.0 (university course project; dataset collection)"
THUMB_WIDTH = 1024
OK_LICENSE = re.compile(r"^(cc[ -]?by|cc[ -]?zero|cc0|public domain|pd)", re.IGNORECASE)


def api(params):
    params = {**params, "format": "json"}
    req = urllib.request.Request(f"{API}?{urllib.parse.urlencode(params)}", headers={"User-Agent": UA})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Commons API failed: {params}")


def category_files(category):
    files, cont = [], {}
    while True:
        d = api({"action": "query", "list": "categorymembers", "cmtitle": f"Category:{category}",
                 "cmtype": "file", "cmlimit": 500, **cont})
        files += [m["title"] for m in d["query"]["categorymembers"]]
        if "continue" not in d:
            return files
        cont = d["continue"]


def file_info(titles):
    d = api({"action": "query", "titles": "|".join(titles), "prop": "imageinfo",
             "iiprop": "url|mime|extmetadata", "iiurlwidth": THUMB_WIDTH})
    out = []
    for page in d["query"]["pages"].values():
        ii = (page.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata", {})
        strip = lambda s: re.sub("<[^>]+>", "", s or "").strip()
        out.append({"pageid": page.get("pageid"), "title": page.get("title"), "mime": ii.get("mime"),
                    "thumb": ii.get("thumburl"), "page": ii.get("descriptionurl"),
                    "license": strip(meta.get("LicenseShortName", {}).get("value")),
                    "author": strip(meta.get("Artist", {}).get("value"))[:120]})
    return out


def main():
    parser = argparse.ArgumentParser(description="Download Commons photos for one class")
    parser.add_argument("label")
    parser.add_argument("--categories", nargs="+", required=True)
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="download here instead of the SET1 class folder "
                        "(e.g. data/set3/incoming for test photos); license log -> <out>/sources.csv")
    args = parser.parse_args()

    titles = sorted({t for c in args.categories for t in category_files(c)
                     if t.lower().endswith((".jpg", ".jpeg"))})
    print(f"{len(titles)} JPEG files in {len(args.categories)} categories")
    random.Random(args.seed).shuffle(titles)

    out_dir = args.out.resolve() if args.out else IMG_DIR / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "sources.csv" if args.out else LOG
    # never take a photo that is (nearly) the same as ANY training photo
    known = [p for d in (out_dir, IMG_DIR, REJECTED) if d.exists() for p in d.rglob("*.jpg")]
    hashes = [h for h in map(dhash, known) if h is not None]
    log, stats = [], {"copied": 0, "license": 0, "duplicate": 0, "failed": 0}

    for i in range(0, len(titles), 40):
        if stats["copied"] >= args.n:
            break
        for f in file_info(titles[i:i + 40]):
            if stats["copied"] >= args.n:
                break
            name = f"commons_{args.label}_{f['pageid']}.jpg"
            target = out_dir / name
            if target.exists() or (REJECTED / args.label / name).exists() or not f["thumb"]:
                continue
            if f["mime"] != "image/jpeg" or not OK_LICENSE.match(f["license"]):
                stats["license"] += 1
                continue
            try:
                req = urllib.request.Request(f["thumb"], headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=60) as r:
                    target.write_bytes(r.read())
            except Exception:
                stats["failed"] += 1
                continue
            h = dhash(target)
            if h is None or is_duplicate(h, hashes):
                target.unlink(missing_ok=True)
                stats["duplicate"] += 1
                continue
            hashes.append(h)
            stats["copied"] += 1
            log.append({"file": str(target.relative_to(ROOT)).replace("\\", "/"), "dataset": "wikimedia_commons",
                        "original": f["page"], "original_folder": f["title"], "class": args.label,
                        "license": f["license"], "author": f["author"]})
            time.sleep(0.2)     # be gentle with the servers
    if log:
        old = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(log)], ignore_index=True).to_csv(log_path, index=False)
    print(f"copied {stats['copied']} | skipped: other license/type {stats['license']}, "
          f"duplicates {stats['duplicate']}, failed {stats['failed']}")


if __name__ == "__main__":
    main()
