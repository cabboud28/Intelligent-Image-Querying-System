"""
Fill the database from a set of images (Step 4): T1 from a hand-written CSV,
T2 / T3 from the two trained models (validate.analyze_image).

    python -m src.database.populate                       # SET3: data/set3/t1.csv -> db/mdip.sqlite
    python -m src.database.populate --t1 other.csv --db db/other.sqlite --reset

t1.csv columns: ImageId, Path, Concept, Event, Location, Time
(Path relative to the project root, e.g. data/set3/img01.jpg).
The annotated image of each photo is saved in outputs/validation/ to spot-check
the stored relations.
"""
import argparse
import csv
from pathlib import Path

import cv2

from src.database.db import DB_PATH, ROOT, add_image, connect, counts, reset

T1_CSV = ROOT / "data" / "set3" / "t1.csv"
T1_COLUMNS = ["ImageId", "Path", "Concept", "Event", "Location", "Time"]


def read_t1(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    missing = [c for c in T1_COLUMNS if rows and c not in rows[0]]
    if missing:
        raise SystemExit(f"{path} is missing columns {missing}; expected {T1_COLUMNS}")
    for r in rows:
        r["ImageId"] = int(r["ImageId"]) if r.get("ImageId") else None
        r["Path"] = r["Path"].strip().replace("\\", "/")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Fill T1/T2/T3 from a set of images")
    parser.add_argument("--t1", type=Path, default=T1_CSV)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--reset", action="store_true", help="empty the database first")
    args = parser.parse_args()

    from src.classification.validate import OUT_DIR, analyze_image, draw

    rows = read_t1(args.t1)
    con = connect(args.db)
    if args.reset:
        reset(con)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(rows, 1):
        path = ROOT / row["Path"]
        img = cv2.imread(str(path))
        if img is None:
            print(f"[{i}/{len(rows)}] SKIPPED, cannot read {row['Path']}")
            continue
        result = analyze_image(img)
        ids = add_image(con, row, result)
        sem = [r for r in result["relations"] if r["type"] == "semantic"]
        stored = [r for r in sem if r["relation"] != "unknown"]
        print(f"[{i}/{len(rows)}] {row['Path']}: {len(result['objects'])} objects (ids {min(ids.values(), default='-')}"
              f"-{max(ids.values(), default='-')}), {len(result['relations']) - len(sem)} spatial, "
              f"{len(stored)} semantic stored ({len(sem) - len(stored)} unknown skipped)")
        cv2.imwrite(str(OUT_DIR / f"{Path(row['Path']).stem}.jpg"), draw(img, result))
    print(f"\n{args.db}: {counts(con)} rows (T2 and T3 hold both directions of every relation)")


if __name__ == "__main__":
    main()
