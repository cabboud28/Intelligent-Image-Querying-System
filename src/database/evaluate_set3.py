"""
End-to-end accuracy on SET3: for each image, does the system find the true
interaction? (The truth is written by hand in data/set3/truth.csv:
ImageId, SRel.)

    python -m src.database.evaluate_set3                 # uses the pipeline as configured
    $env:YOLO_POSE_WEIGHTS="yolov8m-pose.pt"; python -m src.database.evaluate_set3

An image counts as correct when one of its stored person pairs has the true
interaction; "nothing stored" = no usable pair, or every pair below 50% confidence.
Prints per image and the totals; nothing is written to the database.
"""
import argparse
import csv
import os

import cv2

from src.database.db import ROOT

TRUTH = ROOT / "data" / "set3" / "truth.csv"
T1 = ROOT / "data" / "set3" / "t1.csv"


def main():
    parser = argparse.ArgumentParser(description="End-to-end semantic accuracy on SET3")
    parser.add_argument("--ids", nargs="*", type=int, help="only these ImageIds")
    args = parser.parse_args()

    from src.classification.validate import analyze_image

    truth = {int(r["ImageId"]): r["SRel"] for r in csv.DictReader(open(TRUTH, encoding="utf-8-sig"))}
    paths = {int(r["ImageId"]): r["Path"] for r in csv.DictReader(open(T1, encoding="utf-8-sig"))}
    ids = sorted(args.ids or truth)
    ok = none = wrong = 0
    for i in ids:
        result = analyze_image(cv2.imread(str(ROOT / paths[i])))
        sem = [r for r in result["relations"] if r["type"] == "semantic" and r["relation"] != "unknown"]
        found = {r["relation"] for r in sem}
        if not sem:
            status, none = "nothing stored", none + 1
        elif truth[i] in found:
            status, ok = "ok", ok + 1
        else:
            status, wrong = "WRONG", wrong + 1
        detail = ", ".join(f"{r['relation']} {r['confidence']:.0%}" if r["confidence"] else r["relation"]
                           for r in sem[:4])
        print(f"{i:02d} truth={truth[i]:15s} {status:15s} {detail}")
    n = len(ids)
    print(f"\npose model: {os.environ.get('YOLO_POSE_WEIGHTS', 'yolov8n-pose.pt')}")
    print(f"correct {ok}/{n} = {ok / n:.0%} | wrong {wrong} | nothing stored {none} | "
          f"correct when an answer is stored {ok}/{ok + wrong} = {ok / max(1, ok + wrong):.0%}")


if __name__ == "__main__":
    main()
