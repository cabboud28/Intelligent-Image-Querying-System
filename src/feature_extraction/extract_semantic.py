"""
Extract the semantic (pose) features of SET1: data/semantic/features.csv

Photos go in one folder per class (the folder name is the label):
    data/semantic/images/handshake/       high_five/   hug/
    data/semantic/images/holding_hands/   no_interaction/

File names: frames from the same video or photo series must share a source
prefix followed by two underscores, e.g.  tvhi_vid12__f1.jpg, tvhi_vid12__f3.jpg.
Training keeps a whole source on one side of every split. A file without
"__" is its own source.

For every photo:
  1. YOLO finds the people (detect_people: conf 0.25, NMS IoU 0.9, so both
     people in a hug survive). The pair = the largest person + the nearest
     person of similar size; a partner with the same skeleton (a duplicate
     box) is rejected (choose_pair). 3+ people are logged.
     (An automatic "hips inside the photo" close-up filter was tested and
     dropped: good photos and close-ups overlapped too much. The visual check
     removes close-ups instead.)
  2. MediaPipe Pose on each person. If no valid pair comes out (typically a
     hug: one merged box, or both crops give the same body), YOLO-pose is
     tried with the same pair rules (find_pair). The column pose_source says
     which one was used.
  3. semantic_features() -> one row in features.csv
  4. a check image with both boxes and skeletons in outputs/semantic_check/<class>/
     (person 1 = left person, green; person 2 = right person, orange)

Photos that fail (fewer than 2 people, no pose found) go to
data/semantic/skipped.csv with the reason.

It is incremental: photos already in features.csv / skipped.csv are not
processed again, so you can add photos and re-run (use --redo to redo all).

Run from the project root:
    python -m src.feature_extraction.extract_semantic
    python -m src.feature_extraction.extract_semantic --demo "data/validation/images/test 1.jpg"
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd

from src.feature_extraction.features import (SEMANTIC_FEATURES, arm_visibility, iou,
                                             order_people, semantic_features)

ROOT = Path(__file__).resolve().parents[2]
IMG_DIR = ROOT / "data" / "semantic" / "images"
OUT_CSV = ROOT / "data" / "semantic" / "features.csv"
SKIP_CSV = ROOT / "data" / "semantic" / "skipped.csv"
CHECK_DIR = ROOT / "outputs" / "semantic_check"
CLASSES = ["no_interaction", "handshake", "high_five", "hug", "holding_hands"]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

P1_COLOR, P2_COLOR = (0, 200, 0), (0, 140, 255)   # BGR: green, orange


def source_of(path):
    stem = Path(path).stem
    return stem.split("__")[0] if "__" in stem else stem


def box_area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


MIN_PARTNER_HEIGHT = 0.5   # partner box at least half as tall as the main person
SAME_POSE = 0.15           # mean keypoint distance / height below this = the same person twice
DUPLICATE_IOU = 0.8        # partner box overlapping the main box this much = a 2nd box on the same person
# The YOLO-pose fallback is for OVERLAPPING people (MediaPipe already handles
# separate ones). A fallback pair whose boxes barely overlap is almost always
# a hugger paired with a bystander: on 36 reviewed fallback hugs, 10 of the 17
# bad pairs had box IoU 0.00-0.11, and all 19 good pairs had >= 0.13.
# The visual check still catches the rest.
FALLBACK_MIN_IOU = 0.12


def edge_gap_rel(a, b):
    """Empty space between two boxes divided by their mean height (0 if they touch)."""
    gx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    gy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    return (gx ** 2 + gy ** 2) ** 0.5 / (((a[3] - a[1]) + (b[3] - b[1])) / 2)


def same_person(kp_a, kp_b, box_a, box_b):
    """True when two skeletons are (almost) the same: duplicate box or a pose that
    locked onto the other person in an overlapping crop."""
    h = ((box_a[3] - box_a[1]) + (box_b[3] - box_b[1])) / 2
    d = sum(((kp_a[n][0] - kp_b[n][0]) ** 2 + (kp_a[n][1] - kp_b[n][1]) ** 2) ** 0.5 for n in kp_a)
    return d / len(kp_a) / h < SAME_POSE


def choose_pair(boxes, pose_of):
    """
    The interacting pair: the largest person, and as partner the NEAREST person
    of similar size (not simply the 2nd largest, which is often a bystander).
    pose_of(box) gives that person's keypoints or None.
    A partner whose skeleton matches the main person's is either a duplicate
    box on the main person (IoU > 0.8: then the next nearest is tried) or a
    pose that locked onto the other body; then the photo fails here, because
    falling back to farther people picked bystanders.
    Returns (kp_a, box_a, kp_b, box_b) or a skip reason.
    """
    boxes = sorted(boxes, key=box_area, reverse=True)
    main = boxes[0]
    kp_main = pose_of(main)
    if kp_main is None:
        return "no pose found for the main person"
    min_h = MIN_PARTNER_HEIGHT * (main[3] - main[1])
    partners = [b for b in boxes[1:] if b[3] - b[1] >= min_h]
    if not partners:
        return "no partner of similar size"
    partners.sort(key=lambda b: (edge_gap_rel(main, b), -box_area(b)))

    reason = "no pose found for the partner"
    for box in partners[:3]:
        kp = pose_of(box)
        if kp is not None and not same_person(kp_main, kp, main, box):
            return kp_main, main, kp, box
        if kp is not None:
            reason = "partner skeleton = main skeleton (same person twice)"
        if iou(main, box) <= DUPLICATE_IOU:
            break    # a real, different partner failed: don't fall back to a farther bystander
    return reason


def find_pair(detector, img):
    """
    1. YOLO boxes + MediaPipe on each person (the main path, as in the brief)
    2. if that fails: YOLO-pose, which finds every person AND skeleton in one
       pass and can separate two bodies pressed together (hugs), where
       MediaPipe (one person per crop) finds the same body twice
    Same pair rules in both. Returns (pair, n_people, source) or (reason, n_people, None).
    """
    from src.pose_estimation.pose import estimate_pose, yolo_pose_people

    boxes = [d["bbox"] for d in detector.detect_people(img)]   # pair settings
    reason = f"{len(boxes)} person(s) detected"
    if len(boxes) >= 2:
        pair = choose_pair(boxes, lambda b: estimate_pose(img, b))
        if not isinstance(pair, str):
            return pair, len(boxes), "mediapipe"
        reason = pair

    people = yolo_pose_people(img)
    if len(people) >= 2:
        poses = dict(people)
        pair = choose_pair(list(poses), poses.get)
        if not isinstance(pair, str) and iou(pair[1], pair[3]) < FALLBACK_MIN_IOU:
            pair = "pair boxes don't overlap (likely a bystander)"
        if not isinstance(pair, str):
            return pair, len(people), "yolo_pose"
        reason = f"{reason}; YOLO-pose: {pair}"
    else:
        reason = f"{reason}; YOLO-pose: {len(people)} person(s)"
    return reason, max(len(boxes), len(people)), None


def process_image(detector, path):
    """
    Returns (row, reason, check_image). row is None when the photo is skipped,
    and reason says why.
    """
    img = cv2.imread(str(path))
    if img is None:
        return None, "unreadable image", None
    pair, n_people, source = find_pair(detector, img)
    if source is None:
        return None, pair, img
    kp1, box1, kp2, box2 = order_people(*pair)
    f = semantic_features(kp1, box1, kp2, box2)
    row = {**f, "arm_vis": arm_visibility(kp1, kp2), "n_people": n_people,
           "pose_source": source, "box1": list(box1), "box2": list(box2)}
    return row, "", draw_check(img, kp1, box1, kp2, box2, f, source)


def draw_check(img, kp1, box1, kp2, box2, f, source="mediapipe"):
    from src.pose_estimation.pose import draw_pose

    img = img.copy()
    t = max(2, img.shape[1] // 300)
    for box, color in ((box1, P1_COLOR), (box2, P2_COLOR)):
        cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), color, t)
    # min_vis=0: draw every estimated joint, also the hidden ones (they are used as features)
    draw_pose(img, kp1, color=P1_COLOR, min_vis=0.0)
    draw_pose(img, kp2, color=P2_COLOR, min_vis=0.0)
    bar = 60
    img = cv2.copyMakeBorder(img, bar, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    scale = max(0.45, img.shape[1] / 1400)
    line1 = (f"wrist_dist {f['wrist_dist']:.2f}  body_dist {f['body_dist']:.2f}  "
             f"box_iou {f['box_iou']:.2f}  wrist_height {f['wrist_height']:+.2f}")
    line2 = (f"angles  P1(green) L {f['p1_l_angle']:.0f} R {f['p1_r_angle']:.0f}   "
             f"P2(orange) L {f['p2_l_angle']:.0f} R {f['p2_r_angle']:.0f}   [{source}]")
    cv2.putText(img, line1, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.6, (255, 255, 255), 1)
    cv2.putText(img, line2, (8, 50), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.6, (0, 255, 255), 1)
    return img


def list_images():
    items = []
    for label in CLASSES:
        folder = IMG_DIR / label
        if folder.exists():
            items += [(p, label) for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_EXT]
    return items


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")


def run_dataset(redo):
    from src.detection.yolo_detector import YOLODetector

    images = list_images()
    present = {rel(p) for p, _ in images}
    done = pd.read_csv(OUT_CSV) if OUT_CSV.exists() and not redo else pd.DataFrame()
    skipped = pd.read_csv(SKIP_CSV) if SKIP_CSV.exists() and not redo else pd.DataFrame()
    # forget photos that were deleted or moved to another class folder
    if len(done):
        done = done[done.ImagePath.isin(present)]
    if len(skipped):
        skipped = skipped[skipped.ImagePath.isin(present)]
    seen = set(done.get("ImagePath", [])) | set(skipped.get("ImagePath", []))
    todo = [(p, label) for p, label in images if rel(p) not in seen]
    print(f"{len(images)} photos in {IMG_DIR.relative_to(ROOT)}, {len(todo)} new to process")

    new_rows, new_skips = [], []
    detector = YOLODetector() if todo else None
    for i, (path, label) in enumerate(todo, 1):
        row, reason, check = process_image(detector, path)
        base = {"ImagePath": rel(path), "SRel": label, "source": source_of(path)}
        if row is None:
            new_skips.append({**base, "reason": reason})
        else:
            new_rows.append({**base, **row})
        if check is not None:
            # skipped photos (no skeleton drawn) go to a sub-folder, so the class
            # folder only shows what will be trained on
            kept_path = CHECK_DIR / label / f"{path.stem}.jpg"
            skip_path = CHECK_DIR / label / "skipped" / f"{path.stem}.jpg"
            out, stale = (skip_path, kept_path) if row is None else (kept_path, skip_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), check)
            stale.unlink(missing_ok=True)
        if i % 20 == 0:
            print(f"  processed {i}/{len(todo)}")

    done = pd.concat([done, pd.DataFrame(new_rows)], ignore_index=True)
    skipped = pd.concat([skipped, pd.DataFrame(new_skips)], ignore_index=True)
    columns = (["ImagePath", "SRel", "source"] + SEMANTIC_FEATURES
               + ["arm_vis", "n_people", "pose_source", "box1", "box2"])
    if len(done):
        done = done.reindex(columns=columns).sort_values("ImagePath")
        done.to_csv(OUT_CSV, index=False, float_format="%.5f")
    if len(skipped):
        skipped.sort_values("ImagePath").to_csv(SKIP_CSV, index=False)

    summarize(done, skipped)


def summarize(done, skipped):
    print("\nPer class:")
    table = pd.DataFrame({
        "kept": done.SRel.value_counts() if len(done) else pd.Series(dtype=int),
        "skipped": skipped.SRel.value_counts() if len(skipped) else pd.Series(dtype=int),
        "sources": done.groupby("SRel").source.nunique() if len(done) else pd.Series(dtype=int),
    }).reindex(CLASSES).fillna(0).astype(int)
    print(table.to_string())
    if len(skipped):
        print("\nSkip reasons:")
        print(skipped.reason.value_counts().to_string())
    if len(done):
        crowded = (done.n_people > 2).sum()
        hidden = (done.arm_vis < 0.5).sum()
        print(f"\n{crowded} kept photos have 3+ people (largest + nearest partner used); "
              f"{hidden} have a hidden arm joint (visibility < 0.5; kept, check them)")
        print(f"Saved {OUT_CSV.relative_to(ROOT)}; check images in {CHECK_DIR.relative_to(ROOT)}")
    else:
        print(f"Nothing saved yet: put photos in {IMG_DIR.relative_to(ROOT)}/<class>/ and run again")


def run_demo(paths):
    from src.detection.yolo_detector import YOLODetector

    detector = YOLODetector()
    out_dir = CHECK_DIR / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in paths:
        path = Path(p)
        row, reason, check = process_image(detector, path)
        print(f"\n{path.name}: " + (f"SKIPPED ({reason})" if row is None else f"{row['n_people']} people"))
        if row is not None:
            for name in SEMANTIC_FEATURES + ["arm_vis"]:
                print(f"  {name:12s} {row[name]:8.3f}")
        if check is not None:
            out = out_dir / f"{path.stem}.jpg"
            cv2.imwrite(str(out), check)
            print(f"  check image: {out.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description="Build data/semantic/features.csv")
    parser.add_argument("--redo", action="store_true", help="process every photo again")
    parser.add_argument("--demo", nargs="+", metavar="IMAGE",
                        help="only print the features of these images (nothing is saved to the CSV)")
    args = parser.parse_args()
    if args.demo:
        run_demo(args.demo)
    else:
        run_dataset(args.redo)


if __name__ == "__main__":
    main()
