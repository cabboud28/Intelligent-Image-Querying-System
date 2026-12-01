"""
Pose estimation with MediaPipe Pose Landmarker (Tasks API, mediapipe >= 1.x).

mediapipe 1.x no longer ships the old `mp.solutions.pose` API, so this uses
`mp.tasks.vision.PoseLandmarker`, which needs the model file
models/pose_landmarker_full.task (see README for the download command).

Usage:
    from src.pose_estimation.pose import estimate_pose, draw_pose
    kps = estimate_pose(img_bgr, (x1, y1, x2, y2))
    # kps["l_wrist"] -> (x_px, y_px, visibility) in FULL-IMAGE pixels
    # kps is None if MediaPipe finds no pose in the crop
"""
import os
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "pose_landmarker_full.task"

# BlazePose landmark indices (33 in total); we keep only what the features need.
# "l_" / "r_" = the person's own left/right, not the image's.
KEYPOINTS = {
    "nose": 0,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_elbow": 13,    "r_elbow": 14,
    "l_wrist": 15,    "r_wrist": 16,
    "l_hip": 23,      "r_hip": 24,
}

SKELETON = [
    ("l_shoulder", "r_shoulder"),
    ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
    ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
    ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"), ("l_hip", "r_hip"),
]

_landmarker = None  # created once, reused for every call


def _get_landmarker():
    global _landmarker
    if _landmarker is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Pose model not found: {MODEL_PATH}\n"
                "Download it with the command in README.md (Setup section)."
            )
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_poses=1,  # one person per crop
            min_pose_detection_confidence=0.5,
        )
        _landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
    return _landmarker


def _padded_crop(img_bgr, box, pad):
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx1, cy1 = max(0, int(x1 - pad * bw)), max(0, int(y1 - pad * bh))
    cx2, cy2 = min(W, int(x2 + pad * bw)), min(H, int(y2 + pad * bh))
    return img_bgr[cy1:cy2, cx1:cx2], (cx1, cy1, cx2, cy2)


def _to_keypoints(landmarks, crop_box):
    cx1, cy1, cx2, cy2 = crop_box
    cw, ch = cx2 - cx1, cy2 - cy1
    keypoints = {}
    for name, idx in KEYPOINTS.items():
        lm = landmarks[idx]
        vis = lm.visibility if lm.visibility is not None else 0.0
        keypoints[name] = (cx1 + lm.x * cw, cy1 + lm.y * ch, vis)
    return keypoints


# ---------------------------------------------------------------------------
# Fallback for overlapping people: YOLO-pose (yolov8n-pose.pt, COCO keypoints).
# MediaPipe finds one person per crop and cannot split two bodies pressed
# together (a hug: 0 of 34 test photos). YOLO-pose detects every person and
# their skeleton in one pass and separated about a third of them.
# ---------------------------------------------------------------------------
# downloaded by ultralytics on first use (gitignored); override with the
# environment variable YOLO_POSE_WEIGHTS (e.g. yolov8m-pose.pt) to compare models
YOLO_POSE_WEIGHTS = os.environ.get("YOLO_POSE_WEIGHTS", "yolov8n-pose.pt")
COCO_KEYPOINTS = {"nose": 0, "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
                  "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12}
_yolo_pose = None


def yolo_pose_people(img_bgr, conf=0.25, nms_iou=0.9):
    """
    Every person YOLO-pose finds: [(box, keypoints)], box = (x1, y1, x2, y2),
    keypoints = {name: (x, y, confidence)} with the same names as estimate_pose.
    NMS IoU 0.9 keeps both boxes of two overlapping people.
    """
    global _yolo_pose
    if _yolo_pose is None:
        from ultralytics import YOLO
        _yolo_pose = YOLO(YOLO_POSE_WEIGHTS)
    result = _yolo_pose.predict(img_bgr, conf=conf, iou=nms_iou, verbose=False)[0]
    if result.keypoints is None:
        return []
    people = []
    for box, kps in zip(result.boxes.xyxy.cpu().numpy(), result.keypoints.data.cpu().numpy()):
        keypoints = {n: (float(kps[i][0]), float(kps[i][1]), float(kps[i][2]))
                     for n, i in COCO_KEYPOINTS.items()}
        people.append((tuple(int(v) for v in box), keypoints))
    return people


def estimate_pose(img_bgr, box, pad=0.10):
    """
    Run pose estimation on one person's bounding box.

    img_bgr : full image as loaded by cv2.imread
    box     : (x1, y1, x2, y2) in pixels, from YOLO
    pad     : enlarge the crop by this fraction on each side, because
              MediaPipe does better when the body isn't cut at the box edge

    Returns {name: (x_px, y_px, visibility)} in full-image pixel coordinates,
    or None if MediaPipe finds no pose.
    """
    crop, crop_box = _padded_crop(img_bgr, box, pad)   # clipped to the image borders
    if crop.size == 0:
        return None
    rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    result = _get_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.pose_landmarks:
        return None
    # landmarks are normalized to the CROP -> convert back to full-image pixels
    return _to_keypoints(result.pose_landmarks[0], crop_box)


def draw_pose(img_bgr, keypoints, color=(0, 255, 0), min_vis=0.5):
    """Draw the kept keypoints and skeleton lines onto img_bgr (in place)."""
    for a, b in SKELETON:
        xa, ya, va = keypoints[a]
        xb, yb, vb = keypoints[b]
        if va >= min_vis and vb >= min_vis:
            cv2.line(img_bgr, (int(xa), int(ya)), (int(xb), int(yb)), color, 2)
    for x, y, v in keypoints.values():
        if v >= min_vis:
            cv2.circle(img_bgr, (int(x), int(y)), 4, (0, 0, 255), -1)
    return img_bgr


if __name__ == "__main__":
    # Test: detect people with YOLO, run pose on each, save an annotated image.
    #   python -m src.pose_estimation.pose "data/validation/images/<image>.png"
    import sys

    from src.detection.yolo_detector import YOLODetector

    if len(sys.argv) < 2:
        sys.exit("Usage: python -m src.pose_estimation.pose <image_path>")
    path = sys.argv[1]
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Cannot read image: {path}")

    people = [d for d in YOLODetector().detect(img) if d["class_name"] == "person"]
    print(f"{len(people)} person(s) detected")

    for i, person in enumerate(people, start=1):
        kps = estimate_pose(img, person["bbox"])
        if kps is None:
            print(f"Person {i}: no pose found")
            continue
        print(f"Person {i}:")
        for name, (x, y, v) in kps.items():
            print(f"  {name:11s} x={x:7.1f} y={y:7.1f} vis={v:.2f}")
        draw_pose(img, kps)

    out = Path("outputs") / "pose_test.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), img)
    print(f"Saved {out}")
