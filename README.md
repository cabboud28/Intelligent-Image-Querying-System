# Intelligent-Image-Querying-System

MDIP Project 26_27: query images by the **semantic** relations between people
(handshake, hug, ...) and the **spatial** relations between objects
(person, car, tree: left, above, overlap, near, ...).

Pipeline: YOLO (objects) → MediaPipe Pose (body keypoints) → feature vectors →
2 classifiers (semantic, spatial) → SQLite tables T1/T2/T3 → queries.

## Setup (Windows, Python 3.11)

```powershell
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Download the MediaPipe pose model (mediapipe 1.x uses the Tasks API, which needs this file):

```powershell
Invoke-WebRequest -Uri "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full/resolve/main/pose_landmarker_full.task" -OutFile "models\pose_landmarker_full.task"
```

YOLO weights (`yolov8n.pt`, `yolov8n-oiv7.pt`) download automatically on first use.

`requirements.txt` pins the direct dependencies to the versions tested together.

## Quick tests

Run from the project root, as modules:

```powershell
python -m tests.test_installs
python -m src.detection.yolo_detector "data\validation\images\<image>.png"
python -m src.detection.yolo_detector "data\validation\images\<image>.png" --tree-conf 0.05
python -m src.pose_estimation.pose "data\validation\images\<image>.png"
```

Annotated results are saved to `outputs/`.

## Spatial model (Phase 1)

```powershell
python -m tests.test_spatial                             # 8 tests for the features and the labeling rule
python -m src.feature_extraction.make_spatial_data       # builds data\spatial\set2.csv (add --redetect to re-run YOLO)
python -m src.feature_extraction.make_spatial_testset    # 40 pairs to check by hand (won't overwrite without --force)
python -m src.classification.train_spatial               # RF vs SVM, saves models\spatial.pkl + report\figures
python -m src.classification.spatial_model               # quick prediction demo
```

Use it with `predict_spatial(boxA, boxB, W, H)` from `src/classification/spatial_model.py`.
Result: Random Forest (chosen over SVM by 5-fold cross-validation grouped by image,
real-pair F1 0.94 vs 0.77); 84% direction and 89% distance on 37 hand-checked real pairs.

## Design decisions

- **Semantic classes (5):** no_interaction, handshake, high_five, hug, holding_hands.
  The brief lists "no interaction" twice (0 and 5); they are merged.
- **Spatial model:** one classifier with two outputs, `direction`
  (overlap / left / right / above / below) and `distance` (near / far).
- **Spatial labels (rule used to build SET2):** overlap if IoU > 0.1 or
  cover > 0.5 (cover = intersection ÷ smaller box; catches a person standing
  in front of a car, IoU ≈ 0.08); otherwise the dominant axis gives
  left/right/above/below. Near if the gap between the boxes is less than half
  the average object size `sqrt(w·h)`, else far. Every real pair is used in
  both orders so "right" and "below" appear in training.
- **Object priority:** person > car > tree, then largest first, when an image
  has more than 10 objects.
- **Δ convention (as in the brief):** Δx = Bx − Ax, Δy = By − Ay.
  Δx > 0 → A is left of B; Δy > 0 → A is above B (image y grows downward).
- **Detection (hybrid):** COCO weights (`yolov8n.pt`, conf ≥ 0.4) find people
  and cars; COCO has no tree class, so the Open Images V7 weights
  (`yolov8n-oiv7.pt`) are used for trees only. Open Images detects people
  poorly (0.21–0.35 vs 0.85+ with COCO) and scores trees low even when the
  box is right (0.03–0.29, also with the larger s/m models), so trees use
  their own threshold, `tree_conf = 0.03`. Photos without trees peaked at
  0.017, so this gives no false trees on the test set. Its separate
  "Palm tree" class (0.40–0.55) also counts as tree.
- **Duplicate boxes:** a car/tree box that is ≥ 85% inside a bigger box of
  the same label and ≥ 70% of its height is dropped as a fragment. The height
  test keeps a real car parked behind another; people are never merged.
- **Pose:** MediaPipe Pose Landmarker (Tasks API) runs on each person's padded
  YOLO crop; keypoints are converted back to full-image pixels.
