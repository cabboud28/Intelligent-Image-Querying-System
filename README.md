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

## Semantic model (Phase 2)

```powershell
python -m src.classification.train_semantic              # RF vs SVM, 5-fold CV grouped by source, saves models\semantic.pkl
python -m src.classification.semantic_model "data\validation\images\test 4.jpg"
```

Result: Random Forest on 10 pose features, 82.1% accuracy / macro-F1 0.817
(5-fold cross-validation, 503 checked photos). Use it with
`predict_image(path)` or `predict_semantic(kp_a, box_a, kp_b, box_b)` from
`src/classification/semantic_model.py`.

### Building SET1

Put the SET1 photos in one folder per class (the folder name is the label):
`data/semantic/images/{handshake, high_five, hug, holding_hands, no_interaction}/`.
Frames from the same video share a source prefix: `vid12__f1.jpg`, `vid12__f3.jpg`.

```powershell
python -m tests.test_semantic                            # 6 tests for the 10 pose features
python -m src.feature_extraction.extract_semantic        # new photos -> data\semantic\features.csv + skipped.csv
python -m src.feature_extraction.extract_semantic --demo "data\validation\images\test 4.jpg"
```

Importing an external dataset (one folder per class), e.g. HII
(Li et al., Zenodo 832380, CC BY 4.0), extracted outside the project folder:

```powershell
python -m src.feature_extraction.import_images "C:\Users\<you>\datasets\hii\extracted" --map handshake=handshake highfive=high_five hug=hug --n 150 --prefix hii
```

no_interaction candidates from PASCAL VOC 2012 (2 people, each doing their
own labelled action), extracted outside the project folder:

```powershell
python -m src.feature_extraction.select_voc_no_interaction "C:\Users\<you>\datasets\voc2012\extracted" --n 200
```

holding_hands candidates from COCO 2017 captions and Wikimedia Commons categories
(free licenses; author and license are logged in `data/semantic/imported.csv`):

```powershell
python -m src.feature_extraction.select_coco_captions "C:\Users\<you>\datasets\coco" --phrase "holding hands" "hand in hand" --label holding_hands --min-captions 1
python -m src.feature_extraction.download_commons holding_hands --categories "Walking with holding hands" "Men and women holding hands" "Adults and children holding hands" --n 150
```

Your own / web photos (any name; jpg, jfif, png, webp, avif): drop them in
`data/semantic/incoming/<class>/` (one sub-folder per video or photo series), then

```powershell
python -m src.feature_extraction.add_own_photos hug
```

It converts them to JPG, names them `own_<class>_NNN.jpg`, skips duplicates and
moves the originals to `data/semantic/incoming/_done/`.

**Pose for overlapping people:** MediaPipe (one person per crop) cannot split
two bodies pressed together, so when it gives no valid pair, YOLO-pose
(`yolov8n-pose.pt`, downloaded automatically on first use) is tried. The
`pose_source` column of `features.csv` records which one was used.

To remove a bad photo, delete it from `data/semantic/images/<class>/` and run
`extract_semantic` again: its row is dropped from `features.csv`.

Check images with both skeletons are saved in `outputs/semantic_check/<class>/`.
MediaPipe prints many `Sparsity tensors` warnings while loading; they are harmless.

## Validation (Phase 3): both models on a new image

```powershell
python -m tests.test_validate                            # 5 tests for the pair logic
python -m src.classification.validate "data\validation\images\test 4.jpg"
```

It prints a table `A | B | Type | Relation` (up to 25 objects; every object pair: spatial; every
person pair: semantic; `--all` also prints far object-object pairs) and saves an
annotated image in `outputs/validation/`.
Persons more than 2 body heights apart are `no_interaction` without running the
model; missing skeletons or a confidence below 50% give `unknown`.
`analyze_image(path)` returns the same results for the database (Phase 4).

## Database and queries (Phase 4)

SQLite database `db/mdip.sqlite` with the brief's tables:

- `T1(ImageId, Path, Concept, Event, Location, Time)`: one row per SET3 image, from `data/set3/t1.csv`
- `T2(PersonId, Name, RelatedPersonId, SRel, Confidence, ImageId)`: semantic relations, both directions
- `T3(ObjectId, Desc, Name, RelatedObjectId, SPRel, Distance, ImageId)`: spatial relations and their inverses

```powershell
python -m tests.test_database                            # 7 tests on a small database with known answers
python -m src.database.prepare_set3                      # photos in data\set3\incoming -> set3_NN.jpg + t1.csv rows
python -m src.database.populate --reset                  # data\set3\t1.csv -> db\mdip.sqlite (runs both models)
python -m src.database.queries --location Beirut --event wedding
python main.py                                           # menu: validate, populate, queries, inference, names
```

Query by inference (as in the brief): `A handshake B` and `B no_interaction C`
⇒ `A no_interaction C`. Inferred facts are tagged `[inferred]`; if the model
detected another relation for A and C, the detected one wins.

End-to-end score on SET3 (51 photos, 23 of them random web photos added afterwards):

```powershell
python -m src.database.evaluate_set3                     # truth in data\set3	ruth.csv
$env:YOLO_POSE_WEIGHTS="yolov8m-pose.pt"; python -m src.database.evaluate_set3   # compare a larger pose model
```

The right interaction is stored for 32 of 51 images (63%), and 84% of the stored
answers are right. Tight hugs (one merged person box) and very cropped cars are
the main misses; the larger yolov8m-pose model did not help on new photos and is
4.6x slower, so the small one is kept (see CHECKLIST.md).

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
