# MDIP Project 26_27: Checklist

Pipeline: **YOLO** (objects) → **MediaPipe Pose** (keypoints) → **features** →
**2 classifiers** (semantic, spatial) → **SQLite T1/T2/T3** → **queries + inference**.

Tick items as you go (`[x]`). Each phase ends with a **Done when** line; don't start
the next phase until it holds.

## Status (updated 2026-11-26)

| Phase | Status |
|---|---|
| Decisions | ✅ Fixed |
| 0. Setup | 🟡 Done and tested on 6 real photos; only the commit is left (yours) |
| 1. Spatial model | ⬜ Not started (next) |
| 2. Semantic model | ⬜ Not started (start collecting SET1 images now) |
| 3. Validation | ⬜ Not started |
| 4. Database and queries | ⬜ Not started |
| 5. Evaluation, report, demo | ⬜ Not started |

**Next up:** commit → Phase 1 (`features.py`).

**What exists now:**
- `src/detection/yolo_detector.py`: hybrid detector (`YOLODetector().detect(img)` → list of `{label, class_name, confidence, bbox}`)
- `src/pose_estimation/pose.py`: `estimate_pose(img, bbox)` → 9 keypoints `(x, y, visibility)` in full-image pixels, or `None`
- Weights: `yolov8n.pt`, `yolov8n-oiv7.pt` (project root) and `models/pose_landmarker_full.task`; all gitignored

---

## Decisions (fixed)

- [x] **Semantic classes (5):** `no_interaction`, `handshake`, `high_five`, `hug`, `holding_hands` (the brief's labels 0 and 5 are merged)
- [x] **Spatial model:** one Random Forest with two outputs: `direction` ∈ {overlap, left, right, above, below} and `distance` ∈ {near, far}
- [x] **Spatial pair order:** A = object with the smaller x-center; the label describes A relative to B; the inverse is derived by rule
- [x] **Semantic pair order:** person 1 = left person, person 2 = right person
- [x] **Δ convention:** Δx = Bx − Ax, Δy = By − Ay. Δx > 0 → A left of B; Δy > 0 → A above B
- [x] **Pose API:** MediaPipe 1.2.3 Tasks API (`PoseLandmarker`), because `mp.solutions` was removed
- [x] **Detection (hybrid):** COCO (`yolov8n.pt`, conf ≥ 0.4) for person + car, Open Images (`yolov8n-oiv7.pt`) for tree only, with `tree_conf = 0.03`. Open Images found people poorly (0.21–0.35) and scores trees 0.03–0.08 even when the box is right; the larger s/m models were no better
- [x] `tree_conf = 0.03` confirmed on 6 photos: "Tree" scored 0.03–0.29 on real trees, while photos with no trees peaked at 0.017 (no false trees)
- [x] Open Images also has a separate **"Palm tree"** class (0.40–0.55); it now counts as `tree`
- [x] Duplicate car/tree boxes removed: a box ≥ 85% inside a bigger same-label box **and** ≥ 70% of its height is a fragment. The height test keeps real cars parked behind others. People are never merged (hugs)

---

## Phase 0: Setup

**Environment**
- [x] Python 3.11 venv
- [x] Install the requirements (ultralytics, torch, opencv, mediapipe, scikit-learn, numpy, pandas, joblib, matplotlib)
- [x] Download `models/pose_landmarker_full.task`
- [x] Pin the exact versions of the direct dependencies in `requirements.txt`

**Structure and Git**
- [x] Folder structure, with `__init__.py` in `src/` and each subfolder
- [x] `.gitignore` (images, weights, `.task`, `outputs/`, `runs/`, `db/*.sqlite`)
- [x] Git repository with a remote
- [x] Create `data/set3/` (with `.gitkeep` files so the empty data folders are tracked)
- [ ] Commit the `feature/detection-and-pose` branch and merge it into `main` (done by you, not by Claude)

**Smoke tests**
- [x] `src/detection/yolo_detector.py`: keeps person/car/tree only, conf ≥ 0.4, lowercase labels, `draw_detections()`
- [x] Tested on the 2-people + car image: both people (0.89, 0.85) and the car (0.85) found
- [x] `src/pose_estimation/pose.py`: padded crop → PoseLandmarker → keypoints in full-image pixels
- [x] Pose tested on 2 people: all 9 keypoints, real visibility values
- [x] Open Images checked: it has a `Tree` class, but detection is weak (see Decisions)
- [x] Hybrid detector built and tested on Ultralytics' `bus.jpg`: 3 people (0.83–0.87) and 2 edge trees (0.04) found
- [x] Pose tested on `bus.jpg`: skeletons line up; the person cut off at the right edge got no pose (a normal skip case)
- [x] 6 validation photos in `data/validation/images/` (`test 1`–`test 6`), checked by eye:
  - test 1 (person + 2 cars + trees): all found
  - test 2 (parking lot, 5 cars + trees): all 5 cars incl. the one parked behind; trees found as group boxes
  - test 3 (handshake): both people
  - test 4 (handshake + car): both people, 1 car (was 3 boxes before duplicate removal)
  - test 5 (traffic, child): 3 people incl. the child, 18 cars
  - test 6 (couple on car, palms): 2 people, 1 car, 21 palm trees (was 0 before the Palm tree fix)
- [ ] Note for Phase 3: photos like test 5 (18 cars) and test 6 (21 trees) produce hundreds of object pairs, so validation should only label near pairs or the largest N objects

**Done when:** detection of person/car/tree and pose both work on real images, and the versions are pinned.

---

## Phase 1: Spatial model (`src/feature_extraction/`, `src/classification/`)

**Features** (`src/feature_extraction/features.py`)
- [ ] `iou(boxA, boxB)`, tested on 3 hand-computed cases (identical → 1, disjoint → 0, half overlap ≈ 0.33)
- [ ] `spatial_features(boxA, boxB, W, H)` → `[Ax, Ay, Bx, By, dx, dy, wA, hA, wB, hB, iou]`, all normalized by W/H

**Labeling rule** (`src/feature_extraction/spatial_rules.py`)
- [ ] Direction: `iou > 0.1` → overlap; else `|dx| ≥ |dy|` → left/right by the sign of dx; else above/below by the sign of dy
- [ ] Distance: `d_norm = sqrt(dx² + dy²)`; `d_norm < 0.25` → near, else far
- [ ] Look at ~10 real examples, tune the 0.25 threshold, and document the final value

**Dataset (SET2)** (`src/feature_extraction/make_spatial_data.py`)
- [ ] ~2,000 synthetic box pairs, at least 300 per direction class
- [ ] YOLO boxes from ~100 real images; all pairs, ordered by x-center, auto-labeled
- [ ] Save `data/spatial/set2.csv`: `Ax, Ay, Bx, By, dx, dy, wA, hA, wB, hB, iou, direction, distance, source`
- [ ] Real test set: 40 real pairs, labels checked by eye → `data/spatial/test_real.csv` (never trained on)

**Training** (`src/classification/train_spatial.py`)
- [ ] Stratified 80/20 split
- [ ] Random Forest (2-column y) vs SVM (`MultiOutputClassifier`); keep the better one
- [ ] For each output: accuracy, per-class F1, confusion matrix PNG → `report/`
- [ ] Accuracy on `test_real.csv`, reported separately
- [ ] Save `models/spatial.pkl`

**Done when:** `spatial.pkl` exists and the accuracy on real data is written down.

---

## Phase 2: Semantic model (the main effort)

**Dataset (SET1)**: start now, it's the bottleneck
- [ ] handshake: 60–100 images (TV Human Interactions, UT-Interaction, web)
- [ ] high_five: 60–100 images (TV Human Interactions, web)
- [ ] hug: 60–100 images (TV Human Interactions, UT-Interaction, web)
- [ ] holding_hands: 60–100 images (web, your own photos; no standard dataset)
- [ ] no_interaction: 60–100 images, including people standing close but not interacting
- [ ] Check the license and availability of every dataset you use
- [ ] At most 3–5 frames per video, spread apart in time
- [ ] Vary distance, camera angle, lighting and background
- [ ] Remove blurry, tiny or heavily occluded images, and images with 3+ prominent people
- [ ] `data/semantic/labels.csv`: `ImagePath, SRel, source` (`source` = video ID or photo set)

**Feature extraction** (`src/feature_extraction/features.py → semantic_features`, `extract_semantic.py`)
- [ ] YOLO keeps the 2 largest people; skip and log if fewer than 2
- [ ] Sort the two people left to right
- [ ] Pose on each; skip and log if a needed keypoint has visibility < 0.5
- [ ] The brief's 6 features, using `avg_h = (h1 + h2) / 2`:
  - [ ] `wrist_dist` = minimum of the 4 wrist pairs / `avg_h`
  - [ ] `p1_l_angle`, `p1_r_angle`, `p2_l_angle`, `p2_r_angle` = angle(shoulder, elbow, wrist)
  - [ ] `body_dist` = distance between bbox centers / `avg_h`
- [ ] 2 extra features:
  - [ ] `box_iou` = IoU of the two person boxes (hug)
  - [ ] `wrist_height` = (closest-wrists y − shoulder y) / `avg_h` (high-five vs handshake vs holding hands)
- [ ] Optional, only if needed: `elbow_dist`
- [ ] Save `data/semantic/features.csv`, so YOLO + MediaPipe run only once
- [ ] Log: total images, skipped (fewer than 2 people / missing keypoints), final count per class
- [ ] Visual check: 5 images per class with both skeletons drawn, especially hugs

**Training** (`src/classification/train_semantic.py`)
- [ ] `GroupShuffleSplit` 80/20 with groups = `source`
- [ ] Augment the training set only: swap person 1 and person 2 (same label)
- [ ] Random Forest vs SVC (with `StandardScaler`); keep the better one
- [ ] Accuracy, per-class F1, confusion matrix PNG
- [ ] Read the confusion matrix; if a class stays below ~0.5 F1 after one round of fixes, merge or drop it and document why
- [ ] Random Forest feature importances (figure for the report)
- [ ] Save `models/semantic.pkl`

**Done when:** `semantic.pkl` exists, the confusion matrix is saved, and the skip counts are logged.

---

## Phase 3: Validation, Step 3 (`src/classification/validate.py`)

- [ ] `python -m src.classification.validate <image>`
- [ ] Detect all persons, cars and trees
- [ ] Spatial: every pair (`itertools.combinations`), ordered by x-center → `(direction, distance)`
- [ ] Semantic: every person–person pair
  - [ ] `body_dist > 2.0` → `no_interaction` without running the model
  - [ ] Missing keypoints → `unknown`
- [ ] Print a table: `A | B | Type | Relation`
- [ ] Annotated image: numbered boxes, relation lines (near pairs only) → `outputs/validation/`
- [ ] Return the results as a list of dicts (reused in Phase 4)
- [ ] Test on 5 images with mixed relations and several people and objects

**Done when:** one command turns a multi-object image into the table and the annotated image.

---

## Phase 4: Database and queries, Steps 4–5 (`src/database/`)

**SET3**
- [ ] 15–20 new images (not from SET1 or SET2) mixing people, cars and trees → `data/set3/`
- [ ] `data/set3/t1.csv` filled by hand: `ImageId, Path, Concept, Event, Location, Time`, with varied values

**Schema** (`src/database/db.py`, SQLite → `db/`)
- [ ] `T1(ImageId PK, Path, Concept, Event, Location, Time)`
- [ ] `T2(Id PK, PersonId, Name, RelatedPersonId, SRel, ImageId FK)`
- [ ] `T3(Id PK, ObjectId, Desc, Name, RelatedObjectId, SPRel, Distance, ImageId FK)`
- [ ] `PersonId` / `ObjectId` unique globally; `Name` = "to be filled later"

**Populate**
- [ ] Load `t1.csv` into T1
- [ ] Run the validate pipeline on each SET3 image
- [ ] T2: each semantic relation in both directions (A→B, B→A)
- [ ] T3: each spatial relation plus its inverse (left↔right, above↔below; overlap/near/far unchanged)
- [ ] Spot-check 3 images against their annotated outputs

**Queries** (`src/database/queries.py`)
- [ ] Simple: images with a handshake
- [ ] Simple: images where a car is left of a tree
- [ ] Simple: images where a person overlaps a car
- [ ] Join: images at Location X with a hug
- [ ] Join: images from Event Y where people hold hands and a car is near a person
- [ ] Inference: `A handshake B ∧ B no_interaction C (same image, A ≠ C) ⇒ A no_interaction C`, as a SQL self-join
  - [ ] Inferred facts printed apart from detected ones, tagged `[inferred]`
  - [ ] Skip inferred facts that conflict with a detected relation
- [ ] `main.py`: menu to run validate, populate and each query

**Done when:** the database fills automatically from SET3 and every query returns the correct images.

---

## Phase 5: Evaluation, report, demo

- [ ] Metrics table for both models (accuracy, macro F1, spatial accuracy on real data)
- [ ] Hand-check SET3: what fraction of the T2 and T3 rows are correct
- [ ] Failure analysis: 3 wrong predictions with the reason for each
- [ ] Report:
  - [ ] Introduction and pipeline diagram
  - [ ] Design decisions
  - [ ] Datasets (sizes, sources, skip counts)
  - [ ] Features and normalization
  - [ ] Models and results (confusion matrices, feature importances)
  - [ ] Validation screenshots
  - [ ] DB schema, query examples, inference (note that the brief's rule is an assumption, not a certainty)
  - [ ] Limitations (tree detection, occlusion in hugs, rule-generated spatial labels)
- [ ] README: setup, how to run each step, where the data goes
- [ ] Clean run: fresh venv → `pip install -r requirements.txt` → everything from scratch
- [ ] Demo: 1 validation image, then 3 queries (simple, join, inference)

**Done when:** someone else can clone the project, install it, and reproduce your results.

---

## Pitfalls (re-read before each phase)

- [ ] Pixel distances anywhere instead of normalized ones
- [ ] MediaPipe crop coordinates not converted back to the full image
- [ ] Frames from the same video on both sides of the train/test split
- [ ] Semantic prediction changes when the two people are swapped
- [ ] Spatial model evaluated only on synthetic boxes
- [ ] `no_interaction` far larger than the other classes (keep it ≤ ~1.5×)
- [ ] YOLO merging two hugging people into one box (log these cases)
- [ ] Inverse spatial relations stored with the wrong direction

---

## Later: creativity phase (after the mandatory work)

- Ideas only, nothing required: a VLM baseline to compare against the semantic classifier, natural-language queries turned into SQL, a small UI.
