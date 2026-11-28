# MDIP Project 26_27: Checklist

Pipeline: **YOLO** (objects) → **MediaPipe Pose** (keypoints) → **features** →
**2 classifiers** (semantic, spatial) → **SQLite T1/T2/T3** → **queries + inference**.

Tick items as you go (`[x]`). Each phase ends with a **Done when** line; don't start
the next phase until it holds.

## Status (updated 2026-11-28)

| Phase | Status |
|---|---|
| Decisions | ✅ Fixed |
| 0. Setup | ✅ Done, tested on 6 real photos, committed and pushed |
| 1. Spatial model | 🟡 Done on branch `feature/spatial-model`; only the commit is left (yours) |
| 2. Semantic model | ⬜ Not started (start collecting SET1 images now) |
| 3. Validation | ⬜ Not started |
| 4. Database and queries | ⬜ Not started |
| 5. Evaluation, report, demo | ⬜ Not started |

**Next up:** commit Phase 1 → Phase 2 (collect SET1 images, holding_hands first).

**What exists now:**
- `src/detection/yolo_detector.py`: hybrid detector (`YOLODetector().detect(img)` → list of `{label, class_name, confidence, bbox}`)
- `src/pose_estimation/pose.py`: `estimate_pose(img, bbox)` → 9 keypoints `(x, y, visibility)` in full-image pixels, or `None`
- Weights: `yolov8n.pt`, `yolov8n-oiv7.pt` (project root) and `models/pose_landmarker_full.task`; all gitignored

---

## Decisions (fixed)

- [x] **Semantic classes (5):** `no_interaction`, `handshake`, `high_five`, `hug`, `holding_hands` (the brief's labels 0 and 5 are merged)
- [x] **Spatial model:** one Random Forest with two outputs (chosen over SVM by grouped cross-validation on real pairs): `direction` ∈ {overlap, left, right, above, below} and `distance` ∈ {near, far}
- [x] **Spatial pair order:** no fixed order. Training uses every pair in BOTH orders (otherwise "right" never occurs); at query time one prediction gives A→B and B→A is its inverse
- [x] **Semantic pair order:** person 1 = left person, person 2 = right person
- [x] **Δ convention:** Δx = Bx − Ax, Δy = By − Ay. Δx > 0 → A left of B; Δy > 0 → A above B
- [x] **Object priority:** person > car > tree, then the largest first, when an image has more objects than the cap (10)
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
- [x] `iou(boxA, boxB)`, tested on hand-computed cases (identical → 1, disjoint → 0, touching → 0, half overlap = 1/3)
- [x] `spatial_features(boxA, boxB, W, H)` → `[Ax, Ay, Bx, By, dx, dy, wA, hA, wB, hB, iou, cover]`, normalized by W/H
- [x] Extra feature `cover` = intersection ÷ smaller box area. A person in front of a car has IoU ≈ 0.08 but cover ≈ 0.6

**Labeling rule** (`src/feature_extraction/spatial_rules.py`)
- [x] Direction: `iou > 0.1` **or** `cover > 0.5` → overlap; else `|dx| ≥ |dy|` → left/right by the sign of dx; else above/below by the sign of dy
- [x] Distance: edge gap between the boxes ÷ average object size `sqrt(w·h)`; `< 0.5` → near, else far. (Center distance and an image-relative gap both called two soldiers on one bench "far".)
- [x] Thresholds checked by eye on real pairs
- [x] 8 tests in `tests/test_spatial.py` (brief's example, brief's 5-row table, person + car, distance, swap gives the inverse on 2,000 random pairs): `python -m tests.test_spatial`

**Dataset (SET2)** (`src/feature_extraction/make_spatial_data.py`)
- [x] 2,000 synthetic box pairs: 400 per direction, near/far balanced (overlap is always near)
- [x] Real pairs: YOLO on COCO128 + the 6 validation photos (134 images), at most 10 objects per image (person > car > tree, then largest), **both orders** → 1,422 pairs. Detections cached in `data/spatial/real_detections.json`
- [x] Saved `data/spatial/set2.csv` (3,422 rows)
- [x] Real test set (`make_spatial_testset.py`): 40 pairs from 27 images, 8 per direction, checked by hand → `data/spatial/test_real.csv`. 37 scored, 3 unsure (incl. pair_30: shadow detected as a person). The rule matched the human on 34/37 directions and 37/37 distances

**Training** (`src/classification/train_spatial.py`)
- [x] test_real images held out entirely (only used for the final score)
- [x] Model choice by **5-fold cross-validation grouped by image** (all pairs of one photo in the same fold), scored on real and synthetic pairs **separately**
- [x] Random Forest vs SVM (StandardScaler + `MultiOutputClassifier`), mean macro-F1 over folds:

  | | all pairs | **real pairs** | synthetic pairs |
  |---|---|---|---|
  | Random Forest | 0.926 ± 0.013 | **0.938 ± 0.019** | 0.925 ± 0.016 |
  | SVM | 0.922 ± 0.010 | 0.771 ± 0.046 | 0.928 ± 0.007 |

  → **Random Forest kept**: tied on synthetic data, clearly better on real photos. (A single split had picked SVM by 0.002; that was noise, and it hid the real-photo gap because 88% of the pairs are synthetic.)
- [x] Cross-validated on real pairs: direction 99.6%, distance 88.7% accuracy
- [x] Figures in `report/figures/`: `spatial_cm_direction.png`, `spatial_cm_distance.png` (real | synthetic side by side), `spatial_feature_importance.png` (dx 0.20, dy 0.18, cover 0.14, iou 0.14, centers ≈ 0.05 each, sizes ≈ 0.03 each)
- [x] Hand-checked test set (37 pairs): **direction 84% (95% CI 69–92%), distance 89% (95% CI 75–96%)** vs the human labels (the rule itself: 92% / 100%). Errors: slight overlaps the human calls left/right (pairs 4, 6, 27, 33) and pairs close to the near/far border
- [x] Saved `models/spatial.pkl` (Random Forest, retrained on all non-test pairs)
- [x] `src/classification/spatial_model.py`: `predict_spatial(boxA, boxB, W, H)` → `(direction, distance)`; `spatial_relations()` gives A→B and B→A (inverse) from one prediction

**Known limits (for the report)**
- Labels come from a rule, so the model mostly learns the rule; the hand-checked set is the honest number
- Only 2D: positions on screen, no depth. "Above" can mean "further away"
- Only 274 real training pairs (33 images): the 27 hand-checked images are crowded ones and hold most real pairs, and the rest have few objects. Kept strict on purpose (no pair from a test image is trained on)
- The test set is small (37 pairs), so its accuracy has a wide confidence interval (±~12 points)
- Detector: `tree_conf = 0.03` gives some false trees on COCO (a signpost, a tree box over a person in pair_03); a shadow was detected as a person (pair_30). Matters for Phases 3–4, not for the spatial model (it only sees boxes)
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
- **Depth (2D → 2.5D spatial model):** the spatial model is 2D only, as the brief defines it, so a car far behind a person whose boxes touch is "overlap, near". Idea:
  1. Run a monocular depth model once per image (e.g. Depth Anything / MiDaS)
  2. Take the median depth inside each box
  3. Add one feature `dz` = depth(B) − depth(A) (relative depth, normalized per image)
  4. Use it to fix near/far for hiding cases and to add "in front of" / "behind"
  - Caveats for the report: depth is a guess with its own errors and there is no ground truth to check it; hand-check ~20 pairs, like the 2D test set
