# MDIP Project 26_27: Checklist

Pipeline: **YOLO** (objects) → **MediaPipe Pose** (keypoints) → **features** →
**2 classifiers** (semantic, spatial) → **SQLite T1/T2/T3** → **queries + inference**.

Tick items as you go (`[x]`). Each phase ends with a **Done when** line; don't start
the next phase until it holds.

## Status (updated 2026-12-01)

| Phase | Status |
|---|---|
| Decisions | ✅ Fixed |
| 0. Setup | ✅ Done, tested on 6 real photos, committed and pushed |
| 1. Spatial model | ✅ Done, committed and pushed (f87a4d8) |
| 2. Semantic model | ✅ Done: Random Forest, 82.1% accuracy (5-fold CV, 503 photos); merged into main (PR #1) |
| 3. Validation | ✅ Done: `validate.py`, checked on the 6 validation photos; merged into main (PR #2) |
| 4. Database and queries | ✅ Done: SET3 (51 photos) in SQLite, 5 queries + inference work; right interaction stored for 32/51 = 63% (84% when it answers); only the commit is left (yours) |
| 5. Evaluation, report, demo | ⬜ Not started |

**Next up:** commit Phase 4 → Phase 5 (evaluation, report, demo).

**What exists now:**
- `src/detection/yolo_detector.py`: hybrid detector (`detect(img)` → `{label, class_name, confidence, bbox}`) and `detect_people(img)` (settings for interacting pairs)
- `src/pose_estimation/pose.py`: `estimate_pose(img, bbox)` (MediaPipe, 9 keypoints) and `yolo_pose_people(img)` (YOLO-pose fallback for overlapping people)
- `src/classification/spatial_model.py`: `predict_spatial(boxA, boxB, W, H)` → (direction, distance)
- `src/classification/semantic_model.py`: `predict_semantic(kp_a, box_a, kp_b, box_b)` / `predict_image(path)` → interaction + confidence
- `src/classification/validate.py`: `analyze_image(path)` → all objects + spatial and semantic relations (input for Phase 4)
- Weights: `yolov8n.pt`, `yolov8n-oiv7.pt`, `yolov8n-pose.pt` (project root, auto-downloaded) and `models/pose_landmarker_full.task`; trained models `models/spatial.pkl`, `models/semantic.pkl` (rebuild with the train scripts); all gitignored
- Tests: `python -m tests.test_spatial` (8), `test_semantic` (6), `test_validate` (5), `test_installs`

---

## Decisions (fixed)

- [x] **Semantic classes (5):** `no_interaction`, `handshake`, `high_five`, `hug`, `holding_hands` (the brief's labels 0 and 5 are merged)
- [x] **Spatial model:** one Random Forest with two outputs (chosen over SVM by grouped cross-validation on real pairs): `direction` ∈ {overlap, left, right, above, below} and `distance` ∈ {near, far}
- [x] **Spatial pair order:** no fixed order. Training uses every pair in BOTH orders (otherwise "right" never occurs); at query time one prediction gives A→B and B→A is its inverse
- [x] **Semantic pair order:** person 1 = left person, person 2 = right person (data augmentation = mirroring the photo, which keeps this order)
- [x] **Δ convention:** Δx = Bx − Ax, Δy = By − Ay. Δx > 0 → A left of B; Δy > 0 → A above B
- [x] **Object priority:** person > car > tree, then the largest first, when an image has more objects than the cap (10)
- [x] **Pose API:** MediaPipe 1.2.3 Tasks API (`PoseLandmarker`), because `mp.solutions` was removed
- [x] **Pose fallback for overlapping people:** YOLO-pose (`yolov8n-pose.pt`, Ultralytics, 6.5 MB) when MediaPipe gives no valid pair. On 34 clear hug photos MediaPipe separated 0 pairs (one merged box, or the same body in both crops); YOLO-pose ~11. Fallback pairs must overlap (box IoU ≥ 0.12): non-overlapping fallback pairs were almost always a hugger + bystander. MediaPipe stays the main path; `pose_source` in features.csv records which one was used, in training and at prediction time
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
- [x] Commit the `feature/detection-and-pose` branch and merge it into `main` (done by you, not by Claude)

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
- [x] Note for Phase 3 (resolved in `validate.py`: 25-object cap, table shows person + near pairs by default, the database gets all): photos like test 5 (18 cars) and test 6 (21 trees) produce hundreds of object pairs, so validation should only label near pairs or the largest N objects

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
- [x] handshake: **100** after the visual check (HII; 5 rescued by the YOLO-pose fallback)
- [x] high_five: **94** after the visual check (HII; 10 rescued by the YOLO-pose fallback)
- [x] hug: **121** after the visual check (HII + 34 own web photos via `add_own_photos.py`; 85 of them through the YOLO-pose fallback). Before the fallback only 36 survived: most hugs were one merged box or the same body twice
- [x] Visual check (2026-11-29/30) of every kept photo: the user removed 100, Claude removed 244 more (wrong pair / bystander, broken skeleton, close-up, rotated photo, drawing, duplicate, not the class). Rejected photos are moved (not deleted) to `data/semantic/rejected/<class>/` and logged with the reason in `data/semantic/rejected.csv`; `import_images` never re-imports them
- [x] holding_hands: **88** after the visual check: 15 Open Images V6 (only 30 `holding_hands` images exist; CC BY 2.0) + 10 COCO 2017 (captions; `select_coco_captions.py`) + 28 web photos (`add_own_photos.py`; watermarked stock previews: train only, don't show in the report) + 35 Wikimedia Commons (`download_commons.py`, categories "Walking with holding hands", "Men and women holding hands", "Adults and children holding hands"; CC BY / CC BY-SA / public domain, author + license logged in imported.csv; 250 downloaded, 138 extracted, 103 rejected: wrong pair, human chains, paintings, close-ups of hands, nudity)
- [x] no_interaction: **100** after the visual check, from PASCAL VOC 2012 (action task): photos with exactly 2 annotated persons, each with their own action label (not "other"), both >= 35% of the image height (`select_voc_no_interaction.py`; 296 candidates, 200 copied, 137 extracted). Rejected 37: 15 were actually interactions (holding hands, riding together, body contact in sports) and 22 crowds or broken skeletons. Cite Everingham et al., VOC2012; images under the Flickr terms. Raw download (MD5 checked) kept outside OneDrive in `C:/Users/Lenovo/datasets/voc2012`
- [x] Datasets checked (2026-11-28):
  - **No-interaction search (2026-11-30):** TV Human Interactions (Oxford; has a no-interaction class) is withdrawn by its owners for a personal-data review, so not used; HICO's no-interaction is person-object; Stanford 40 is mostly single-person and non-commercial; VOC 2012 chosen
  - **HII** (Li et al., Zenodo 832380): handshake / highfive / hug / kiss, 3,204 web images; labels checked on 24 random images per class: handshake clean, high five noisier (group high fives, one game render), hug correct but many tight close-ups. **CC BY 4.0**: cite "Attention Transfer from Web Images for Video Recognition", ACM MM 2017. Raw download kept outside OneDrive in `C:\Users\Lenovo\datasets\hii` (MD5 checked)
  - **PASCAL VOC 2012**: single-person actions only, no interactions; usable only as a no_interaction source (2 GB, Flickr terms)
  - **HIIv2** (Tanisik et al., 2021): 10 classes incl. handshaking, high five, hugging, talking; no license stated; download via tinyurl
- [x] `src/feature_extraction/import_images.py`: copies a random sample per class into our folders, names files `<dataset>_<class>_<split>-<name>` (each web photo its own source), skips near-duplicates, logs origins in `data/semantic/imported.csv`
- [x] Check the license and availability of every dataset you use (per photo in `data/semantic/imported.csv`; TV Human Interactions withdrawn and HIIv2 without a license: not used)
- [x] At most 3–5 frames per video, spread apart in time (not applicable: no video frames were used)
- [x] Vary distance, camera angle, lighting and background (6 sources, checked by eye)
- [x] Remove blurry, tiny or heavily occluded images, and images with 3+ prominent people (visual check: 344 rejected with reasons in `rejected.csv`)
- [x] Folders `data/semantic/images/<class>/` (the folder is the label, no CSV to edit by hand)
- [x] File naming: `source__anything.jpg` (frames of one video share the source prefix); a file without `__` is its own source

**Feature extraction** (`src/feature_extraction/features.py → semantic_features`, `extract_semantic.py`)
- [x] People found with `detect_people()`: conf 0.25 and NMS IoU 0.9 instead of 0.4 / 0.7, because the default dropped the second person in hugs (it recovered 41 of 82 such hug photos). The main detector is unchanged
- [x] Pair = largest person + the **nearest** person at least half as tall (the 2nd largest was often a bystander)
- [x] If MediaPipe gives no valid pair (fewer than 2 boxes, no pose, or both crops give the same skeleton: mean keypoint distance < 0.15 × height), YOLO-pose is tried with the same pair rules (`find_pair`). Tested and dropped: MediaPipe with `num_poses=2` on one crop around both (0 of 34 hugs separated)
- [x] No fallback to a farther person unless the partner box is a duplicate of the main box (IoU > 0.8): the fallback mostly picked bystanders. Skip and log if no valid pair
- [x] Tested and dropped: an automatic "hips inside the photo" close-up filter. Hip overshoot was 0–0.96 × height on approved photos and 0.20–1.57 on close-ups, so no threshold separated them; the visual check handles close-ups
- Known limit: tight hugs often still give ONE person even with YOLO-pose (about 2 in 3 of the 34 test hugs). Report caveat: most hug rows come from YOLO-pose and most others from MediaPipe, so the model could partly learn the pose tool; the same routing is used at prediction time
- [x] Sort the two people left to right (person 1 = left)
- [x] Pose on each; skip and log if MediaPipe finds no pose
- [x] **Changed:** low-visibility keypoints are NOT skipped. Hidden wrists are typical for hugs (hands behind the back), so skipping them would empty the hug class. MediaPipe still estimates their position; the lowest arm visibility is saved as `arm_vis` (not a feature) and logged
- [x] The brief's 6 features, using `avg_h = (h1 + h2) / 2`:
  - [x] `wrist_dist` = minimum of the 4 wrist pairs / `avg_h`
  - [x] `p1_l_angle`, `p1_r_angle`, `p2_l_angle`, `p2_r_angle` = angle(shoulder, elbow, wrist)
  - [x] `body_dist` = distance between bbox centers / `avg_h`
- [x] 2 extra features:
  - [x] `box_iou` = IoU of the two person boxes (hug)
  - [x] `wrist_height` = (closest-wrists y − shoulders y) / `avg_h`; negative = above the shoulders (high five)
- [x] Optional, only if needed: `elbow_dist` (not needed: the holding_hands/handshake confusion was fixed with `same_hand` instead)
- [x] 6 tests in `tests/test_semantic.py` (angles, order of the people, scale, handshake values, high five, mirror = flipped image): `python -m tests.test_semantic`
- [x] Saves `data/semantic/features.csv` (`ImagePath, SRel, source`, 8 features, `arm_vis, n_people, box1, box2`) and `skipped.csv` with reasons; incremental, so new photos can be added and the script re-run
- [x] Check image per photo in `outputs/semantic_check/<class>/` (person 1 green, person 2 orange, features written on top)
- [x] Tested on the validation photos: test 3, 4 and 6 give 2 skeletons on the right people (test 4 handshake: wrist_dist 0.08, wrists just below the shoulders); test 1, 2 and 5 skipped correctly (fewer than 2 usable people)
- [x] Log on SET1, after the visual check: kept 503 (handshake 100, high_five 94, hug 121, no_interaction 100, holding_hands 88); 396 via MediaPipe, 107 via YOLO-pose (85 of them hugs); the skip reasons are printed by `extract_semantic`
- [x] Visual check of every kept photo of handshake, high_five and hug (see the dataset section above)

**Training** (`src/classification/train_semantic.py`)
- [x] 5-fold cross-validation, stratified by class and grouped by `source` (StratifiedGroupKFold)
- [x] Augment the training folds only: mirror the photo (`mirror_semantic`: person 1 ↔ person 2 and each person's left ↔ right arm, same label). A plain swap would put the right person first, which never happens at prediction time
- [x] Class weights ("balanced") in both models (classes 88–121)
- [x] Random Forest vs SVM (RBF, `StandardScaler`): RF macro-F1 0.816 ± 0.008, SVM 0.771 ± 0.044 → **Random Forest kept**
- [x] Cross-validated: **accuracy 82.1%, macro-F1 0.817**; per class F1: high_five 0.875, hug 0.878, no_interaction 0.794, handshake 0.780, holding_hands 0.757
- [x] Confusion matrix → `report/figures/semantic_confusion.png`
- [x] One round of fixes after reading it: first run (8 features) was 80.7% / macro-F1 0.801, with 21 holding_hands predicted as handshake. Added 2 features: `same_hand` (closest wrists same side = handshake; holding_hands 80/88 opposite sides, handshake 70/100 same side) and `shoulder_width` (facing each other vs side by side; weak). holding_hands F1 0.717 → 0.757, fold spread 0.041 → 0.008. Every class stays well above 0.5, nothing merged or dropped
- [x] Pose-source check: `pose_source` alone predicts the class at only 36% (largest class 24%); hug recall is 81% on MediaPipe hugs and 93% on YOLO-pose hugs, so the model recognises hugs from the pose, not from the tool. Caveat: 32% of the 22 non-hug YOLO-pose rows are predicted hug (overlapping bodies look hug-like)
- [x] Feature importances → `report/figures/semantic_feature_importance.png` (wrist_height 0.23, box_iou 0.21, wrist_dist 0.14, body_dist 0.11, same_hand 0.06, the 4 elbow angles 0.04–0.06 each, shoulder_width 0.04)
- [x] Saved `models/semantic.pkl` (Random Forest, retrained on all 503 photos + mirrors)
- [x] `src/classification/semantic_model.py`: `predict_semantic(kp_a, box_a, kp_b, box_b)` → (label, confidence, probabilities); `predict_image(path)` runs the same pair-finding pipeline as training. Validation photo test 4 (handshake) → handshake 85%

**Done when:** `semantic.pkl` exists, the confusion matrix is saved, and the skip counts are logged.

---

## Phase 3: Validation, Step 3 (`src/classification/validate.py`)

- [x] `python -m src.classification.validate <image> [more images]`
- [x] Detect all persons, cars and trees; keep at most 25 objects (person > car > tree, then largest). Was 10: that dropped 14 of the 21 trees in test 6
- [x] Objects named per label from left to right: `person 1`, `person 2`, `car 1`, ...
- [x] Spatial: every pair (`itertools.combinations`), A = the left object (smaller x-center) → `(direction, distance)`
- [x] Semantic: every person–person pair
  - [x] `body_dist > 2.0` → `no_interaction` without running the model
  - [x] Missing keypoints → `unknown` (MediaPipe first, then the YOLO-pose fallback, matched to the person box by IoU ≥ 0.5)
  - [x] Model confidence < 50% → `unknown` (added after test 5 gave "handshake 48%": a guess should not be stored as a fact)
- [x] Print a table: `A | B | Type | Relation` (by default relations with a person + near pairs, with a count of the hidden far object-object pairs; `--all` prints all). Every relation is still returned for the database
- [x] Annotated image → `outputs/validation/`: numbered boxes, grey lines for near pairs involving a person, magenta line + label for interactions
- [x] `analyze_image()` returns `{image, W, H, objects, relations}` (reused in Phase 4)
- [x] 5 tests for the pair logic in `tests/test_validate.py` (object cap and priority, naming, left/right order, body distance)
- [x] Run on the 6 validation photos: test 4 → handshake 85% (correct); test 3 → handshake 93%; test 6 → holding_hands 82%; test 5 (crowded street, 3 people + 7 cars) → 45 spatial + 3 semantic relations, one pair `unknown` (low confidence)
- [x] Your check of the annotated images (2026-12-01): all 6 correct; some trees missing. Fixed the cap; a few trees are still missed by the detector itself (Open Images tree model, low scores), known limit

**Done when:** one command turns a multi-object image into the table and the annotated image.

---

## Phase 4: Database and queries, Steps 4–5 (`src/database/`)

**SET3**
- [x] 28 new images → `data/set3/set3_01.jpg` … `set3_28.jpg` (`prepare_set3.py`: converted, renamed, checked against SET1 with the near-duplicate hash: none in the training data). Truth: handshake 01 02 08 09 11 12 13 14; high_five 10 15–19; hug 05 06 26 28; holding_hands 03 04 07 27; no_interaction 20–25
- [x] `data/set3/t1.csv`: values proposed by Claude from what each web photo shows and approved by you (not real metadata; say so in the report). 6 locations (Beirut 10, Cedars 7, Byblos 6, Batroun 3, Jounieh 3, Tyre 1), shared events (conference, office meeting, hiking trip, dealership visit, ...)

**Schema** (`src/database/db.py`, SQLite → `db/mdip.sqlite`, gitignored)
- [x] `T1(ImageId PK, Path, Concept, Event, Location, Time)`
- [x] `T2(Id PK, PersonId, Name, RelatedPersonId, SRel, Confidence, ImageId FK)`
- [x] `T3(Id PK, ObjectId, Desc, Name, RelatedObjectId, SPRel, Distance, ImageId FK)`
- [x] Added to the brief's example tables: `RelatedPersonId` / `RelatedObjectId` (who the relation is with; needed for "A handshake B" and the inference) and `Distance` (near/far) in T3
- [x] `PersonId` / `ObjectId` unique over the whole database; a person has the same id in T2 and T3; `Name` = NULL ("to be filled later on"), filled with `set_name()` / menu option 8

**Populate** (`src/database/populate.py`)
- [x] Load `t1.csv` into T1
- [x] Run the validate pipeline (`analyze_image`) on each image; annotated image saved to `outputs/validation/`
- [x] T2: each semantic relation in both directions (A→B, B→A); `unknown` is not stored
- [x] T3: each spatial relation plus its inverse (left↔right, above↔below; overlap/near/far unchanged)
- [x] Tested on the 6 validation photos (scratch database): 6 images, 10 T2 rows, 1,056 T3 rows
- [x] Run on SET3 (2026-12-01): 28 images, 104 T2 rows, 632 T3 rows
- [x] Spot-check: 12 (handshake, stored 1.00), 19 (high five + car overlapping both people), 01 (crowded: the handshake is stored on the wrong pair)
- [x] SET3 semantic accuracy, per image (does T2 contain the true interaction?): **18 / 28**
  - 2 wrong: 11 (crowded ceremony, all pairs no_interaction), 20 (two men standing apart → holding_hands 70%)
  - 8 nothing stored: tight hugs 05 06 26 28 (one merged person box, also with YOLO-pose); 03 (children too small); 13, 15, 23 (confidence < 50% → unknown, correctly not stored)
  - Tested and reverted: re-using the training pair routine inside validate.py. It recovered none of the hugs and added a duplicate person in photo 01 (a fake hug at 94%)
- [x] **Fresh test, 2026-12-01:** 23 random free web photos added to SET3 as `set3_29`–`set3_51` (Wikimedia Commons categories Handshakes, High fives, Hugging, Children / Female people holding hands; unused PASCAL VOC two-person photos for no_interaction). 50 drawn at random, 27 rejected by eye (posters, old portraits, collages, crowds); none is a near-copy of a training photo. Truth in `data/set3/truth.csv`, licenses and authors in `data/set3/web_sources.csv`, T1 values marked "random web sample"
- [x] `src/database/evaluate_set3.py`: end-to-end score (does T2 contain the true interaction?) without touching the database
- [x] **Pose model comparison** (`YOLO_POSE_WEIGHTS` environment variable; MediaPipe always tried first, YOLO-pose only as fallback):

  | | first 28 | new 23 (never tuned on) | all 51 | correct when it answers |
  |---|---|---|---|---|
  | yolov8n-pose (small, kept) | 18 (64%) | 14 (61%) | **32 (63%)** | 32/38 = 84% |
  | yolov8m-pose (medium) | 19 (68%) | 14 (61%) | 33 (65%) | 33/37 = 89% |

  Medium is no better on the fresh photos, makes a new wrong guess on validation photo test 5 (holding_hands 61% instead of unknown), and its fallback is ~4.6× slower (0.37 s vs 0.08 s per image). **Kept the small model.** Tight hugs stay unsolved with both: the medium model draws two near-identical boxes around one merged couple, not two people
- [x] Tested and reverted: splitting a merged person box when the pose model finds 2 people inside it (rescued no hug, lost a photo with the small model)
- [x] Database refilled with all 51 photos: 368 T2 rows, 1,408 T3 rows; inference: 1 new fact, 18 agree, 1 skipped
- Known limit: cropped close-up vehicles (dealership photos 12–14) score 0.14–0.27 in YOLO, below the 0.4 threshold, so no car is stored for them

**Queries** (`src/database/queries.py`, `python -m src.database.queries`)
- [x] Simple: images with a handshake (validation photos: test 3 and test 4)
- [x] Simple: images where a car is left of a tree
- [x] Simple: images where a person overlaps a car
- [x] Join: images at Location X with a hug
- [x] Join: images from Event Y where people hold hands and a car is near a person
- [x] Inference: `A handshake B ∧ B no_interaction C (same image, A ≠ C) ⇒ A no_interaction C`, as a SQL self-join of T2
  - [x] Inferred facts printed apart from detected ones, tagged `[inferred]`
  - [x] Facts that conflict with a detected relation are skipped (the detected one wins); facts the model also found are counted as `[agrees]`. New facts appear where the model said `unknown`
- [x] 7 tests on a hand-made database with known answers (`tests/test_database.py`): both directions, inverses, unknown not stored, unique ids, the 5 queries, inference new / conflict / confirmed, names, re-adding an image
- [x] `main.py`: menu to run validate, populate, each query, inference, naming, counts
- [x] Results on SET3:
  - handshake → 01 02 08 09 12 14 (all real handshakes; 11 and 13 missed)
  - high_five → 10 16 17 18 19 (all real; 15 missed)
  - person overlaps a car → 19; car left of a tree → none (only photo 19 has both, and there the car overlaps the tree): correct
  - Cedars + holding_hands → 04 07 27 (all real); Cedars + hug → none (the Cedars hugs 05 and 26 were not detected)
  - road trip + high_five + car near a person → 19 ✅ (the brief-style example "holding hands + car" has no matching photo in SET3: no holding-hands photo has a car)
  - Inference: 1 new fact (`[inferred]` person 41 no_interaction person 40, image 09), 8 agree with the model, 1 skipped (image 01: the model said holding_hands)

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
