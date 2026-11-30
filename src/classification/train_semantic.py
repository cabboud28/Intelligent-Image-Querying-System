"""
Train the semantic model on SET1 (data/semantic/features.csv).

Input : the 8 pose features of a pair of people (SEMANTIC_FEATURES)
Output: no_interaction / handshake / high_five / hug / holding_hands

Evaluation (lessons from Phase 1):
  - 5-fold cross-validation, stratified by class and GROUPED by source
    (frames of one video / one photo series never end up on both sides)
  - augmentation on the training folds only: the mirrored photo
    (mirror_semantic: person 1 <-> person 2 and left <-> right arm, same label)
  - classes are a bit unbalanced (88-121), so both models use class weights
  - Random Forest vs SVM (RBF, StandardScaler); the choice is a tie when the
    macro-F1 difference is smaller than the fold-to-fold spread -> Random Forest

Pose-source check: most hug rows come from the YOLO-pose fallback, most other
rows from MediaPipe. The script reports how well pose_source ALONE predicts
the class and the hug recall per source, so the report can say whether the
model learned the pose or the tool.

Outputs:
  models/semantic.pkl                          (kept model, trained on all data + mirrors)
  report/figures/semantic_confusion.png        (cross-validated)
  report/figures/semantic_feature_importance.png

Run from the project root:
    python -m src.classification.train_semantic
"""
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.feature_extraction.features import SEMANTIC_FEATURES, mirror_semantic

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "semantic" / "features.csv"
MODEL_OUT = ROOT / "models" / "semantic.pkl"
FIG_DIR = ROOT / "report" / "figures"
CLASSES = ["no_interaction", "handshake", "high_five", "hug", "holding_hands"]
SEED = 42
N_FOLDS = 5


def candidates():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                               min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "SVM": make_pipeline(StandardScaler(),
                             SVC(C=10, gamma="scale", class_weight="balanced", random_state=SEED)),
    }


def with_mirrors(df):
    """Original rows + their mirrored copies (training data only)."""
    mirrored = pd.DataFrame([mirror_semantic(r) for r in df[SEMANTIC_FEATURES].to_dict("records")])
    mirrored["SRel"] = df["SRel"].values
    return pd.concat([df[SEMANTIC_FEATURES + ["SRel"]], mirrored], ignore_index=True)


def cross_validate(df):
    folds = list(StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                 .split(df, df.SRel, df.source))
    scores, oof = {}, {}
    for name in candidates():
        pred = np.empty(len(df), dtype=object)
        f1s = []
        for tr, va in folds:
            train = with_mirrors(df.iloc[tr])
            model = candidates()[name].fit(train[SEMANTIC_FEATURES].values, train.SRel.values)
            pred[va] = model.predict(df.iloc[va][SEMANTIC_FEATURES].values)
            f1s.append(f1_score(df.iloc[va].SRel, pred[va], average="macro"))
        scores[name] = np.array(f1s)
        oof[name] = pred
    return scores, oof


def choose(scores):
    rf, svm = scores["RandomForest"], scores["SVM"]
    diff = svm.mean() - rf.mean()
    spread = max(rf.std(), svm.std())
    if abs(diff) < spread:
        return "RandomForest", f"tie (difference {diff:+.3f} < fold spread {spread:.3f}) -> Random Forest"
    best = "SVM" if diff > 0 else "RandomForest"
    return best, f"{best} better by {abs(diff):.3f} (fold spread {spread:.3f})"


def pose_source_check(df, pred):
    """How much does the pose tool alone say about the class?"""
    print("\nPose-source check:")
    print(pd.crosstab(df.SRel, df.pose_source).reindex(CLASSES).to_string())
    # best possible accuracy using ONLY pose_source (majority class per source)
    majority = df.groupby("pose_source").SRel.agg(lambda s: s.value_counts().index[0])
    acc_source = accuracy_score(df.SRel, df.pose_source.map(majority))
    print(f"  accuracy from pose_source alone: {acc_source:.0%} "
          f"(chance = largest class {df.SRel.value_counts(normalize=True).max():.0%})")
    hug = df.SRel == "hug"
    for src in ["mediapipe", "yolo_pose"]:
        m = hug & (df.pose_source == src)
        if m.sum():
            print(f"  hug recall, {src:9s}: {(pred[m] == 'hug').mean():.0%} of {m.sum()}")
    other = (df.SRel != "hug") & (df.pose_source == "yolo_pose")
    if other.sum():
        print(f"  non-hug YOLO-pose rows predicted as hug: {(pred[other] == 'hug').mean():.0%} of {other.sum()}")
    return acc_source


def main():
    df = pd.read_csv(DATA)
    print(f"{len(df)} photos from {df.source.nunique()} sources")
    print(df.SRel.value_counts().reindex(CLASSES).to_string())

    scores, oof = cross_validate(df)
    print(f"\n{N_FOLDS}-fold cross-validation, grouped by source (macro-F1 mean +/- std):")
    for name, s in scores.items():
        print(f"  {name:12s} {s.mean():.3f} +/- {s.std():.3f}   accuracy {accuracy_score(df.SRel, oof[name]):.3f}")
    best, reason = choose(scores)
    print(f"Kept: {best}  [{reason}]")

    pred = oof[best]
    print("\nCross-validated report:")
    print(classification_report(df.SRel, pred, labels=CLASSES, digits=3))
    acc_source = pose_source_check(df, pred)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(df.SRel, pred, labels=CLASSES, ax=ax, cmap="Blues",
                                            colorbar=False, xticks_rotation=30)
    ax.set_title(f"Semantic model ({best}, {N_FOLDS}-fold CV, n={len(df)})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "semantic_confusion.png", dpi=150)
    plt.close(fig)

    full = with_mirrors(df)
    rf = candidates()["RandomForest"].fit(full[SEMANTIC_FEATURES].values, full.SRel.values)
    order = np.argsort(rf.feature_importances_)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(np.array(SEMANTIC_FEATURES)[order], rf.feature_importances_[order], color="#3b6ea5")
    ax.set_xlabel("importance (mean decrease in impurity)")
    ax.set_title("Semantic model: which pose features the Random Forest uses")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "semantic_feature_importance.png", dpi=150)
    plt.close(fig)
    print("\nFeature importance (Random Forest):",
          ", ".join(f"{SEMANTIC_FEATURES[i]} {rf.feature_importances_[i]:.2f}" for i in order[::-1]))

    model = rf if best == "RandomForest" else candidates()[best].fit(full[SEMANTIC_FEATURES].values,
                                                                     full.SRel.values)
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": SEMANTIC_FEATURES, "classes": CLASSES, "name": best,
                 "choice": reason, "cv_macro_f1": {k: v.tolist() for k, v in scores.items()},
                 "pose_source_only_accuracy": acc_source}, MODEL_OUT)
    print(f"\nSaved {MODEL_OUT.relative_to(ROOT)} and 2 figures in {FIG_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
