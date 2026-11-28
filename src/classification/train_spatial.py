"""
Train the spatial model on SET2 (data/spatial/set2.csv).

One model predicts two labels for an ordered pair (A, B):
    direction : overlap / left / right / above / below
    distance  : near / far

Evaluation (no leakage):
  - the images in data/spatial/test_real.csv (hand-checked pairs) are kept
    out completely and used only for the final score
  - everything else is compared with 5-fold cross-validation GROUPED BY IMAGE:
    all pairs of one real photo (both orders) stay in the same fold;
    every synthetic pair is its own group
  - scores are reported for real and synthetic pairs SEPARATELY, because
    synthetic pairs are easier and would otherwise hide the real-world score

Candidates:
  - Random Forest (handles two outputs natively)
  - SVM (RBF) with StandardScaler, one SVM per output
The choice is made on the REAL pairs' mean macro-F1. If the difference is
smaller than the fold-to-fold spread, the two are called a tie and the Random
Forest is kept (simpler, no scaling, and it shows which features it uses).

Outputs:
  models/spatial.pkl                      (kept model, retrained on all non-test pairs)
  report/figures/spatial_cm_direction.png (cross-validated, real | synthetic)
  report/figures/spatial_cm_distance.png
  report/figures/spatial_feature_importance.png

Run from the project root:
    python -m src.classification.train_spatial
"""
import math
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.feature_extraction.features import SPATIAL_FEATURES
from src.feature_extraction.spatial_rules import DIRECTIONS, DISTANCES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SET2 = ROOT / "data" / "spatial" / "set2.csv"
TEST_REAL = ROOT / "data" / "spatial" / "test_real.csv"
MODEL_OUT = ROOT / "models" / "spatial.pkl"
FIG_DIR = ROOT / "report" / "figures"
TARGETS = ["direction", "distance"]
SEED = 42
N_FOLDS = 5


def candidates():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "SVM": make_pipeline(StandardScaler(),
                             MultiOutputClassifier(SVC(C=10, gamma="scale", random_state=SEED))),
    }


def mean_f1(y_true, y_pred):
    """Mean of the macro-F1 of the two outputs."""
    return np.mean([f1_score(y_true[:, i], y_pred[:, i], average="macro")
                    for i in range(len(TARGETS))])


def wilson(correct, n, z=1.96):
    """95% confidence interval of an accuracy measured on n examples."""
    if n == 0:
        return 0.0, 0.0
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def cross_validate(pool, X, y, groups, is_real):
    """Grouped k-fold: per-fold scores (all / real / synthetic) and out-of-fold predictions."""
    folds = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(X, y, groups))
    per_fold, oof = {}, {}
    for name in candidates():
        rows, pred = [], np.empty_like(y)
        for tr, va in folds:
            model = candidates()[name].fit(X[tr], y[tr])
            p = model.predict(X[va])
            pred[va] = p
            real, syn = is_real[va], ~is_real[va]
            rows.append({"all": mean_f1(y[va], p),
                         "real": mean_f1(y[va][real], p[real]),
                         "synthetic": mean_f1(y[va][syn], p[syn])})
        per_fold[name] = pd.DataFrame(rows)
        oof[name] = pred
    return per_fold, oof


def choose(per_fold):
    """Decide on REAL pairs: that is where the model is used (synthetic pairs are easier)."""
    rf, svm = per_fold["RandomForest"]["real"], per_fold["SVM"]["real"]
    diff = svm.mean() - rf.mean()
    spread = max(rf.std(), svm.std())
    if abs(diff) < spread:
        return "RandomForest", (f"tie on real pairs (difference {diff:+.3f} < fold spread "
                                f"{spread:.3f}) -> Random Forest")
    best = "SVM" if diff > 0 else "RandomForest"
    return best, f"{best} better on real pairs by {abs(diff):.3f} (fold spread {spread:.3f})"


def save_confusion(y, pred, is_real, col, labels, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, mask, part in [(axes[0], is_real, "real"), (axes[1], ~is_real, "synthetic")]:
        ConfusionMatrixDisplay.from_predictions(y[mask, col], pred[mask, col], labels=labels,
                                                ax=ax, cmap="Blues", colorbar=False)
        acc = accuracy_score(y[mask, col], pred[mask, col])
        ax.set_title(f"{part} pairs (n={mask.sum()}, acc {acc:.0%})")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_importance(X, y, path):
    rf = candidates()["RandomForest"].fit(X, y)
    order = np.argsort(rf.feature_importances_)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(np.array(SPATIAL_FEATURES)[order], rf.feature_importances_[order], color="#3b6ea5")
    ax.set_xlabel("importance (mean decrease in impurity)")
    ax.set_title("Spatial model: which features the Random Forest uses")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return dict(zip(SPATIAL_FEATURES, rf.feature_importances_))


def main():
    df = pd.read_csv(SET2)
    test = pd.read_csv(TEST_REAL)
    test_images = set(test.source)

    pool = df[~df.source.isin(test_images)].reset_index(drop=True)
    is_real = (pool.source != "synthetic").values
    groups = np.where(is_real, pool.source, "syn_" + pool.index.astype(str))
    X, y = pool[SPATIAL_FEATURES].values, pool[TARGETS].values
    print(f"cross-validation pool: {len(pool)} pairs ({is_real.sum()} real from "
          f"{pool.source[is_real].nunique()} images, {(~is_real).sum()} synthetic) | "
          f"held out: {len(test)} hand-checked pairs from {len(test_images)} images")

    # 1. compare the candidates with grouped 5-fold cross-validation
    per_fold, oof = cross_validate(pool, X, y, groups, is_real)
    summary = pd.DataFrame({name: {f"{k} mean F1": f"{v[k].mean():.3f} +/- {v[k].std():.3f}"
                                   for k in ["all", "real", "synthetic"]}
                            for name, v in per_fold.items()}).T
    print(f"\n{N_FOLDS}-fold cross-validation, grouped by image (mean +/- std over folds):")
    print(summary.to_string())
    best, reason = choose(per_fold)
    print(f"\nKept: {best}  [{reason}]")

    # 2. cross-validated reports and figures of the kept model, real vs synthetic
    pred = oof[best]
    for col, t in enumerate(TARGETS):
        print(f"\nCross-validated {t}, REAL pairs only:")
        print(classification_report(y[is_real, col], pred[is_real, col], digits=3))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    save_confusion(y, pred, is_real, 0, DIRECTIONS, f"Spatial direction ({best}, cross-validated)",
                   FIG_DIR / "spatial_cm_direction.png")
    save_confusion(y, pred, is_real, 1, DISTANCES, f"Spatial distance ({best}, cross-validated)",
                   FIG_DIR / "spatial_cm_distance.png")
    importance = save_importance(X, y, FIG_DIR / "spatial_feature_importance.png")
    print("Feature importance (Random Forest):",
          ", ".join(f"{k} {v:.2f}" for k, v in sorted(importance.items(), key=lambda kv: -kv[1])))

    # 3. retrain on the whole pool and score on the hand-checked test set
    model = candidates()[best].fit(X, y)
    scored = test[test.direction_checked != "unsure"]
    p = model.predict(scored[SPATIAL_FEATURES].values)
    human = scored[["direction_checked", "distance_checked"]].values
    rule = scored[TARGETS].values
    n = len(scored)
    print(f"\nHand-checked test set ({n} pairs, {len(test) - n} unsure left out):")
    test_scores = {}
    for i, t in enumerate(TARGETS):
        correct = int((human[:, i] == p[:, i]).sum())
        lo, hi = wilson(correct, n)
        test_scores[t] = correct / n
        print(f"  {t:9s}: model vs you {correct}/{n} = {correct / n:.0%} (95% CI {lo:.0%}-{hi:.0%}) | "
              f"rule vs you {accuracy_score(human[:, i], rule[:, i]):.0%}")
    wrong = scored.assign(pred_direction=p[:, 0], pred_distance=p[:, 1])
    wrong = wrong[(wrong.pred_direction != wrong.direction_checked) |
                  (wrong.pred_distance != wrong.distance_checked)]
    if len(wrong):
        print("  pairs the model gets wrong (vs you):")
        print(wrong[["pair_id", "direction_checked", "pred_direction",
                     "distance_checked", "pred_distance"]].to_string(index=False))

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": SPATIAL_FEATURES, "targets": TARGETS,
                 "name": best, "choice": reason,
                 "cv": {k: v.to_dict() for k, v in per_fold.items()},
                 "test_real": test_scores}, MODEL_OUT)
    print(f"\nSaved {MODEL_OUT.relative_to(ROOT)} and 3 figures in {FIG_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
