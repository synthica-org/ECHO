"""Domain-shortcut control (dataset-confound quantifier).

Each evaluated class is drawn from a distinct dataset, so class is confounded with acquisition
source (scanner/stain/magnification/specimen). This module trains deliberately morphology-free
classifiers on the *same* patient-grouped split and reports their macro-F1 on the balanced test
set. If a color-/thumbnail-/blur-only baseline approaches the full model's accuracy, the task is
largely solvable by acquisition domain rather than cell morphology -- a number worth reporting
honestly. See FIX.md.

The features are chosen to carry acquisition domain while destroying cellular morphology:
  * ``color_moments`` -- per-channel mean/std/percentiles (stain/exposure signature).
  * ``thumbnail``     -- an 8x8 downsample flattened (color layout / vignetting; no cell detail).
  * ``blur``          -- heavy low-pass then 12x12 downsample (background/stain, no structure).
"""

import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

FEATURE_SETS = ("color_moments", "thumbnail", "blur")


def _open_rgb(path: str, grayscale: bool = False) -> Image.Image:
    try:
        img = Image.open(path).convert("RGB")
    except Exception:
        img = Image.new("RGB", (64, 64))
    if grayscale:  # collapse color, keep 3 channels -> tests how much shortcut is color vs brightness/layout
        img = img.convert("L").convert("RGB")
    return img


def _load_rgb(path: str, size: int = 64, grayscale: bool = False) -> np.ndarray:
    img = _open_rgb(path, grayscale).resize((size, size))
    return np.asarray(img, dtype=np.float32) / 255.0


def _features_for_image(path: str, feature_set: str, grayscale: bool = False) -> np.ndarray:
    if feature_set == "color_moments":
        arr = _load_rgb(path, 64, grayscale)  # (H, W, 3)
        feats = []
        for c in range(3):
            ch = arr[:, :, c].reshape(-1)
            feats += [
                float(ch.mean()),
                float(ch.std()),
                float(np.percentile(ch, 10)),
                float(np.percentile(ch, 50)),
                float(np.percentile(ch, 90)),
            ]
        return np.asarray(feats, dtype=np.float32)  # 15 dims
    if feature_set == "thumbnail":
        img = _open_rgb(path, grayscale).resize((8, 8))
        return (np.asarray(img, dtype=np.float32) / 255.0).reshape(-1)  # 192 dims
    if feature_set == "blur":
        img = _open_rgb(path, grayscale).filter(ImageFilter.GaussianBlur(8)).resize((12, 12))
        return (np.asarray(img, dtype=np.float32) / 255.0).reshape(-1)  # 432 dims
    raise ValueError(f"unknown feature_set={feature_set!r}")


def extract_domain_features(df: pd.DataFrame, feature_set: str, max_rows: int = 0,
                            grayscale: bool = False) -> np.ndarray:
    """Morphology-free feature matrix for ``df`` (one row per image)."""
    frame = df
    if max_rows and len(df) > max_rows:
        frame = df.iloc[:max_rows]
    rows = [_features_for_image(str(p), feature_set, grayscale) for p in frame["image_path"].tolist()]
    if not rows:
        return np.zeros((0, 0), dtype=np.float32)
    return np.vstack(rows)


def source_composition_by_class(df: pd.DataFrame) -> pd.DataFrame:
    """Per-class breakdown of which sources supply it -- the confound structure, stated plainly."""
    if "source" not in df.columns or "cancer_label" not in df.columns:
        return pd.DataFrame()
    tab = (
        df.groupby(["cancer_label", "source"]).size().reset_index(name="n_images")
        .sort_values(["cancer_label", "n_images"], ascending=[True, False])
    )
    return tab


def _fit_eval(x_train, y_train, x_eval, y_eval, seed: int) -> Dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = {}
    models = {
        "logreg": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
    }
    for name, model in models.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_eval)
        out[name] = {
            "macro_f1": float(f1_score(y_eval, pred, average="macro")),
            "balanced_accuracy": float(balanced_accuracy_score(y_eval, pred)),
            "accuracy": float(accuracy_score(y_eval, pred)),
        }
    return out


def run_domain_shortcut_control(
    config,
    *,
    out: str,
    train_df: pd.DataFrame,
    eval_frames: Dict[str, pd.DataFrame],
    feature_sets: List[str] = None,
    max_train: int = 4000,
    grayscale: bool = False,
) -> Dict:
    """Train morphology-free classifiers and report their held-out macro-F1.

    A high domain-only macro-F1 on ``balanced_test`` means the class labels are largely
    predictable from acquisition domain alone -- the dataset-confound made measurable.
    With ``grayscale=True`` the features are computed on color-collapsed images, isolating
    how much of the shortcut is color versus brightness/layout.
    """
    os.makedirs(out, exist_ok=True)
    feature_sets = feature_sets or ["color_moments", "thumbnail"]
    y_train = train_df["cancer_label"].astype(int).to_numpy()

    report = {
        "experiment": "domain-shortcut control (morphology-free baselines)",
        "grayscale": bool(grayscale),
        "note": (
            "High macro-F1 here means class is predictable from acquisition domain (stain/"
            "scanner/background), not cell morphology. Compare against the full model's macro-F1."
        ),
        "n_train": int(len(train_df)),
        "feature_sets": {},
        "source_composition_by_class": source_composition_by_class(train_df).to_dict(orient="records"),
    }

    best = 0.0
    for fs in feature_sets:
        x_train = extract_domain_features(train_df, fs, max_rows=max_train, grayscale=grayscale)
        fs_report = {"n_features": int(x_train.shape[1]) if x_train.size else 0, "splits": {}}
        for split_name, split_df in eval_frames.items():
            if not len(split_df):
                continue
            x_eval = extract_domain_features(split_df, fs, grayscale=grayscale)
            y_eval = split_df["cancer_label"].astype(int).to_numpy()
            metrics = _fit_eval(x_train, y_train[: len(x_train)], x_eval, y_eval, config.SEED)
            fs_report["splits"][split_name] = metrics
            for m in metrics.values():
                best = max(best, m["macro_f1"])
        report["feature_sets"][fs] = fs_report

    report["best_domain_only_macro_f1"] = best
    report["interpretation"] = (
        "domain shortcut is sufficient to explain most of the accuracy"
        if best >= 0.75
        else "crude domain-only features do not by themselves reproduce the model's accuracy"
    )

    json_path = os.path.join(out, "domain_control_report.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    report["report_path"] = json_path
    return report


def demo() -> None:
    """Self-check: the control detects a shortcut when class is perfectly tied to a color offset."""
    rng = np.random.RandomState(0)
    # Three "classes", each a distinct constant color tint + noise -> perfectly domain-separable.
    x = np.vstack([rng.randn(30, 15) * 0.05 + c for c in range(3)])
    y = np.repeat([0, 1, 2], 30)
    res = _fit_eval(x, y, x, y, seed=0)
    assert res["logreg"]["macro_f1"] > 0.9, res
    # And when features carry no class signal, the control should NOT find a shortcut.
    xn = rng.randn(90, 15)
    resn = _fit_eval(xn, y, xn, y, seed=0)
    assert resn["logreg"]["macro_f1"] < 0.75, resn
    print("domain_control demo ok")


if __name__ == "__main__":
    demo()
