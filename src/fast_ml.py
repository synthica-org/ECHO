import hashlib
import json
import os
import time
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .config import Config


CHANNELS = ("r", "g", "b")
GRAY_HIST_BINS = 16
RGB_HIST_BINS = 8
TARGET_DERIVED_COLUMNS = [
    "cell_type",
    "cell_type_idx",
    "cancer_label",
    "cancer_confidence",
    "hema_stage",
    "bmp_label",
    "severity",
    "prognosis",
    "condition_vector",
]


def image_feature_names() -> List[str]:
    names = ["image_ok", "width", "height", "aspect_ratio"]
    for stat in ("mean", "std", "p10", "p50", "p90"):
        names.extend([f"{ch}_{stat}" for ch in CHANNELS])
    names.extend(["gray_mean", "gray_std", "gray_p10", "gray_p50", "gray_p90"])
    names.extend([f"gray_hist_{i:02d}" for i in range(GRAY_HIST_BINS)])
    for ch in CHANNELS:
        names.extend([f"{ch}_hist_{i:02d}" for i in range(RGB_HIST_BINS)])
    names.extend(["gradient_mean", "gradient_std", "edge_fraction"])
    return names


IMAGE_FEATURE_COLUMNS = image_feature_names()


def _extract_image_features(path: str, image_size: int) -> List[float]:
    try:
        with Image.open(path) as img:
            width, height = img.size
            img = img.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
    except Exception:
        return [0.0] * len(IMAGE_FEATURE_COLUMNS)

    features: List[float] = [
        1.0,
        float(width),
        float(height),
        float(width / max(height, 1)),
    ]
    flat_rgb = arr.reshape(-1, 3)
    for fn in (
        np.mean,
        np.std,
        lambda x, axis: np.percentile(x, 10, axis=axis),
        lambda x, axis: np.percentile(x, 50, axis=axis),
        lambda x, axis: np.percentile(x, 90, axis=axis),
    ):
        features.extend([float(v) for v in fn(flat_rgb, axis=0)])

    gray = (
        0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    ).astype(np.float32)
    gray_flat = gray.reshape(-1)
    features.extend(
        [
            float(gray_flat.mean()),
            float(gray_flat.std()),
            float(np.percentile(gray_flat, 10)),
            float(np.percentile(gray_flat, 50)),
            float(np.percentile(gray_flat, 90)),
        ]
    )
    gray_hist, _ = np.histogram(gray_flat, bins=GRAY_HIST_BINS, range=(0.0, 1.0))
    features.extend((gray_hist / max(gray_hist.sum(), 1)).astype(float).tolist())

    for idx in range(3):
        hist, _ = np.histogram(
            flat_rgb[:, idx], bins=RGB_HIST_BINS, range=(0.0, 1.0)
        )
        features.extend((hist / max(hist.sum(), 1)).astype(float).tolist())

    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    grad = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2).reshape(-1)
    features.extend(
        [
            float(grad.mean()),
            float(grad.std()),
            float((grad > 0.08).mean()),
        ]
    )
    return features


def _feature_cache_path(config: Config) -> str:
    return os.path.join(
        config.NORMALIZED_DATA_DIR,
        f"fast_image_features_{int(config.FAST_FEATURE_IMAGE_SIZE)}.csv",
    )


def load_or_extract_image_features(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    os.makedirs(config.NORMALIZED_DATA_DIR, exist_ok=True)
    cache_path = _feature_cache_path(config)
    if os.path.exists(cache_path):
        cache = pd.read_csv(cache_path)
    else:
        cache = pd.DataFrame(columns=["image_path"] + IMAGE_FEATURE_COLUMNS)

    cache = cache.drop_duplicates("image_path")
    for col in IMAGE_FEATURE_COLUMNS:
        if col in cache.columns:
            cache[col] = pd.to_numeric(cache[col], errors="coerce")
    cached_paths = set(cache["image_path"].astype(str).tolist())
    needed = pd.Series(df["image_path"].astype(str).unique())
    missing = [path for path in needed.tolist() if path not in cached_paths]

    if missing:
        rows = []
        for path in tqdm(missing, desc="fast image features", leave=False):
            rows.append([path] + _extract_image_features(path, config.FAST_FEATURE_IMAGE_SIZE))
        new_cache = pd.DataFrame(rows, columns=["image_path"] + IMAGE_FEATURE_COLUMNS)
        for col in IMAGE_FEATURE_COLUMNS:
            new_cache[col] = pd.to_numeric(new_cache[col], errors="coerce")
        cache = pd.concat([cache, new_cache], ignore_index=True)
        cache = cache.drop_duplicates("image_path", keep="last")
        cache[IMAGE_FEATURE_COLUMNS] = cache[IMAGE_FEATURE_COLUMNS].fillna(0.0)
        cache.to_csv(cache_path, index=False)
        print(f"  cached {len(cache):,} image feature rows -> {cache_path}")

    out = pd.DataFrame({"image_path": df["image_path"].astype(str)})
    out = out.merge(cache, on="image_path", how="left")
    out[IMAGE_FEATURE_COLUMNS] = (
        out[IMAGE_FEATURE_COLUMNS]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .astype(np.float32)
    )
    return out.drop(columns=["image_path"])


def _condition_matrix(df: pd.DataFrame) -> pd.DataFrame:
    values = []
    for value in df["condition_vector"].tolist():
        arr = np.asarray(value, dtype=np.float32)
        values.append(arr)
    matrix = np.vstack(values) if values else np.zeros((0, 25), dtype=np.float32)
    return pd.DataFrame(
        matrix, columns=[f"condition_{i:02d}" for i in range(matrix.shape[1])]
    )


def build_fast_feature_table(
    df: pd.DataFrame, config: Config
) -> Tuple[pd.DataFrame, Dict]:
    mode = str(config.FAST_FEATURE_MODE).lower().strip()
    frames: List[pd.DataFrame] = []
    risk_flags: List[str] = []
    allow_target_derived = bool(
        getattr(config, "ALLOW_TARGET_DERIVED_FAST_FEATURES", False)
    )

    if mode in ("image", "image+morphology", "image_morphology"):
        frames.append(load_or_extract_image_features(df, config))
    elif mode not in ("metadata", "morphology"):
        raise ValueError(
            "FAST_FEATURE_MODE must be one of: image, image+morphology, metadata"
        )

    if mode in ("image+morphology", "image_morphology", "metadata", "morphology"):
        if not allow_target_derived:
            raise ValueError(
                "Refusing target-derived fast features. Use FAST_FEATURE_MODE='image'; "
                "cell_type/condition/severity/prognosis metadata leaks weak-label targets."
            )
        risk_flags.append(
            "Morphology metadata is target-derived for weak-label rows; default image mode is preferred for legitimate accuracy."
        )
        morph = _condition_matrix(df).reset_index(drop=True)
        morph["cell_type_idx"] = df["cell_type_idx"].astype(float).to_numpy()
        frames.append(morph)

    if getattr(config, "FAST_USE_SOURCE_FEATURES", False):
        if not allow_target_derived:
            raise ValueError(
                "Refusing source/dataset fast features because they can encode dataset-label shortcuts."
            )
        risk_flags.append(
            "Source/dataset categorical features can encode dataset-label shortcuts."
        )
        frames.append(
            df[["dataset_name", "source", "label_source"]]
            .astype(str)
            .reset_index(drop=True)
        )

    if not frames:
        raise ValueError("No fast ML features were created.")

    X = pd.concat([frame.reset_index(drop=True) for frame in frames], axis=1)
    quality = {
        "feature_mode": mode,
        "n_rows": int(len(df)),
        "n_features_raw": int(X.shape[1]),
        "numeric_columns": [
            c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])
        ],
        "categorical_columns": [
            c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])
        ],
        "risk_flags": risk_flags,
        "excluded_target_derived_columns": TARGET_DERIVED_COLUMNS,
    }
    if "image_ok" in X.columns:
        quality["image_read_success_rate"] = float(X["image_ok"].mean())
    return X, quality


def _cap_split(
    df: pd.DataFrame, max_rows: Optional[int], config: Config, split_name: str
) -> pd.DataFrame:
    if max_rows is None or max_rows <= 0 or len(df) <= max_rows:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(config.SEED)
    parts = []
    for _, group in df.groupby("cancer_label", sort=True):
        take = max(1, int(round(len(group) * max_rows / len(df))))
        take = min(take, len(group))
        seed = int(rng.integers(0, 2**31 - 1))
        parts.append(group.sample(n=take, random_state=seed))
    capped = pd.concat(parts, ignore_index=True)
    if len(capped) > max_rows:
        capped = capped.sample(n=max_rows, random_state=config.SEED)
    capped = capped.sample(frac=1, random_state=config.SEED).reset_index(drop=True)
    print(
        f"  fast {split_name} cap: {len(df):,}->{len(capped):,} rows "
        f"(stratified by cancer label)"
    )
    return capped


def _make_preprocessor(numeric_cols: List[str], categorical_cols: List[str]):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=False
                            ),
                        ),
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _model_registry(config: Config) -> Tuple[Dict[str, object], Dict[str, str]]:
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.tree import DecisionTreeClassifier

    models: Dict[str, object] = {
        "decision_tree": DecisionTreeClassifier(
            max_depth=14,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=config.SEED,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=140,
            max_depth=18,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=config.SEED,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=180,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=config.SEED,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=140,
            learning_rate=0.08,
            l2_regularization=0.05,
            class_weight="balanced",
            random_state=config.SEED,
        ),
        "logistic_regression": LogisticRegression(
            max_iter=800,
            class_weight="balanced",
            n_jobs=-1,
            random_state=config.SEED,
        ),
        "linear_svm": LinearSVC(
            class_weight="balanced",
            dual="auto",
            max_iter=5000,
            random_state=config.SEED,
        ),
    }
    unavailable: Dict[str, str] = {}
    if not bool(getattr(config, "ENABLE_XGBOOST", False)):
        unavailable["xgboost"] = (
            "xgboost disabled in this runtime: the installed native wheel segfaulted "
            "during real-data fitting. Set Config.ENABLE_XGBOOST=True only after "
            "validating the local wheel/CPU runtime."
        )
        return models, unavailable

    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=160,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            num_class=config.NUM_CANCER,
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=1,
            random_state=config.SEED,
            verbosity=0,
        )
    except Exception as exc:
        unavailable["xgboost"] = f"xgboost unavailable: {exc}"
    return models, unavailable


def _align_scores(estimator, scores: Optional[np.ndarray], config: Config):
    if scores is None:
        return None
    scores = np.asarray(scores)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    classes = getattr(estimator.named_steps["classifier"], "classes_", None)
    if classes is None:
        return scores
    aligned = np.zeros((scores.shape[0], config.NUM_CANCER), dtype=np.float64)
    for col_idx, cls in enumerate(classes):
        if 0 <= int(cls) < config.NUM_CANCER and col_idx < scores.shape[1]:
            aligned[:, int(cls)] = scores[:, col_idx]
    return aligned


def _align_proba(estimator, proba: Optional[np.ndarray], config: Config):
    if proba is None:
        return None
    aligned = _align_scores(estimator, proba, config)
    if aligned is None:
        return None
    row_sum = aligned.sum(axis=1, keepdims=True)
    empty = row_sum.squeeze() <= 0
    aligned = np.divide(
        aligned,
        np.maximum(row_sum, 1e-12),
        out=np.zeros_like(aligned),
        where=row_sum > 0,
    )
    if empty.any():
        aligned[empty] = 1.0 / config.NUM_CANCER
    return aligned


def _predict_scores(estimator, X: pd.DataFrame, config: Config):
    proba = None
    scores = None
    if hasattr(estimator, "predict_proba"):
        try:
            proba = _align_proba(estimator, estimator.predict_proba(X), config)
        except Exception:
            proba = None
    if hasattr(estimator, "decision_function"):
        try:
            scores = _align_scores(estimator, estimator.decision_function(X), config)
        except Exception:
            scores = None
    return proba, scores


def _metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: Optional[np.ndarray],
    scores: Optional[np.ndarray],
    config: Config,
) -> Dict:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        classification_report,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    from . import calibration, stats

    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "support": int(len(y_true)),
        "classes_seen": [
            config.CANCER_CLASSES[i] for i in sorted(set(np.asarray(y_true).tolist()))
        ],
        "ci": stats.metrics_with_ci(
            y_true,
            y_pred,
            getattr(config, "FAST_BOOTSTRAP_RESAMPLES", config.BOOTSTRAP_RESAMPLES),
            config.CI_ALPHA,
            config.SEED,
        ),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(range(config.NUM_CANCER)),
            target_names=config.CANCER_CLASSES,
            output_dict=True,
            zero_division=0,
        ),
    }
    score_matrix = proba if proba is not None else scores
    if score_matrix is not None:
        try:
            out["roc_auc_ovr_macro"] = float(
                roc_auc_score(
                    y_true,
                    score_matrix,
                    labels=list(range(config.NUM_CANCER)),
                    multi_class="ovr",
                    average="macro",
                )
            )
        except Exception as exc:
            out["roc_auc_ovr_macro_error"] = str(exc)
    if proba is not None:
        out["ece"] = float(calibration.compute_ece(proba, y_true))
        out["mean_entropy"] = float(calibration.prediction_entropy(proba))
        try:
            out["log_loss"] = float(
                log_loss(y_true, proba, labels=list(range(config.NUM_CANCER)))
            )
        except Exception as exc:
            out["log_loss_error"] = str(exc)
    return out


def _normalization_report(
    estimator,
    X_train: pd.DataFrame,
    split_quality: Dict[str, Dict],
    numeric_cols: List[str],
    categorical_cols: List[str],
    config: Config,
) -> Dict:
    normalizer = estimator.named_steps["normalizer"]
    transformed = normalizer.transform(X_train)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=np.float64)
    try:
        feature_names = normalizer.get_feature_names_out().tolist()
    except Exception:
        feature_names = []
    return {
        "fit_policy": "preprocessor fitted on train split only; val/test only transformed",
        "feature_mode": config.FAST_FEATURE_MODE,
        "fast_feature_image_size": int(config.FAST_FEATURE_IMAGE_SIZE),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "transformed_feature_count": int(transformed.shape[1]),
        "transformed_train_mean_abs_max": float(
            np.max(np.abs(transformed.mean(axis=0))) if transformed.size else 0.0
        ),
        "transformed_train_std_min": float(
            np.min(transformed.std(axis=0)) if transformed.size else 0.0
        ),
        "transformed_train_std_max": float(
            np.max(transformed.std(axis=0)) if transformed.size else 0.0
        ),
        "feature_names": feature_names,
        "split_quality": split_quality,
    }


def _hash_dataframe_identity(df: pd.DataFrame) -> str:
    sample = "\n".join(df["image_path"].astype(str).head(5000).tolist())
    payload = f"{len(df)}\n{sample}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:12]


def _fast_sample_weights(train_df: pd.DataFrame, config: Config) -> np.ndarray:
    from .data import compute_class_weights

    class_weights = compute_class_weights(train_df, config)
    weights = class_weights[train_df["cancer_label"].astype(int).to_numpy()]
    if getattr(config, "USE_LABEL_CONFIDENCE_WEIGHTS", True):
        conf = train_df["cancer_confidence"].astype(float).to_numpy()
        conf = np.maximum(conf, float(getattr(config, "MIN_LABEL_CONFIDENCE_WEIGHT", 0.2)))
        weights = weights * conf
    mean = weights.mean() if len(weights) else 1.0
    return weights / max(float(mean), 1e-8)


def run_fast_ml_suite(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Config,
    model_names: Optional[Iterable[str]] = None,
    extra_eval_dfs: Optional[Dict[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    from joblib import dump
    from sklearn.pipeline import Pipeline

    config.create_dirs()
    for directory in (
        config.MODEL_DIR,
        config.METRICS_DIR,
        config.NORMALIZED_DATA_DIR,
    ):
        os.makedirs(directory, exist_ok=True)
    model_names = tuple(model_names or config.FAST_MODEL_NAMES)
    extra_eval_dfs = {
        name: df.reset_index(drop=True)
        for name, df in (extra_eval_dfs or {}).items()
        if df is not None and len(df)
    }

    train_df = _cap_split(
        train_df, getattr(config, "FAST_MAX_TRAIN_SAMPLES", None), config, "train"
    )
    val_df = _cap_split(
        val_df, getattr(config, "FAST_MAX_EVAL_SAMPLES", None), config, "val"
    )
    test_df = _cap_split(
        test_df, getattr(config, "FAST_MAX_EVAL_SAMPLES", None), config, "eval"
    )

    print(
        "\nfast ML suite "
        f"(mode={config.FAST_FEATURE_MODE}, train={len(train_df):,}, "
        f"val={len(val_df):,}, eval={len(test_df):,})"
    )

    X_train, q_train = build_fast_feature_table(train_df, config)
    X_val, q_val = build_fast_feature_table(val_df, config)
    X_test, q_test = build_fast_feature_table(test_df, config)
    y_train = train_df["cancer_label"].astype(int).to_numpy()
    y_val = val_df["cancer_label"].astype(int).to_numpy()
    y_test = test_df["cancer_label"].astype(int).to_numpy()
    fit_sample_weight = _fast_sample_weights(train_df, config)

    categorical_cols = [
        c for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])
    ]
    numeric_cols = [c for c in X_train.columns if c not in categorical_cols]
    X_val = X_val[X_train.columns]
    X_test = X_test[X_train.columns]
    extra_eval_tables = {}
    extra_quality = {}
    for split_name, split_df in extra_eval_dfs.items():
        X_extra, q_extra = build_fast_feature_table(split_df, config)
        extra_eval_tables[split_name] = (
            X_extra[X_train.columns],
            split_df["cancer_label"].astype(int).to_numpy(),
        )
        extra_quality[split_name] = q_extra

    models, unavailable = _model_registry(config)
    rows = []
    details: Dict[str, Dict] = {
        "split_hashes": {
            "train": _hash_dataframe_identity(train_df),
            "val": _hash_dataframe_identity(val_df),
            "eval": _hash_dataframe_identity(test_df),
            **{
                name: _hash_dataframe_identity(df)
                for name, df in extra_eval_dfs.items()
            },
        },
        "imbalance_policy": {
            "fit_sample_weight_mean": float(fit_sample_weight.mean()),
            "fit_sample_weight_min": float(fit_sample_weight.min()),
            "fit_sample_weight_max": float(fit_sample_weight.max()),
            "uses_class_weights": True,
            "uses_label_confidence": bool(
                getattr(config, "USE_LABEL_CONFIDENCE_WEIGHTS", True)
            ),
        },
        "normalization": None,
        "models": {},
    }
    best_name = None
    best_estimator = None
    best_val = -1.0

    if len(np.unique(y_train)) < 2:
        raise ValueError("fast ML training requires at least two cancer classes")

    for name in model_names:
        if name in unavailable:
            print(f"  {name}: unavailable ({unavailable[name]})")
            rows.append({"model": name, "status": "unavailable", "error": unavailable[name]})
            details["models"][name] = {"status": "unavailable", "error": unavailable[name]}
            continue
        if name not in models:
            print(f"  {name}: unknown model name")
            rows.append({"model": name, "status": "unknown"})
            details["models"][name] = {"status": "unknown"}
            continue

        estimator = Pipeline(
            [
                ("normalizer", _make_preprocessor(numeric_cols, categorical_cols)),
                ("classifier", models[name]),
            ]
        )
        start = time.time()
        try:
            estimator.fit(
                X_train,
                y_train,
                classifier__sample_weight=fit_sample_weight,
            )
        except Exception as exc:
            print(f"  {name}: failed ({exc})")
            rows.append({"model": name, "status": "failed", "error": str(exc)})
            details["models"][name] = {"status": "failed", "error": str(exc)}
            continue
        fit_seconds = time.time() - start

        val_pred = estimator.predict(X_val)
        test_pred = estimator.predict(X_test)
        val_proba, val_scores = _predict_scores(estimator, X_val, config)
        test_proba, test_scores = _predict_scores(estimator, X_test, config)
        val_metrics = _metrics(y_val, val_pred, val_proba, val_scores, config)
        test_metrics = _metrics(y_test, test_pred, test_proba, test_scores, config)

        row = {
            "model": name,
            "status": "ok",
            "fit_seconds": round(fit_seconds, 3),
            "val_macro_f1": val_metrics["macro_f1"],
            "val_balanced_acc": val_metrics["balanced_acc"],
            "eval_accuracy": test_metrics["accuracy"],
            "eval_macro_f1": test_metrics["macro_f1"],
            "eval_balanced_acc": test_metrics["balanced_acc"],
            "eval_weighted_f1": test_metrics["weighted_f1"],
            "eval_ece": test_metrics.get("ece"),
            "eval_log_loss": test_metrics.get("log_loss"),
        }
        rows.append(row)
        details["models"][name] = {
            "status": "ok",
            "fit_seconds": fit_seconds,
            "validation": val_metrics,
            "evaluation": test_metrics,
        }
        if extra_eval_tables:
            details["models"][name]["extra_evaluation"] = {}
        for split_name, (X_extra, y_extra) in extra_eval_tables.items():
            extra_pred = estimator.predict(X_extra)
            extra_proba, extra_scores = _predict_scores(estimator, X_extra, config)
            extra_metrics = _metrics(
                y_extra, extra_pred, extra_proba, extra_scores, config
            )
            row[f"{split_name}_n_eval"] = extra_metrics["support"]
            row[f"{split_name}_n_classes"] = len(extra_metrics["classes_seen"])
            row[f"{split_name}_accuracy"] = extra_metrics["accuracy"]
            row[f"{split_name}_macro_f1"] = extra_metrics["macro_f1"]
            row[f"{split_name}_balanced_acc"] = extra_metrics["balanced_acc"]
            row[f"{split_name}_weighted_f1"] = extra_metrics["weighted_f1"]
            row[f"{split_name}_ece"] = extra_metrics.get("ece")
            details["models"][name]["extra_evaluation"][split_name] = extra_metrics
        print(
            f"  {name:22s} fit={fit_seconds:6.1f}s "
            f"val macroF1={val_metrics['macro_f1']:.4f} "
            f"eval macroF1={test_metrics['macro_f1']:.4f} "
            f"balAcc={test_metrics['balanced_acc']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val:
            best_val = val_metrics["macro_f1"]
            best_name = name
            best_estimator = estimator

    cmp_df = pd.DataFrame(rows)
    comparison_path = os.path.join(config.METRICS_DIR, "fast_model_comparison.csv")
    cmp_df.to_csv(comparison_path, index=False)

    if best_estimator is not None:
        model_path = os.path.join(config.MODEL_DIR, "fast_best_model.joblib")
        preprocessor_path = os.path.join(config.MODEL_DIR, "fast_normalizer.joblib")
        dump(best_estimator, model_path)
        dump(best_estimator.named_steps["normalizer"], preprocessor_path)
        details["best_model"] = best_name
        details["best_model_path"] = model_path
        details["normalizer_path"] = preprocessor_path
        details["normalization"] = _normalization_report(
            best_estimator,
            X_train,
            {"train": q_train, "val": q_val, "eval": q_test, **extra_quality},
            numeric_cols,
            categorical_cols,
            config,
        )

        pred = best_estimator.predict(X_test)
        proba, scores = _predict_scores(best_estimator, X_test, config)
        pred_df = pd.DataFrame(
            {
                "image_path": test_df["image_path"].astype(str).to_numpy(),
                "true_label": y_test,
                "predicted": pred,
                "correct": (pred == y_test).astype(int),
            }
        )
        if proba is not None:
            for idx, cls_name in enumerate(config.CANCER_CLASSES):
                pred_df[f"prob_{cls_name}"] = proba[:, idx]
        elif scores is not None:
            for idx, cls_name in enumerate(config.CANCER_CLASSES):
                pred_df[f"score_{cls_name}"] = scores[:, idx]
        pred_path = os.path.join(config.METRICS_DIR, "fast_best_predictions.csv")
        pred_df.to_csv(pred_path, index=False)
        details["best_predictions_path"] = pred_path

    report_path = os.path.join(config.METRICS_DIR, "fast_model_metrics.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(details, handle, indent=2, default=float)
    if details.get("normalization"):
        norm_path = os.path.join(config.METRICS_DIR, "fast_normalization_report.json")
        with open(norm_path, "w", encoding="utf-8") as handle:
            json.dump(details["normalization"], handle, indent=2, default=float)
        print(f"wrote normalization report to {norm_path}")

    print(f"wrote fast model comparison to {comparison_path}")
    print(f"wrote fast model metrics to {report_path}")
    if best_name:
        print(f"best fast model: {best_name} (val macroF1={best_val:.4f})")
    return cmp_df
