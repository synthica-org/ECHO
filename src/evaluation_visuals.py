import json
import os
from glob import glob
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODEL_KINDS = {"diagnostic_variant", "cnn_baseline", "fast_ml", "neural", "baseline"}


def _ensure_dirs(out_dir: str) -> Dict[str, str]:
    paths = {
        "root": out_dir,
        "plots": os.path.join(out_dir, "plots"),
        "metrics": os.path.join(out_dir, "metrics"),
    }
    for path in paths.values():
        os.makedirs(path, exist_ok=True)
    return paths


def _read_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: str, payload):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def _numeric(series, default=np.nan):
    return pd.to_numeric(series, errors="coerce") if series is not None else default


# ---------------------------------------------------------------------------
# Option 2: per-task metrics, full-vs-yolo_cnn significance, grouped-bar plot.
# ---------------------------------------------------------------------------

# Ordered so the grouped-bar plot and per_task_metrics.csv read subtype first, then the
# four auxiliary heads that the flow density feeds.
PER_TASK_ORDER = ["cancer", "severity", "prognosis", "hema_stage", "bmp"]
# Non-derived auxiliary tasks are the only ones eligible for a contribution claim; the
# full-vs-yolo_cnn significance test is run on these.
CONTRIBUTION_CANDIDATE_TASKS = ["bmp", "hema_stage"]


def _load_task_probability_frame(variant_dir: str, task: str) -> Optional[pd.DataFrame]:
    path = os.path.join(variant_dir, f"probability_outputs_{task}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if "true_label" not in df.columns or "predicted" not in df.columns:
        return None
    return df


def _paired_macro_f1_diff_ci(
    y_true, pred_full, pred_other, n_resamples=2000, alpha=0.05, seed=42
) -> Dict[str, float]:
    """Paired bootstrap CI for macro-F1(full) - macro-F1(other) on the same samples."""
    y_true = np.asarray(y_true)
    pred_full = np.asarray(pred_full)
    pred_other = np.asarray(pred_other)
    n = len(y_true)
    labels = sorted(set(y_true.tolist()) | set(pred_full.tolist()) | set(pred_other.tolist()))

    def _mf1(a, b):
        return f1_score(a, b, labels=labels, average="macro", zero_division=0)

    point = float(_mf1(y_true, pred_full) - _mf1(y_true, pred_other))
    if n == 0:
        return {"point": point, "lower": 0.0, "upper": 0.0}
    rng = np.random.default_rng(seed)
    diffs = np.empty(int(n_resamples))
    for i in range(int(n_resamples)):
        idx = rng.integers(0, n, n)
        diffs[i] = _mf1(y_true[idx], pred_full[idx]) - _mf1(y_true[idx], pred_other[idx])
    return {
        "point": point,
        "lower": float(np.percentile(diffs, 100 * alpha / 2)),
        "upper": float(np.percentile(diffs, 100 * (1 - alpha / 2))),
    }


def build_per_task_report(
    diagnostic_metrics_dir: str,
    variants: List[str],
    out_metrics_dir: str,
    out_plots_dir: str,
    config,
    dataset_stats_path: Optional[str] = None,
) -> Dict[str, object]:
    """Aggregate the per-variant per-head probability files into:

    * ``per_task_metrics.csv`` -- one row per (task, variant) with macro-F1,
      balanced accuracy, bootstrap CI, and support.
    * ``aux_significance.json`` -- full-vs-yolo_cnn paired significance on the
      non-derived auxiliary tasks (BMP, hema-stage), plus a subtype reverse-leak check.
    * a grouped-bar macro-F1 plot across the five tasks.
    """
    from . import stats

    os.makedirs(out_metrics_dir, exist_ok=True)
    os.makedirs(out_plots_dir, exist_ok=True)

    task_num_classes = {
        "cancer": config.NUM_CANCER,
        "severity": config.NUM_SEVERITY,
        "prognosis": config.NUM_PROGNOSIS,
        "hema_stage": config.NUM_HEMA,
        "bmp": config.NUM_BMP,
    }

    # frames[(task, variant)] -> probability dataframe
    frames: Dict[Tuple[str, str], pd.DataFrame] = {}
    rows: List[Dict[str, object]] = []
    for task in PER_TASK_ORDER:
        labels = list(range(task_num_classes[task]))
        for variant in variants:
            variant_dir = os.path.join(diagnostic_metrics_dir, variant)
            df = _load_task_probability_frame(variant_dir, task)
            if df is None or not len(df):
                continue
            frames[(task, variant)] = df
            y_true = df["true_label"].to_numpy()
            y_pred = df["predicted"].to_numpy()
            ci = stats.metrics_with_ci(
                y_true, y_pred,
                getattr(config, "BOOTSTRAP_RESAMPLES", 2000),
                getattr(config, "CI_ALPHA", 0.05),
                getattr(config, "SEED", 42),
                labels=labels,
            )
            rows.append({
                "task": task,
                "variant": variant,
                "macro_f1": round(ci["macro_f1"]["point"], 6),
                "balanced_acc": round(ci["balanced_accuracy"]["point"], 6),
                "ci_low": round(ci["macro_f1"]["lower"], 6),
                "ci_high": round(ci["macro_f1"]["upper"], 6),
                "support": int(len(df)),
            })

    per_task_df = pd.DataFrame(rows, columns=[
        "task", "variant", "macro_f1", "balanced_acc", "ci_low", "ci_high", "support",
    ])
    per_task_path = os.path.join(out_metrics_dir, "per_task_metrics.csv")
    per_task_df.to_csv(per_task_path, index=False)

    # Which non-derived aux tasks are eligible for a contribution claim.
    eligible_tasks = None
    if dataset_stats_path and os.path.exists(dataset_stats_path):
        audit = (_read_json(dataset_stats_path) or {}).get("label_independence_audit", {})
        eligible_tasks = set(audit.get("eligible_tasks", []))

    significance = _build_aux_significance(
        frames, config, eligible_tasks, out_metrics_dir
    )

    plot_path = os.path.join(out_plots_dir, "per_task_macro_f1.png")
    _plot_per_task_grouped_bars(per_task_df, variants, plot_path)

    return {
        "per_task_metrics_csv": per_task_path,
        "aux_significance_json": os.path.join(out_metrics_dir, "aux_significance.json"),
        "plot": plot_path,
        "significance": significance,
    }


def _build_aux_significance(frames, config, eligible_tasks, out_metrics_dir) -> Dict:
    from . import stats

    payload: Dict[str, object] = {
        "comparison": "full_vs_yolo_cnn",
        "tasks": {},
        "reverse_leakage_check": {},
        "notes": (
            "Significance is only meaningful on non-derived auxiliary tasks. Severity "
            "and prognosis are deterministic functions of subtype and are excluded."
        ),
    }
    seed = getattr(config, "SEED", 42)
    n_boot = getattr(config, "BOOTSTRAP_RESAMPLES", 2000)
    alpha = getattr(config, "CI_ALPHA", 0.05)

    contribution_tasks = []
    for task in CONTRIBUTION_CANDIDATE_TASKS:
        full = frames.get((task, "full"))
        yolo = frames.get((task, "yolo_cnn"))
        if full is None or yolo is None:
            payload["tasks"][task] = {"status": "missing_variant"}
            continue
        if len(full) != len(yolo):
            payload["tasks"][task] = {"status": "length_mismatch"}
            continue
        y_true = full["true_label"].to_numpy()
        if not np.array_equal(y_true, yolo["true_label"].to_numpy()):
            payload["tasks"][task] = {"status": "unpaired_true_labels"}
            continue
        pred_full = full["predicted"].to_numpy()
        pred_yolo = yolo["predicted"].to_numpy()
        mcnemar = stats.mcnemar_test(y_true, pred_full, pred_yolo)
        diff_ci = _paired_macro_f1_diff_ci(
            y_true, pred_full, pred_yolo, n_boot, alpha, seed
        )
        derived = (eligible_tasks is not None) and (task not in eligible_tasks)
        p_value = float(mcnemar["p_value"])
        significant = (p_value < alpha) and (diff_ci["point"] > 0)
        claim_supported = bool(significant and not derived)
        if claim_supported:
            contribution_tasks.append(task)
        payload["tasks"][task] = {
            "status": "ok",
            "n": int(len(y_true)),
            "mcnemar": mcnemar,
            "p_value": p_value,
            "macro_f1_diff_full_minus_yolo": diff_ci,
            "derived_from_subtype": bool(derived) if eligible_tasks is not None else None,
            "significant": bool(significant),
            "contribution_claim_supported": claim_supported,
        }

    # Reverse-leak guard: full must NOT beat yolo_cnn on subtype.
    full_c = frames.get(("cancer", "full"))
    yolo_c = frames.get(("cancer", "yolo_cnn"))
    if full_c is not None and yolo_c is not None:
        labels = list(range(config.NUM_CANCER))
        f_mf1 = f1_score(
            full_c["true_label"], full_c["predicted"],
            labels=labels, average="macro", zero_division=0,
        )
        y_mf1 = f1_score(
            yolo_c["true_label"], yolo_c["predicted"],
            labels=labels, average="macro", zero_division=0,
        )
        diff_ci = None
        if len(full_c) == len(yolo_c) and np.array_equal(
            full_c["true_label"].to_numpy(), yolo_c["true_label"].to_numpy()
        ):
            diff_ci = _paired_macro_f1_diff_ci(
                full_c["true_label"].to_numpy(),
                full_c["predicted"].to_numpy(),
                yolo_c["predicted"].to_numpy(),
                n_boot, alpha, seed,
            )
        # Red flag only if the improvement is significant (CI excludes 0), not on point noise.
        red_flag = bool(diff_ci is not None and diff_ci["lower"] > 0)
        payload["reverse_leakage_check"] = {
            "subtype_macro_f1_full": round(float(f_mf1), 6),
            "subtype_macro_f1_yolo_cnn": round(float(y_mf1), 6),
            "macro_f1_diff_full_minus_yolo": diff_ci,
            "red_flag_full_beats_yolo_cnn": red_flag,
            "action": (
                "STOP: 'full' significantly beats 'yolo_cnn' on subtype -- possible "
                "reverse leakage; investigate before reporting."
                if red_flag else
                "ok: 'full' subtype macro-F1 within noise of 'yolo_cnn'."
            ),
        }
        if red_flag:
            print(
                "\n*** REVERSE-LEAKAGE RED FLAG *** 'full' subtype macro-F1 "
                f"({f_mf1:.4f}) significantly exceeds 'yolo_cnn' ({y_mf1:.4f}). "
                "STOP and investigate before making any claim."
            )

    payload["contribution_claim_tasks"] = contribution_tasks
    _write_json(os.path.join(out_metrics_dir, "aux_significance.json"), payload)
    return payload


def _plot_per_task_grouped_bars(per_task_df: pd.DataFrame, variants: List[str], path: str):
    if per_task_df.empty:
        _placeholder(path, "Per-task macro-F1", "no per-task metrics available")
        return
    tasks = [t for t in PER_TASK_ORDER if t in set(per_task_df["task"])]
    variants = [v for v in variants if v in set(per_task_df["variant"])]
    x = np.arange(len(tasks))
    width = 0.8 / max(len(variants), 1)
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, variant in enumerate(variants):
        vals = []
        for task in tasks:
            sel = per_task_df[
                (per_task_df["task"] == task) & (per_task_df["variant"] == variant)
            ]
            vals.append(float(sel["macro_f1"].iloc[0]) if len(sel) else 0.0)
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=variant)
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, rotation=20)
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0, 1)
    ax.set_title("Per-task macro-F1 by variant")
    ax.legend(title="variant")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def _model_rows(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty or "kind" not in summary:
        return pd.DataFrame()
    rows = summary[summary["kind"].astype(str).isin(MODEL_KINDS)].copy()
    if "status" in rows:
        rows = rows[rows["status"].fillna("ok").astype(str).eq("ok")]
    return rows


def validate_probability_frame(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    errors, warnings = [], []
    required = {"true_label", "predicted"}
    missing = sorted(required - set(df.columns))
    if missing:
        errors.append(f"missing required columns: {missing}")
    prob_cols = [c for c in df.columns if str(c).startswith("prob_")]
    if not prob_cols:
        warnings.append("no probability columns found; AUROC/log-loss cannot be audited")
    if prob_cols:
        probs = df[prob_cols].apply(pd.to_numeric, errors="coerce")
        if probs.isna().any().any():
            errors.append("probability columns contain non-numeric values")
        row_sums = probs.sum(axis=1)
        bad = (~np.isfinite(row_sums)) | (np.abs(row_sums - 1.0) > 1e-3)
        if bool(bad.any()):
            warnings.append(
                f"{int(bad.sum())} probability rows do not sum to one within tolerance"
            )
    return errors, warnings


def compute_probability_metrics(df: pd.DataFrame, class_labels: List[int]) -> Dict[str, object]:
    errors, warnings = validate_probability_frame(df)
    if errors:
        raise ValueError("; ".join(errors))
    y_true = df["true_label"].astype(int).to_numpy()
    y_pred = df["predicted"].astype(int).to_numpy()
    out = {
        "n": int(len(df)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(df) else None,
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=class_labels, average="macro", zero_division=0)
        )
        if len(df)
        else None,
        "micro_f1": float(
            f1_score(y_true, y_pred, labels=class_labels, average="micro", zero_division=0)
        )
        if len(df)
        else None,
        "weighted_f1": float(
            f1_score(
                y_true, y_pred, labels=class_labels, average="weighted", zero_division=0
            )
        )
        if len(df)
        else None,
        "precision_macro": float(
            precision_score(
                y_true, y_pred, labels=class_labels, average="macro", zero_division=0
            )
        )
        if len(df)
        else None,
        "recall_macro": float(
            recall_score(
                y_true, y_pred, labels=class_labels, average="macro", zero_division=0
            )
        )
        if len(df)
        else None,
        "warnings": warnings,
    }
    prob_cols = [c for c in df.columns if str(c).startswith("prob_")]
    if prob_cols:
        probs = df[prob_cols].to_numpy(dtype=float)
        try:
            present = sorted(set(y_true.tolist()))
            if len(class_labels) == 2 and probs.shape[1] == 2:
                out["auroc_ovr_macro"] = float(roc_auc_score(y_true, probs[:, 1]))
            elif len(present) >= 2:
                out["auroc_ovr_macro"] = float(
                    roc_auc_score(
                        y_true,
                        probs,
                        labels=class_labels,
                        multi_class="ovr",
                        average="macro",
                    )
                )
            else:
                out["auroc_ovr_macro"] = None
                out["warnings"].append("AUROC blocked: fewer than two true classes present")
        except Exception as exc:
            out["auroc_ovr_macro"] = None
            out["warnings"].append(f"AUROC blocked: {exc}")
    return out


def class_frequency_counts(
    df: pd.DataFrame, class_names: List[str], model: str, scope: str
) -> pd.DataFrame:
    rows = []
    true_counts = df["true_label"].astype(int).value_counts().to_dict()
    pred_counts = df["predicted"].astype(int).value_counts().to_dict()
    for idx, name in enumerate(class_names):
        rows.append(
            {
                "model": model,
                "scope": scope,
                "class_index": idx,
                "class_name": name,
                "ground_truth_count": int(true_counts.get(idx, 0)),
                "predicted_count": int(pred_counts.get(idx, 0)),
                "total_rows": int(len(df)),
                "epoch_scope": "final_eval_only",
            }
        )
    return pd.DataFrame(rows)


def _plot_grouped_counts(df: pd.DataFrame, path: str, title: str, value_col: str):
    if df.empty:
        _placeholder(path, title, "No frequency rows available.")
        return path
    pivot = df.pivot_table(
        index="model", columns="class_name", values=value_col, aggfunc="sum", fill_value=0
    )
    fig, ax = plt.subplots(figsize=(max(10, len(pivot) * 1.2), 6))
    pivot.plot(kind="bar", ax=ax, width=0.8)
    ax.set_title(title)
    ax.set_ylabel("Count")
    ax.set_xlabel("Model")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(title="Class", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def _placeholder(path: str, title: str, message: str):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.02, 0.62, message, ha="left", va="center", wrap=True, fontsize=12)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def _bar_plot(df: pd.DataFrame, path: str, title: str, metrics: List[str]):
    metrics = [m for m in metrics if m in df.columns]
    if df.empty or not metrics:
        _placeholder(path, title, "No comparable metric rows available.")
        return path
    label_col = next(
        (c for c in ("model", "ablation_id", "variant", "classifier", "class", "config") if c in df.columns),
        None,
    )
    if label_col is None:
        df = df.copy()
        df["model"] = df.index.astype(str)
        label_col = "model"
    plot_df = df.set_index(label_col)[metrics].apply(pd.to_numeric, errors="coerce")
    fig, ax = plt.subplots(figsize=(max(10, len(plot_df) * 1.2), 6))
    plot_df.plot(kind="bar", ax=ax, width=0.8)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.set_ylabel("Metric value")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def _line_metric_plot(histories: pd.DataFrame, path: str, title: str, cols: List[str]):
    if histories.empty:
        _placeholder(
            path,
            title,
            "Blocked: no per-epoch history CSV/JSON files were found for these models.",
        )
        return path
    fig, ax = plt.subplots(figsize=(12, 7))
    for model, part in histories.groupby("model"):
        part = part.sort_values("epoch")
        for col in cols:
            if col in part and part[col].notna().any():
                ax.plot(part["epoch"], part[col], marker="o", linewidth=1.8, label=f"{model} {col}")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Metric")
    ax.set_ylim(0, 1)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def discover_artifacts(results_dir: str, exclude_dir: Optional[str] = None) -> Dict[str, object]:
    patterns = {
        "metric_csv": os.path.join(results_dir, "**", "*.csv"),
        "metric_json": os.path.join(results_dir, "**", "*.json"),
        "plots": os.path.join(results_dir, "**", "*.png"),
        "checkpoints": os.path.join(results_dir, "**", "*.pth"),
        "classical_models": os.path.join(results_dir, "**", "*.pkl"),
    }
    exclude_abs = os.path.abspath(exclude_dir) if exclude_dir else None
    out = {}
    for key, pattern in patterns.items():
        items = sorted(glob(pattern, recursive=True))
        if exclude_abs:
            items = [
                item for item in items
                if not os.path.abspath(item).startswith(exclude_abs + os.sep)
            ]
        out[key] = items
    return out


def _load_summary(results_dir: str, suite: str) -> pd.DataFrame:
    path = os.path.join(results_dir, "metrics", f"{suite}_summary.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def _class_names_from_probability(df: pd.DataFrame) -> List[str]:
    names = [c.replace("prob_", "", 1) for c in df.columns if str(c).startswith("prob_")]
    return names or []


def _load_probability_outputs(results_dir: str) -> Dict[str, Tuple[str, pd.DataFrame]]:
    out = {}
    for path in glob(os.path.join(results_dir, "metrics", "**", "probability_outputs.csv"), recursive=True):
        rel = os.path.relpath(path, os.path.join(results_dir, "metrics"))
        parts = rel.split(os.sep)
        if len(parts) >= 3 and parts[0] == "diagnostic":
            model = parts[1]
        else:
            model = "main"
        out[model] = (path, pd.read_csv(path))
    return out


def _load_histories(results_dir: str) -> pd.DataFrame:
    rows = []
    for path in glob(os.path.join(results_dir, "metrics", "**", "training_history.csv"), recursive=True):
        df = pd.read_csv(path)
        if "model" not in df:
            rel = os.path.relpath(path, os.path.join(results_dir, "metrics"))
            parts = rel.split(os.sep)
            df["model"] = parts[1] if len(parts) > 2 and parts[0] == "diagnostic" else parts[0]
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _load_weight_stats(results_dir: str) -> pd.DataFrame:
    rows = []
    for path in glob(os.path.join(results_dir, "metrics", "**", "cnn_weight_stats_by_epoch.csv"), recursive=True):
        df = pd.read_csv(path)
        if "model" not in df:
            rel = os.path.relpath(path, os.path.join(results_dir, "metrics"))
            parts = rel.split(os.sep)
            df["model"] = parts[1] if len(parts) > 2 and parts[0] == "diagnostic" else parts[0]
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _plot_overfitting(histories: pd.DataFrame, summary: pd.DataFrame, paths: Dict[str, str], blockers: List[str]) -> List[str]:
    written = []
    out = os.path.join(paths["plots"], "overfitting_gap_all_models.png")
    if histories.empty:
        _placeholder(out, "Overfitting Gap Across Models", "Blocked: per-epoch training histories are unavailable for this result directory.")
        blockers.append("Per-epoch overfitting plot blocked for existing artifacts: no training_history.csv files found.")
    else:
        work = histories.copy()
        work["acc_gap"] = _numeric(work.get("train_acc")) - _numeric(work.get("val_acc"))
        work["f1_gap"] = _numeric(work.get("train_f1")) - _numeric(work.get("val_f1", work.get("val_macro_f1")))
        fig, ax = plt.subplots(figsize=(12, 7))
        for model, part in work.groupby("model"):
            part = part.sort_values("epoch")
            ax.plot(part["epoch"], part["acc_gap"], marker="o", label=f"{model} acc gap")
        ax.axhline(0.10, color="orange", linestyle="--", linewidth=1, label="10% gap")
        ax.set_title("Train-Validation Accuracy Gap")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Train - validation accuracy")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out, dpi=220, bbox_inches="tight")
        plt.close(fig)
    written.append(out)

    per_model = os.path.join(paths["plots"], "overfitting_gap_by_model.png")
    if histories.empty:
        _placeholder(per_model, "Per-Model Overfitting Diagnostics", "Blocked: no per-epoch history available.")
    else:
        _line_metric_plot(histories, per_model, "Per-Model Train/Validation Metrics", ["train_acc", "val_acc", "train_f1", "val_f1", "val_macro_f1"])
    written.append(per_model)

    rows = _model_rows(summary)
    summary_rows = []
    for _, row in rows.iterrows():
        train_acc = pd.to_numeric(pd.Series([row.get("last_train_acc")]), errors="coerce").iloc[0]
        val_acc = pd.to_numeric(pd.Series([row.get("last_val_acc")]), errors="coerce").iloc[0]
        eval_acc = pd.to_numeric(pd.Series([row.get("eval_accuracy", row.get("accuracy"))]), errors="coerce").iloc[0]
        summary_rows.append(
            {
                "model": row.get("model"),
                "kind": row.get("kind"),
                "last_train_acc": train_acc,
                "last_val_acc": val_acc,
                "eval_accuracy": eval_acc,
                "train_val_acc_gap": train_acc - val_acc if np.isfinite(train_acc) and np.isfinite(val_acc) else np.nan,
                "val_eval_acc_gap": val_acc - eval_acc if np.isfinite(val_acc) and np.isfinite(eval_acc) else np.nan,
                "last_overfit_score": row.get("last_overfit_score"),
            }
        )
    gap_df = pd.DataFrame(summary_rows)
    gap_path = os.path.join(paths["metrics"], "train_val_test_gap_summary.csv")
    gap_df.to_csv(gap_path, index=False)
    _write_json(os.path.join(paths["metrics"], "train_val_test_gap_summary.json"), gap_df.to_dict(orient="records"))
    return written


def _plot_cnn_weights(weight_stats: pd.DataFrame, paths: Dict[str, str], blockers: List[str]) -> List[str]:
    written = []
    stats_csv = os.path.join(paths["metrics"], "cnn_weight_stats_by_epoch.csv")
    stats_json = os.path.join(paths["metrics"], "cnn_weight_stats_by_epoch.json")
    weight_stats.to_csv(stats_csv, index=False)
    _write_json(stats_json, weight_stats.to_dict(orient="records"))
    if weight_stats.empty:
        blockers.append("CNN weight impact blocked for existing artifacts: per-epoch CNN weight stats/checkpoints are missing.")
        out = os.path.join(paths["plots"], "cnn_weight_impact_all_cnn_models_summary.png")
        _placeholder(out, "CNN Weight Impact Summary", "Blocked: no per-epoch CNN weight statistics were found. Future training now exports cnn_weight_stats_by_epoch.csv.")
        written.append(out)
        return written
    for model, part in weight_stats.groupby("model"):
        layers = list(part["layer"].drop_duplicates())[:6]
        fig, axes = plt.subplots(len(layers), 1, figsize=(12, max(4, 2.6 * len(layers))), sharex=True)
        if len(layers) == 1:
            axes = [axes]
        for ax, layer in zip(axes, layers):
            lp = part[part["layer"] == layer].sort_values("epoch")
            mean = lp["weight_mean"].astype(float)
            std = lp["weight_std"].astype(float)
            epoch = lp["epoch"].astype(int)
            ax.plot(epoch, mean, color="blue", linewidth=1.8, label="Mean")
            ax.fill_between(epoch, mean - std, mean + std, color="blue", alpha=0.28, label="+/-1 Std Dev")
            ax.set_title(layer)
            ax.set_ylabel("Weight value")
            ax.grid(alpha=0.25)
            ax.legend(loc="best", fontsize=8)
        axes[-1].set_xlabel("Epoch")
        fig.tight_layout()
        out = os.path.join(paths["plots"], f"cnn_weight_impact_{model}.png")
        fig.savefig(out, dpi=220, bbox_inches="tight")
        plt.close(fig)
        written.append(out)
    summary = os.path.join(paths["plots"], "cnn_weight_impact_all_cnn_models_summary.png")
    fig, ax = plt.subplots(figsize=(12, 7))
    aggregate = weight_stats.groupby(["model", "epoch"], as_index=False)["weight_std"].mean()
    for model, part in aggregate.groupby("model"):
        ax.plot(part["epoch"], part["weight_std"], marker="o", label=model)
    ax.set_title("Mean CNN Weight Std Across Layers")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean layer std")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(summary, dpi=220, bbox_inches="tight")
    plt.close(fig)
    written.append(summary)
    return written


def generate_evaluation_report(
    results_dir: str,
    out_dir: str,
    suite: str = "full50",
    paper_dir: Optional[str] = None,
) -> Dict[str, object]:
    from .config import Config

    paths = _ensure_dirs(out_dir)
    paper_dir = paper_dir or os.path.join(results_dir, "paper")
    artifacts = discover_artifacts(results_dir, exclude_dir=out_dir)
    summary = _load_summary(results_dir, suite)
    rows = _model_rows(summary)
    histories = _load_histories(results_dir)
    weight_stats = _load_weight_stats(results_dir)
    probability = _load_probability_outputs(results_dir)
    blockers: List[str] = []
    warnings: List[str] = []
    generated: List[str] = []

    audit_rows = []
    for key, items in artifacts.items():
        for item in items:
            audit_rows.append({"artifact_type": key, "path": item, "status": "already_completed"})
    audit_df = pd.DataFrame(audit_rows)
    audit_path = os.path.join(paths["metrics"], "artifact_audit.csv")
    audit_df.to_csv(audit_path, index=False)
    _write_json(os.path.join(paths["metrics"], "artifact_audit.json"), audit_df.to_dict(orient="records"))

    final = rows.copy()
    if not final.empty:
        for source, target in [
            ("accuracy", "eval_accuracy"),
            ("macro_f1", "eval_macro_f1"),
            ("balanced_acc", "eval_balanced_acc"),
        ]:
            if target in final:
                final[target] = final[target].fillna(final[source] if source in final else np.nan)
        if "eval_auroc" not in final:
            final["eval_auroc"] = final.get("auroc_ovr_macro", np.nan)
    final_metrics_cols = [
        c for c in [
            "model", "kind", "eval_accuracy", "eval_macro_f1", "eval_balanced_acc",
            "eval_auroc", "eval_weighted_f1", "eval_ece", "eval_log_loss",
            "last_train_acc", "last_val_acc", "last_val_macro_f1", "last_overfit_score",
        ] if c in final
    ]
    final_out = final[final_metrics_cols] if final_metrics_cols else pd.DataFrame()
    final_csv = os.path.join(paths["metrics"], "final_metrics_all_models.csv")
    final_json = os.path.join(paths["metrics"], "final_metrics_all_models.json")
    generated.extend([final_csv, final_json])
    final_bar = os.path.join(paths["plots"], "final_metrics_all_models_bar.png")

    generated.append(_line_metric_plot(histories, os.path.join(paths["plots"], "accuracy_all_models_over_epochs.png"), "Accuracy Over Epochs", ["train_acc", "val_acc", "test_acc"]))
    generated.append(_line_metric_plot(histories, os.path.join(paths["plots"], "f1_all_models_over_epochs.png"), "F1 Over Epochs", ["train_f1", "val_f1", "val_macro_f1", "test_f1"]))
    generated.append(_line_metric_plot(histories, os.path.join(paths["plots"], "auroc_all_models_over_epochs.png"), "AUROC Over Epochs", ["train_auroc", "val_auroc", "test_auroc"]))
    generated.append(_line_metric_plot(histories, os.path.join(paths["plots"], "train_val_test_accuracy_all_models.png"), "Train/Validation/Test Accuracy", ["train_acc", "val_acc", "test_acc"]))
    if histories.empty:
        blockers.append("Accuracy/F1/AUROC over-epoch plots are placeholders for existing artifacts because training_history.csv was not previously exported.")

    freq_parts = []
    prob_metric_rows = []
    class_names = []
    for model, (path, df) in probability.items():
        class_names = _class_names_from_probability(df) or class_names
        labels = list(range(len(class_names)))
        prob_metric = compute_probability_metrics(df, labels)
        prob_metric["model"] = model
        prob_metric["source_path"] = path
        prob_metric_rows.append(prob_metric)
        freq_parts.append(class_frequency_counts(df, class_names, model, "final_eval"))
        for warning in prob_metric.get("warnings", []):
            warnings.append(f"{model}: {warning}")
    if class_names and list(class_names) != list(Config.CANCER_CLASSES):
        warnings.append(
            f"Existing probability outputs use classes {class_names}, but current Config.CANCER_CLASSES is {Config.CANCER_CLASSES}; regenerate full50 before paper claims."
        )
    if prob_metric_rows and not final_out.empty:
        prob_df = pd.DataFrame(prob_metric_rows)[
            ["model", "auroc_ovr_macro", "macro_f1", "micro_f1", "weighted_f1", "precision_macro", "recall_macro"]
        ].rename(
            columns={
                "auroc_ovr_macro": "eval_auroc",
                "macro_f1": "recomputed_macro_f1",
                "micro_f1": "recomputed_micro_f1",
                "weighted_f1": "recomputed_weighted_f1",
                "precision_macro": "recomputed_precision_macro",
                "recall_macro": "recomputed_recall_macro",
            }
        )
        final_out = final_out.merge(prob_df, on="model", how="left", suffixes=("", "_recomputed"))
        if "eval_auroc_recomputed" in final_out:
            final_out["eval_auroc"] = final_out["eval_auroc"].fillna(
                final_out["eval_auroc_recomputed"]
            )
            final_out = final_out.drop(columns=["eval_auroc_recomputed"])
    final_out.to_csv(final_csv, index=False)
    _write_json(final_json, final_out.to_dict(orient="records"))
    generated.append(_bar_plot(final_out, final_bar, "Final Metrics Across Models", [c for c in ["eval_accuracy", "eval_macro_f1", "eval_balanced_acc", "eval_auroc"] if c in final_out]))
    freq = pd.concat(freq_parts, ignore_index=True) if freq_parts else pd.DataFrame()
    freq_csv = os.path.join(paths["metrics"], "classification_frequency_counts.csv")
    freq_json = os.path.join(paths["metrics"], "classification_frequency_counts.json")
    freq.to_csv(freq_csv, index=False)
    _write_json(freq_json, freq.to_dict(orient="records"))
    generated.extend([freq_csv, freq_json])
    if not freq.empty and set(freq["epoch_scope"]) == {"final_eval_only"}:
        blockers.append("Classification frequency counts are final-eval only for existing artifacts; no per-epoch prediction logs exist to count across all 50 epochs.")
    generated.append(_plot_grouped_counts(freq, os.path.join(paths["plots"], "classification_frequency_by_model.png"), "Predicted Class Frequencies By Model", "predicted_count"))
    generated.append(_plot_grouped_counts(freq, os.path.join(paths["plots"], "classification_frequency_all_models_grouped.png"), "Ground Truth Class Frequencies By Model", "ground_truth_count"))
    if freq.empty:
        _placeholder(os.path.join(paths["plots"], "classification_frequency_all_models_stacked.png"), "Stacked Classification Frequencies", "No probability output files available.")
    else:
        pivot = freq.pivot_table(index="model", columns="class_name", values="predicted_count", aggfunc="sum", fill_value=0)
        fig, ax = plt.subplots(figsize=(max(10, len(pivot) * 1.2), 6))
        pivot.plot(kind="bar", stacked=True, ax=ax)
        ax.set_title("Stacked Predicted Class Frequencies")
        ax.set_ylabel("Predicted count")
        ax.tick_params(axis="x", rotation=35)
        ax.legend(title="Class", bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout()
        stacked = os.path.join(paths["plots"], "classification_frequency_all_models_stacked.png")
        fig.savefig(stacked, dpi=220, bbox_inches="tight")
        plt.close(fig)
    generated.append(os.path.join(paths["plots"], "classification_frequency_all_models_stacked.png"))

    generated.extend(_plot_overfitting(histories, summary, paths, blockers))
    overfit_md = os.path.join(paths["root"], "overfitting_analysis_report.md")
    with open(overfit_md, "w", encoding="utf-8") as handle:
        handle.write("# Overfitting Analysis Report\n\n")
        handle.write("Per-epoch train/validation gaps are plotted when `training_history.csv` exists.\n\n")
        if histories.empty:
            handle.write("Blocked for existing artifacts: no per-epoch history was exported in the source run.\n\n")
        gap_path = os.path.join(paths["metrics"], "train_val_test_gap_summary.csv")
        handle.write(f"Summary table: `{gap_path}`\n")
    generated.append(overfit_md)
    generated.extend(_plot_cnn_weights(weight_stats, paths, blockers))

    classifiers = summary[summary.get("kind", pd.Series(dtype=str)).astype(str).eq("fast_ml")].copy() if not summary.empty else pd.DataFrame()
    classifier_csv = os.path.join(paths["metrics"], "classifier_metrics.csv")
    classifier_json = os.path.join(paths["metrics"], "classifier_metrics.json")
    classifiers.to_csv(classifier_csv, index=False)
    _write_json(classifier_json, classifiers.to_dict(orient="records"))
    generated.extend([classifier_csv, classifier_json])
    for metric, filename, title in [
        ("eval_accuracy", "classifier_accuracy_comparison.png", "Classifier Accuracy"),
        ("eval_macro_f1", "classifier_f1_comparison.png", "Classifier Macro-F1"),
        ("eval_auroc", "classifier_auroc_comparison.png", "Classifier AUROC"),
    ]:
        generated.append(_bar_plot(classifiers, os.path.join(paths["plots"], filename), title, [metric] if metric in classifiers else []))
    cm_path = os.path.join(paths["plots"], "classifier_confusion_matrices.png")
    _placeholder(cm_path, "Classifier Confusion Matrices", "Blocked: fast-ML per-model predictions/confusion matrices were not exported for every classifier in existing artifacts.")
    generated.append(cm_path)

    c2 = os.path.join(paper_dir, "c2", "metrics", "ablation_table.csv")
    if os.path.exists(c2):
        ab = pd.read_csv(c2)
    else:
        ab = pd.DataFrame()
        blockers.append("Component ablation plots blocked: paper/c2/metrics/ablation_table.csv not found in this result directory.")
    ab_csv = os.path.join(paths["metrics"], "component_ablation_results.csv")
    ab_json = os.path.join(paths["metrics"], "component_ablation_results.json")
    ab.to_csv(ab_csv, index=False)
    _write_json(ab_json, ab.to_dict(orient="records"))
    generated.extend([ab_csv, ab_json])
    for metric, filename in [
        ("accuracy", "component_ablation_accuracy_comparison.png"),
        ("macro_f1", "component_ablation_f1_comparison.png"),
        ("auroc_ovr_macro", "component_ablation_auroc_comparison.png"),
    ]:
        generated.append(_bar_plot(ab.rename(columns={"macro_f1": "macro_f1"}), os.path.join(paths["plots"], filename), metric.replace("_", " ").title(), [metric] if metric in ab else []))
    generated.append(_bar_plot(ab, os.path.join(paths["plots"], "architecture_component_impact_summary.png"), "Architecture Component Impact Summary", [c for c in ["accuracy", "macro_f1", "balanced_acc"] if c in ab]))

    mc_path = os.path.join(paths["plots"], "multi_classifier_improvement.png")
    generated.append(_bar_plot(final_out, mc_path, "Single/Ensemble/Classifier Comparison", [c for c in ["eval_accuracy", "eval_macro_f1"] if c in final_out]))
    inverse_path = os.path.join(paths["plots"], "inverse_pipeline_behavior.png")
    latent = os.path.join(paper_dir, "c5", "metrics", "latent_separation.csv")
    if os.path.exists(latent):
        latent_df = pd.read_csv(latent)
        numeric_cols = [
            c for c in latent_df.columns if pd.to_numeric(latent_df[c], errors="coerce").notna().any()
        ]
        if numeric_cols:
            plot_df = latent_df.copy()
            plot_df["model"] = plot_df.get("class", plot_df.index.astype(str))
            metric = numeric_cols[-1]
            generated.append(_bar_plot(plot_df.rename(columns={metric: "value"}), inverse_path, "Inverse Pipeline Latent Evidence", ["value"]))
        else:
            _placeholder(inverse_path, "Inverse Pipeline Behavior", "C5 latent file exists, but no numeric metric column could be plotted.")
            warnings.append("C5 latent separation file had no numeric metric column for inverse plot.")
            generated.append(inverse_path)
    else:
        _placeholder(inverse_path, "Inverse Pipeline Behavior", "Blocked: C5 latent separation metrics are missing.")
        blockers.append("Inverse behavior plot blocked: C5 latent separation metrics missing.")
        generated.append(inverse_path)
    bio_csv = os.path.join(paths["metrics"], "biological_reasoning_metrics.csv")
    pd.DataFrame(prob_metric_rows).to_csv(bio_csv, index=False)
    generated.append(bio_csv)
    bio_md = os.path.join(paths["root"], "biological_reasoning_evidence_examples.md")
    with open(bio_md, "w", encoding="utf-8") as handle:
        handle.write("# Biological Reasoning Evidence Examples\n\n")
        handle.write(
            "This file intentionally records only auditable model evidence. Existing artifacts provide "
            "probability metrics, Grad-CAM/C7 artifacts when present, and C5 latent separation when supplied. "
            "They do not prove biological reasoning by themselves; use them as evidence tables/figures, not as unsupported claims.\n\n"
        )
        handle.write(f"Metric evidence table: `{bio_csv}`\n")
    generated.append(bio_md)
    multi_md = os.path.join(paths["root"], "multi_classifier_inverse_reasoning_report.md")
    with open(multi_md, "w", encoding="utf-8") as handle:
        handle.write("# Multi-Classifier, Inverse, And Reasoning Report\n\n")
        handle.write("Multi-classifier comparison is operationalized as comparing diagnostic variants, CNN baselines, and fast-ML classifiers on the same exported eval metrics when available.\n\n")
        handle.write("Inverse behavior is operationalized through C5 latent separation metrics and the inverse behavior plot when C5 artifacts are supplied.\n\n")
        handle.write("Blocked items are listed in `evaluation_summary.json` and the main report.\n")
    generated.append(multi_md)

    dataset_stats = _read_json(os.path.join(results_dir, "metrics", "dataset_stats.json")) or {}
    expected_classes = dataset_stats.get("classes", [])
    if probability and class_names and expected_classes and list(class_names) != list(expected_classes):
        warnings.append(
            f"Probability outputs use classes {class_names}, but dataset_stats reports {expected_classes}; regenerate after current class-scope fixes before paper claims."
        )

    report = {
        "results_dir": results_dir,
        "out_dir": out_dir,
        "suite": suite,
        "paper_dir": paper_dir,
        "audit": {
            "pipelines": sorted(rows.loc[rows["kind"].astype(str).eq("diagnostic_variant"), "model"].astype(str).tolist()) if not rows.empty else [],
            "cnn_baselines": sorted(rows.loc[rows["kind"].astype(str).eq("cnn_baseline"), "model"].astype(str).tolist()) if not rows.empty else [],
            "classifiers": sorted(classifiers["model"].astype(str).tolist()) if not classifiers.empty else [],
            "benchmarks": sorted(summary.loc[summary.get("kind", pd.Series(dtype=str)).astype(str).eq("throughput"), "model"].astype(str).tolist()) if not summary.empty else [],
            "artifact_counts": {k: len(v) for k, v in artifacts.items()},
        },
        "logic_validation": {
            "probability_metrics_recomputed": prob_metric_rows,
            "frequency_counts_from": "probability_outputs.csv",
            "split_warnings": warnings,
            "blocked_items": blockers,
        },
        "generated_graphs": [p for p in generated if p.endswith(".png")],
        "generated_tables": [p for p in generated if p.endswith((".csv", ".json"))],
    }
    md_path = os.path.join(paths["root"], "evaluation_full_report.md")
    lines = [
        "# Full Evaluation Visualization Report",
        "",
        f"Source results: `{results_dir}`",
        f"Suite: `{suite}`",
        "",
        "## Audit",
        f"- Pipelines: {', '.join(report['audit']['pipelines']) or 'none found'}",
        f"- CNN baselines: {', '.join(report['audit']['cnn_baselines']) or 'none found'}",
        f"- Classifiers: {', '.join(report['audit']['classifiers']) or 'none found'}",
        f"- Benchmarks: {', '.join(report['audit']['benchmarks']) or 'none found'}",
        f"- Artifact counts: `{report['audit']['artifact_counts']}`",
        "",
        "## Logic Validation",
        "- Metrics were recomputed from probability outputs where those files exist.",
        "- AUROC is computed with binary handling for two-class probability matrices and OVR macro handling for multiclass matrices.",
        "- Frequency charts count real `predicted` and `true_label` values; existing artifacts do not contain per-epoch predictions, so those counts are final-eval only.",
        "- Missing classes are represented with zero counts in frequency CSV/JSON.",
        "",
        "## Generated Graphs",
    ]
    lines.extend([f"- `{path}`" for path in report["generated_graphs"]])
    lines.extend(["", "## Blocked Or Limited Items"])
    lines.extend([f"- {item}" for item in blockers] or ["- None"])
    lines.extend(["", "## Warnings"])
    lines.extend([f"- {item}" for item in warnings] or ["- None"])
    lines.extend(["", "## Tables"])
    lines.extend([f"- `{path}`" for path in report["generated_tables"]])
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    summary_json = os.path.join(paths["metrics"], "evaluation_summary.json")
    report["generated_tables"].extend([summary_json, md_path, audit_path, overfit_md, bio_md, multi_md])
    _write_json(summary_json, report)
    return report
