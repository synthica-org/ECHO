import json
import os
import time
from collections import OrderedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)

from . import calibration
from .config import Config
from .models import DiagnosticModel


C2_ABLATIONS = OrderedDict(
    [
        (
            "full_pipeline",
            {
                "label": "YOLO+CNN+CINN",
                "mode": "full",
                "description": "Full diagnostic pipeline.",
            },
        ),
        (
            "yolo_cnn_no_cinn",
            {
                "label": "YOLO+CNN",
                "mode": "yolo_cnn_no_cinn",
                "description": "Flow/CINN contribution bypassed at inference.",
            },
        ),
        (
            "cnn_cinn_no_yolo",
            {
                "label": "CNN+CINN",
                "mode": "cnn_cinn_no_yolo",
                "description": "Morphology branch embedding zeroed at inference.",
            },
        ),
        (
            "yolo_cinn_no_cnn",
            {
                "label": "YOLO+CINN",
                "mode": "yolo_cinn_no_cnn",
                "description": "CNN feature vector zeroed at inference.",
            },
        ),
    ]
)

C1_F1_MODES = OrderedDict(
    [
        ("full_pipeline", {"label": "Full pipeline", "mode": "full"}),
        ("cnn_only", {"label": "CNN-only", "mode": "cnn_only"}),
        ("yolo_only", {"label": "YOLO-only", "mode": "yolo_only"}),
    ]
)


def _label_ids(config: Config):
    return list(range(config.NUM_CANCER))


def _macro_f1(labels, preds, config: Config):
    return float(
        f1_score(
            labels,
            preds,
            labels=_label_ids(config),
            average="macro",
            zero_division=0,
        )
    )


def _balanced_accuracy(labels, preds, config: Config):
    return float(
        recall_score(
            labels,
            preds,
            labels=_label_ids(config),
            average="macro",
            zero_division=0,
        )
    )


def _sync_device(config: Config):
    if torch.cuda.is_available() and str(config.DEVICE).startswith("cuda"):
        torch.cuda.synchronize()
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        try:
            torch.mps.synchronize()
        except Exception:
            pass


def _clean_state_dict(state):
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise ValueError("checkpoint did not contain a PyTorch state_dict")
    cleaned = {}
    for key, value in state.items():
        new_key = str(key)
        for prefix in ("module.", "_orig_mod."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        cleaned[new_key] = value
    return cleaned


def load_full_checkpoint_model(
    config: Config,
    checkpoint: str,
    *,
    allow_random_init: bool = False,
):
    model = DiagnosticModel(config, variant="full")
    load_report = {
        "checkpoint": checkpoint,
        "checkpoint_loaded": False,
        "missing_keys": [],
        "unexpected_keys": [],
    }
    if checkpoint and os.path.exists(checkpoint):
        state = torch.load(checkpoint, map_location=config.DEVICE)
        missing, unexpected = model.load_state_dict(_clean_state_dict(state), strict=False)
        load_report.update(
            {
                "checkpoint_loaded": True,
                "missing_keys": list(missing),
                "unexpected_keys": list(unexpected),
            }
        )
    elif not allow_random_init:
        raise FileNotFoundError(
            f"checkpoint not found: {checkpoint}. Pass a trained full-model checkpoint "
            "or use --allow-random-init only for local command debugging."
        )
    else:
        load_report["warning"] = "random initialization used for local debugging only"
    return model.to(config.DEVICE).eval(), load_report


def _active_parameter_count(model: DiagnosticModel, ablation_id: str) -> int:
    total = 0
    for name, param in model.named_parameters():
        if ablation_id == "yolo_cnn_no_cinn" and name.startswith("flow."):
            continue
        if ablation_id == "cnn_cinn_no_yolo" and name.startswith("morph."):
            continue
        if ablation_id == "yolo_cinn_no_cnn" and name.startswith("cnn."):
            continue
        total += int(param.numel())
    return total


def collect_logits(
    model,
    loader,
    config: Config,
    *,
    ablation_mode: str = "full",
    max_batches=None,
    throughput_passes: int = 1,
):
    all_logits = []
    all_probs = []
    all_labels = []
    pass_seconds = []
    pass_samples = []
    throughput_passes = max(1, int(throughput_passes))

    for pass_idx in range(throughput_passes):
        logits_parts = []
        probs_parts = []
        labels_parts = []
        samples = 0
        _sync_device(config)
        start = time.perf_counter()
        with torch.inference_mode():
            for batch_idx, batch in enumerate(loader):
                if max_batches is not None and batch_idx >= int(max_batches):
                    break
                images = batch["image"].to(
                    config.DEVICE,
                    non_blocking=bool(config.NON_BLOCKING_DEVICE_TRANSFER),
                )
                outputs = model(images, ablation_mode=ablation_mode)
                logits = outputs["cancer_logits"].detach().cpu()
                probs = F.softmax(outputs["cancer_logits"], dim=1).detach().cpu()
                labels = batch["cancer"].detach().cpu()
                samples += int(labels.shape[0])
                if pass_idx == 0:
                    logits_parts.append(logits)
                    probs_parts.append(probs)
                    labels_parts.append(labels)
        _sync_device(config)
        elapsed = time.perf_counter() - start
        pass_seconds.append(float(elapsed))
        pass_samples.append(int(samples))
        if pass_idx == 0:
            all_logits = logits_parts
            all_probs = probs_parts
            all_labels = labels_parts

    logits_np = (
        torch.cat(all_logits, dim=0).numpy()
        if all_logits
        else np.zeros((0, config.NUM_CANCER), dtype=np.float32)
    )
    probs_np = (
        torch.cat(all_probs, dim=0).numpy()
        if all_probs
        else np.zeros((0, config.NUM_CANCER), dtype=np.float32)
    )
    labels_np = (
        torch.cat(all_labels, dim=0).numpy().astype(int)
        if all_labels
        else np.zeros((0,), dtype=int)
    )
    pass_rates = [
        n / max(sec, 1e-8) for n, sec in zip(pass_samples, pass_seconds) if n > 0
    ]
    return {
        "logits": logits_np,
        "probabilities": probs_np,
        "labels": labels_np,
        "predictions": probs_np.argmax(axis=1) if len(probs_np) else np.zeros((0,), dtype=int),
        "pass_seconds": pass_seconds,
        "pass_samples": pass_samples,
        "samples_per_s": float(np.mean(pass_rates)) if pass_rates else 0.0,
    }


def _classification_metrics(labels, preds, probs, config: Config):
    if len(labels) == 0:
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "balanced_acc": 0.0,
            "ece": 0.0,
            "support": 0,
        }
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": _macro_f1(labels, preds, config),
        "balanced_acc": _balanced_accuracy(labels, preds, config),
        "ece": float(calibration.compute_ece(probs, labels)),
        "support": int(len(labels)),
    }


def _per_class_table(labels, preds, config: Config) -> pd.DataFrame:
    report = classification_report(
        labels,
        preds,
        labels=list(range(config.NUM_CANCER)),
        target_names=config.CANCER_CLASSES,
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for idx, name in enumerate(config.CANCER_CLASSES):
        item = report.get(name, {})
        rows.append(
            {
                "class": name,
                "support": int((labels == idx).sum()),
                "precision": float(item.get("precision", 0.0)),
                "recall": float(item.get("recall", 0.0)),
                "f1": float(item.get("f1-score", 0.0)),
            }
        )
    return pd.DataFrame(rows)


def _save_probability_outputs(collected, config: Config, path: str):
    probs = collected["probabilities"]
    labels = collected["labels"]
    preds = collected["predictions"]
    df = pd.DataFrame(probs, columns=[f"prob_{c}" for c in config.CANCER_CLASSES])
    df["true_label"] = labels
    df["predicted"] = preds
    df["correct"] = (labels == preds).astype(int)
    df["confidence"] = probs.max(axis=1) if len(probs) else []
    df.to_csv(path, index=False)
    return path


def _plot_c1_confusion(labels, preds, config: Config):
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    cm = confusion_matrix(labels, preds, labels=list(range(config.NUM_CANCER)))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=config.CANCER_CLASSES,
        yticklabels=config.CANCER_CLASSES,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("C1 balanced seven-class confusion matrix")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    path = os.path.join(config.PLOTS_DIR, "confusion_matrix_7class.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_c1_f1_bar(f1_table: pd.DataFrame, config: Config):
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    classes = config.CANCER_CLASSES
    y = np.arange(len(classes))
    width = 0.24
    fig, ax = plt.subplots(figsize=(11, 7))
    for offset, (mode_id, spec) in zip([-width, 0.0, width], C1_F1_MODES.items()):
        mode_rows = f1_table[f1_table["model"] == spec["label"]].set_index("class")
        vals = [float(mode_rows.loc[name, "f1"]) if name in mode_rows.index else 0.0 for name in classes]
        ax.barh(y + offset, vals, height=width, label=spec["label"])
    ax.set_yticks(y)
    ax.set_yticklabels(classes)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Per-class F1")
    ax.set_title("C1 per-class F1 by branch ablation")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = os.path.join(config.PLOTS_DIR, "per_class_f1_bar.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def run_c1_seven_class_export(
    config: Config,
    loader,
    *,
    checkpoint: str,
    allow_random_init: bool = False,
    max_batches=None,
):
    os.makedirs(config.METRICS_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    model, load_report = load_full_checkpoint_model(
        config, checkpoint, allow_random_init=allow_random_init
    )
    full = collect_logits(
        model,
        loader,
        config,
        ablation_mode="full",
        max_batches=max_batches,
        throughput_passes=1,
    )
    per_class = _per_class_table(full["labels"], full["predictions"], config)
    per_class_path = os.path.join(config.METRICS_DIR, "per_class_metrics_7class.csv")
    per_class.to_csv(per_class_path, index=False)
    prob_path = os.path.join(config.METRICS_DIR, "probability_outputs_7class.csv")
    _save_probability_outputs(full, config, prob_path)
    confusion_path = _plot_c1_confusion(full["labels"], full["predictions"], config)

    f1_rows = []
    for _, spec in C1_F1_MODES.items():
        collected = (
            full
            if spec["mode"] == "full"
            else collect_logits(
                model,
                loader,
                config,
                ablation_mode=spec["mode"],
                max_batches=max_batches,
                throughput_passes=1,
            )
        )
        table = _per_class_table(
            collected["labels"], collected["predictions"], config
        )
        table.insert(0, "model", spec["label"])
        f1_rows.append(table)
    f1_table = pd.concat(f1_rows, ignore_index=True)
    f1_table_path = os.path.join(config.METRICS_DIR, "per_class_f1_by_model.csv")
    f1_table.to_csv(f1_table_path, index=False)
    f1_plot = _plot_c1_f1_bar(f1_table, config)

    metrics = _classification_metrics(
        full["labels"], full["predictions"], full["probabilities"], config
    )
    class_support = {
        row["class"]: int(row["support"]) for row in per_class.to_dict("records")
    }
    report = {
        "experiment": "C1 balanced seven-class test evaluation",
        "checkpoint": load_report,
        "max_batches": max_batches,
        "metrics": metrics,
        "class_support": class_support,
        "all_seven_present": all(v > 0 for v in class_support.values()),
        "outputs": {
            "per_class_metrics": per_class_path,
            "probability_outputs": prob_path,
            "confusion_matrix": confusion_path,
            "per_class_f1_bar": f1_plot,
            "per_class_f1_by_model": f1_table_path,
        },
    }
    report_path = os.path.join(config.METRICS_DIR, "c1_report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    report["outputs"]["report"] = report_path
    return per_class, report


def _plot_c2_summary(table: pd.DataFrame, config: Config):
    os.makedirs(config.BENCHMARK_DIR, exist_ok=True)
    x = np.arange(len(table))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - width / 2, table["accuracy"], width, label="Accuracy", color="#3b6ea8")
    ax.bar(x + width / 2, table["macro_f1"], width, label="Macro-F1", color="#477f64")
    ax.set_xticks(x)
    ax.set_xticklabels(table["config"], rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("C2 four-way CINN ablation")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(config.BENCHMARK_DIR, "ablation_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_c2_confusions(predictions, labels, config: Config):
    os.makedirs(config.BENCHMARK_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(18, 15))
    axes = axes.reshape(-1)
    for ax, (ablation_id, spec) in zip(axes, C2_ABLATIONS.items()):
        preds = predictions[ablation_id]
        cm = confusion_matrix(labels, preds, labels=list(range(config.NUM_CANCER)))
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=config.CANCER_CLASSES,
            yticklabels=config.CANCER_CLASSES,
            linewidths=0.5,
            cbar=False,
            ax=ax,
        )
        ax.set_title(spec["label"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    path = os.path.join(config.BENCHMARK_DIR, "ablation_confusion_matrices.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def run_c2_ablation(
    config: Config,
    loader,
    *,
    checkpoint: str,
    allow_random_init: bool = False,
    max_batches=None,
    throughput_passes: int = 5,
):
    os.makedirs(config.METRICS_DIR, exist_ok=True)
    os.makedirs(config.BENCHMARK_DIR, exist_ok=True)
    model, load_report = load_full_checkpoint_model(
        config, checkpoint, allow_random_init=allow_random_init
    )
    rows = []
    predictions = {}
    labels_ref = None
    for ablation_id, spec in C2_ABLATIONS.items():
        collected = collect_logits(
            model,
            loader,
            config,
            ablation_mode=spec["mode"],
            max_batches=max_batches,
            throughput_passes=throughput_passes,
        )
        labels = collected["labels"]
        preds = collected["predictions"]
        probs = collected["probabilities"]
        metrics = _classification_metrics(labels, preds, probs, config)
        labels_ref = labels if labels_ref is None else labels_ref
        predictions[ablation_id] = preds
        rows.append(
            {
                "config": spec["label"],
                "ablation_id": ablation_id,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "balanced_acc": metrics["balanced_acc"],
                "ece": metrics["ece"],
                "params_M": round(_active_parameter_count(model, ablation_id) / 1e6, 4),
                "samples_per_s": round(float(collected["samples_per_s"]), 4),
                "support": metrics["support"],
                "description": spec["description"],
            }
        )

    table = pd.DataFrame(rows)
    table_path = os.path.join(config.METRICS_DIR, "ablation_table.csv")
    table.to_csv(table_path, index=False)
    summary_plot = _plot_c2_summary(table, config)
    confusion_plot = _plot_c2_confusions(predictions, labels_ref, config)
    report = {
        "experiment": "C2 four-way CINN ablation",
        "checkpoint": load_report,
        "max_batches": max_batches,
        "throughput_passes": int(throughput_passes),
        "flow_contribution": {
            "flow_blend": float(getattr(config, "FLOW_BLEND", 0.0)),
            "compute_flow_classifier": bool(
                getattr(config, "COMPUTE_FLOW_CLASSIFIER", False)
            ),
            "full_pipeline_uses_flow_logits": bool(
                getattr(config, "FLOW_BLEND", 0.0) > 0
            ),
        },
        "outputs": {
            "table": table_path,
            "summary_plot": summary_plot,
            "confusion_plot": confusion_plot,
        },
        "note": (
            "This is an inference-only ablation on one full checkpoint. Paper-ready "
            "C2 requires FLOW_BLEND > 0 so the full pipeline consumes CINN/flow "
            "classification evidence."
        ),
    }
    report_path = os.path.join(config.METRICS_DIR, "ablation_report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    report["outputs"]["report"] = report_path
    return table, report


def _calibration_bins(probabilities, labels, n_bins=15):
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = (predicted == labels).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for idx in range(n_bins):
        mask = (confidence > bins[idx]) & (confidence <= bins[idx + 1])
        if not mask.any():
            continue
        rows.append(
            {
                "bin_left": float(bins[idx]),
                "bin_right": float(bins[idx + 1]),
                "accuracy": float(correct[mask].mean()),
                "confidence": float(confidence[mask].mean()),
                "count": int(mask.sum()),
                "gap": float(abs(correct[mask].mean() - confidence[mask].mean())),
            }
        )
    return pd.DataFrame(rows)


def max_calibration_error(probabilities, labels, n_bins=15):
    bins = _calibration_bins(probabilities, labels, n_bins)
    if bins.empty:
        return 0.0
    return float(bins["gap"].max())


def _plot_reliability_before_after(
    probs_before,
    probs_after,
    labels,
    config: Config,
    *,
    n_bins=15,
):
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for ax, probs, title in [
        (axes[0], probs_before, "Before temperature scaling"),
        (axes[1], probs_after, "After temperature scaling"),
    ]:
        bins = _calibration_bins(probs, labels, n_bins)
        if not bins.empty:
            centers = (bins["bin_left"] + bins["bin_right"]) / 2
            ax.bar(
                centers,
                bins["accuracy"],
                width=1.0 / n_bins,
                alpha=0.75,
                color="#3b6ea8",
                edgecolor="black",
                label="Observed accuracy",
            )
            ax.scatter(
                bins["confidence"],
                bins["accuracy"],
                color="#b35c1e",
                s=28,
                label="Bin mean",
                zorder=3,
            )
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
        ax.set_title(title)
        ax.set_xlabel("Confidence")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Fraction correct")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    path = os.path.join(config.PLOTS_DIR, "reliability_before_after.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _prior_matched_fit_set(logits, labels, seed: int):
    """Build a class-balanced subsample of (logits, labels) for temperature fitting.

    Returns (fit_logits, fit_labels, description). Temperature scaling assumes the
    calibration set shares the evaluation set's class prior; the balanced test is
    (near) uniform, so we downsample the val set to an equal number of examples per
    present class. If any class is empty the rebalance is impossible and we fall back
    to the raw val set, recording that in the description for the paper.
    """
    logits = np.asarray(logits)
    labels = np.asarray(labels).astype(int)
    if labels.size == 0:
        return logits, labels, "raw_val (empty val set)"
    classes, counts = np.unique(labels, return_counts=True)
    per_class = int(counts.min())
    if len(classes) < 2 or per_class < 1:
        return logits, labels, "raw_val (insufficient class coverage to rebalance)"
    rng = np.random.default_rng(seed)
    keep = []
    for cls in classes:
        idx = np.where(labels == cls)[0]
        keep.append(rng.choice(idx, size=per_class, replace=False))
    keep = np.concatenate(keep)
    rng.shuffle(keep)
    desc = (
        f"class_balanced_val ({per_class}/class across {len(classes)} classes, "
        f"n={len(keep)}) matched to the balanced-test prior"
    )
    return logits[keep], labels[keep], desc


def run_c4_temperature_scaling(
    config: Config,
    val_loader,
    eval_loader,
    *,
    checkpoint: str,
    allow_random_init: bool = False,
    max_batches=None,
    n_bins: int = 15,
):
    os.makedirs(config.METRICS_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    model, load_report = load_full_checkpoint_model(
        config, checkpoint, allow_random_init=allow_random_init
    )
    val = collect_logits(
        model,
        val_loader,
        config,
        ablation_mode="full",
        max_batches=max_batches,
        throughput_passes=1,
    )
    test = collect_logits(
        model,
        eval_loader,
        config,
        ablation_mode="full",
        max_batches=max_batches,
        throughput_passes=1,
    )
    # Protocol fix: the temperature must be fit on a distribution that matches the
    # evaluation split's prior. The natural val split is heavily Healthy-dominated
    # while the balanced test is (near) uniform, so fitting T on raw val and applying
    # it to the balanced test can *worsen* ECE. Fit T on a class-balanced val
    # subsample matching the test prior; fall back to raw val only if rebalancing is
    # not possible (e.g. a class missing from val).
    fit_logits, fit_labels, calibration_fit = _prior_matched_fit_set(
        val["logits"], val["labels"], config.SEED
    )
    cal = calibration.calibration_report(
        test["logits"],
        test["labels"],
        fit_logits,
        fit_labels,
        n_bins=n_bins,
    )
    before = cal["probs_before"]
    after = cal["probs_after"]
    summary = pd.DataFrame(
        [
            {
                "method": "uncalibrated",
                "T": 1.0,
                "mean_confidence": float(before.max(axis=1).mean()) if len(before) else 0.0,
                "ECE": float(cal["ece_before"]),
                "MCE": max_calibration_error(before, test["labels"], n_bins),
                "n_eval": int(len(test["labels"])),
            },
            {
                "method": "temperature_scaling",
                "T": float(cal["temperature"]),
                "mean_confidence": float(after.max(axis=1).mean()) if len(after) else 0.0,
                "ECE": float(cal["ece_after"]),
                "MCE": max_calibration_error(after, test["labels"], n_bins),
                "n_eval": int(len(test["labels"])),
            },
        ]
    )
    summary_path = os.path.join(config.METRICS_DIR, "calibration_summary.csv")
    summary.to_csv(summary_path, index=False)
    probs_df = pd.DataFrame(
        before,
        columns=[f"prob_before_{name}" for name in config.CANCER_CLASSES],
    )
    for idx, name in enumerate(config.CANCER_CLASSES):
        probs_df[f"prob_after_{name}"] = after[:, idx] if len(after) else []
    probs_df["true_label"] = test["labels"]
    probs_df["predicted_before"] = before.argmax(axis=1) if len(before) else []
    probs_df["predicted_after"] = after.argmax(axis=1) if len(after) else []
    probs_path = os.path.join(config.METRICS_DIR, "calibrated_probability_outputs.csv")
    probs_df.to_csv(probs_path, index=False)
    logit_frames = []
    for split_name, payload in [("val", val), ("eval", test)]:
        frame = pd.DataFrame(
            payload["logits"],
            columns=[f"logit_{name}" for name in config.CANCER_CLASSES],
        )
        frame["split"] = split_name
        frame["true_label"] = payload["labels"]
        logit_frames.append(frame)
    logits_path = os.path.join(config.METRICS_DIR, "calibration_logits.csv")
    pd.concat(logit_frames, ignore_index=True).to_csv(logits_path, index=False)
    plot_path = _plot_reliability_before_after(
        before, after, test["labels"], config, n_bins=n_bins
    )
    report = {
        "experiment": "C4 applied temperature scaling",
        "checkpoint": load_report,
        "max_batches": max_batches,
        "n_bins": int(n_bins),
        "calibration_fit_set": calibration_fit,
        "outputs": {
            "summary": summary_path,
            "probabilities": probs_path,
            "logits": logits_path,
            "reliability_plot": plot_path,
        },
    }
    report_path = os.path.join(config.METRICS_DIR, "calibration_report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    report["outputs"]["report"] = report_path
    return summary, report


def _find_probability_file(seed_dir: str):
    candidates = [
        os.path.join(seed_dir, "metrics", "probability_outputs_7class.csv"),
        os.path.join(seed_dir, "metrics", "probability_outputs.csv"),
        os.path.join(seed_dir, "metrics", "calibrated_probability_outputs.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _seed_from_path(path: str, fallback: int):
    import re

    match = re.search(r"seed[_-]?(\d+)", os.path.basename(path).lower())
    if match:
        return int(match.group(1))
    config_path = os.path.join(path, "run_config.json")
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if "seed" in payload:
                return int(payload["seed"])
        except Exception:
            pass
    return int(fallback)


def _read_seed_predictions(seed_dir: str, config: Config, fallback_seed: int):
    path = _find_probability_file(seed_dir)
    if path is None:
        raise FileNotFoundError(
            f"no probability output found under {seed_dir}/metrics"
        )
    df = pd.read_csv(path)
    labels = df["true_label"].astype(int).to_numpy()
    if "predicted" in df.columns:
        preds = df["predicted"].astype(int).to_numpy()
    else:
        prob_cols = [c for c in df.columns if c.startswith("prob_")]
        if not prob_cols:
            prob_cols = [c for c in df.columns if c.startswith("prob_before_")]
        if not prob_cols:
            raise ValueError(f"{path} lacks predicted or probability columns")
        preds = df[prob_cols].to_numpy(dtype=float).argmax(axis=1)
    return {
        "seed": _seed_from_path(seed_dir, fallback_seed),
        "path": path,
        "labels": labels,
        "predictions": preds,
    }


def _seed_metric_row(seed_payload, config: Config):
    labels = seed_payload["labels"]
    preds = seed_payload["predictions"]
    per_class = classification_report(
        labels,
        preds,
        labels=list(range(config.NUM_CANCER)),
        target_names=config.CANCER_CLASSES,
        output_dict=True,
        zero_division=0,
    )

    def cls_metric(cls_name, metric):
        return float(per_class.get(cls_name, {}).get(metric, 0.0))

    return {
        "seed": int(seed_payload["seed"]),
        "accuracy": float(accuracy_score(labels, preds)) if len(labels) else 0.0,
        "macro_f1": _macro_f1(labels, preds, config) if len(labels) else 0.0,
        "precision_healthy": cls_metric("Healthy", "precision"),
        "recall_healthy": cls_metric("Healthy", "recall"),
        "f1_healthy": cls_metric("Healthy", "f1-score"),
        "precision_cll": cls_metric("CLL", "precision"),
        "recall_cll": cls_metric("CLL", "recall"),
        "f1_cll": cls_metric("CLL", "f1-score"),
        "f1_mpn": cls_metric("MPN", "f1-score"),
        "n_eval": int(len(labels)),
        "source_file": seed_payload["path"],
    }


def _bootstrap_seed_metric(seed_payloads, metric_name, config: Config, n=2000):
    rng = np.random.default_rng(config.SEED)
    boot = []
    for _ in range(max(int(n), 1)):
        vals = []
        for payload in seed_payloads:
            labels = payload["labels"]
            preds = payload["predictions"]
            if len(labels) == 0:
                continue
            idx = rng.integers(0, len(labels), size=len(labels))
            y = labels[idx]
            p = preds[idx]
            if metric_name == "accuracy":
                vals.append(float(accuracy_score(y, p)))
            elif metric_name == "macro_f1":
                vals.append(_macro_f1(y, p, config))
            else:
                raise ValueError(metric_name)
        if vals:
            boot.append(float(np.mean(vals)))
    return np.asarray(boot, dtype=float)


def _plot_seed_stability(seed_summary: pd.DataFrame, config: Config):
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    metrics = ["accuracy", "macro_f1"]
    means = [float(seed_summary[m].mean()) for m in metrics]
    stds = [float(seed_summary[m].std(ddof=1)) if len(seed_summary) > 1 else 0.0 for m in metrics]
    fig, ax = plt.subplots(figsize=(8, 6))
    x = np.arange(len(metrics))
    ax.bar(x, means, yerr=stds, capsize=8, color=["#3b6ea8", "#477f64"], alpha=0.85)
    for i, metric in enumerate(metrics):
        jitter = np.linspace(-0.08, 0.08, max(len(seed_summary), 1))
        ax.scatter(
            np.full(len(seed_summary), x[i]) + jitter,
            seed_summary[metric],
            color="black",
            s=32,
            zorder=3,
            label="seed runs" if i == 0 else None,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "Macro-F1"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("C3 multi-seed stability")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(config.PLOTS_DIR, "seed_stability_bars.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def run_c3_seed_analysis(
    config: Config,
    *,
    seed_result_dirs,
    bootstrap_resamples: int = 2000,
):
    os.makedirs(config.METRICS_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    payloads = [
        _read_seed_predictions(path, config, fallback_seed=42 + i)
        for i, path in enumerate(seed_result_dirs)
    ]
    rows = [_seed_metric_row(payload, config) for payload in payloads]
    seed_summary = pd.DataFrame(rows).sort_values("seed")
    seed_summary_path = os.path.join(config.METRICS_DIR, "seed_summary.csv")
    seed_summary.to_csv(seed_summary_path, index=False)

    ci_rows = []
    for metric in ["accuracy", "macro_f1"]:
        boot = _bootstrap_seed_metric(payloads, metric, config, n=bootstrap_resamples)
        values = seed_summary[metric].to_numpy(dtype=float)
        ci_rows.append(
            {
                "metric": metric,
                "mean": float(values.mean()) if len(values) else 0.0,
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "ci_lower_95": float(np.percentile(boot, 2.5)) if len(boot) else 0.0,
                "ci_upper_95": float(np.percentile(boot, 97.5)) if len(boot) else 0.0,
                "n_seeds": int(len(values)),
                "bootstrap_resamples": int(bootstrap_resamples),
            }
        )
    ci = pd.DataFrame(ci_rows)
    ci_path = os.path.join(config.METRICS_DIR, "bootstrap_ci.csv")
    ci.to_csv(ci_path, index=False)
    plot_path = _plot_seed_stability(seed_summary, config)
    report = {
        "experiment": "C3 multi-seed confidence intervals",
        "seed_result_dirs": list(seed_result_dirs),
        "outputs": {
            "seed_summary": seed_summary_path,
            "bootstrap_ci": ci_path,
            "seed_stability_bars": plot_path,
        },
    }
    report_path = os.path.join(config.METRICS_DIR, "c3_report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    report["outputs"]["report"] = report_path
    return seed_summary, ci, report


def _collect_flow_latents(model, loader, config: Config, max_batches=None, max_points=None):
    model.eval()
    latents = []
    labels = []
    trunks = []
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= int(max_batches):
                break
            images = batch["image"].to(config.DEVICE)
            y = batch["cancer"].to(config.DEVICE)
            out = model(images)
            trunk = out["trunk"]
            z, _ = model.flow.forward(trunk, y)
            latents.append(z.detach().cpu().numpy())
            trunks.append(trunk.detach().cpu().numpy())
            labels.append(y.detach().cpu().numpy())
            if max_points is not None and sum(len(x) for x in labels) >= int(max_points):
                break
    if not latents:
        return (
            np.zeros((0, config.TRUNK_DIM), dtype=np.float32),
            np.zeros((0,), dtype=int),
            np.zeros((0, config.TRUNK_DIM), dtype=np.float32),
        )
    z = np.concatenate(latents, axis=0)
    y = np.concatenate(labels, axis=0).astype(int)
    trunk = np.concatenate(trunks, axis=0)
    if max_points is not None and len(y) > int(max_points):
        z = z[: int(max_points)]
        y = y[: int(max_points)]
        trunk = trunk[: int(max_points)]
    return z, y, trunk


def _embed_tsne(features, config: Config):
    from sklearn.manifold import TSNE

    n = len(features)
    if n < 3:
        return np.pad(features[:, : min(2, features.shape[1])], ((0, 0), (0, max(0, 2 - features.shape[1]))))
    perplexity = max(2, min(30, (n - 1) // 3))
    return TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=perplexity,
        random_state=config.SEED,
    ).fit_transform(features)


def _embed_umap_or_pca(features, config: Config):
    try:
        import umap

        reducer = umap.UMAP(n_components=2, random_state=config.SEED)
        return reducer.fit_transform(features), "UMAP"
    except Exception:
        from sklearn.decomposition import PCA

        return PCA(n_components=2, random_state=config.SEED).fit_transform(features), "PCA fallback"


def _plot_latent_embedding(embedding, labels, config: Config, path: str, title: str):
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.get_cmap("tab10")
    for cls_idx, cls_name in enumerate(config.CANCER_CLASSES):
        mask = labels == cls_idx
        if not mask.any():
            continue
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            s=26,
            alpha=0.72,
            color=cmap(cls_idx),
            label=cls_name,
        )
        centroid = embedding[mask].mean(axis=0)
        ax.scatter(
            centroid[0],
            centroid[1],
            marker="X",
            s=130,
            color=cmap(cls_idx),
            edgecolor="black",
            linewidth=0.8,
        )
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _latent_separation_table(latents, labels, config: Config):
    from sklearn.metrics import pairwise_distances, silhouette_samples, silhouette_score

    present = sorted(set(labels.tolist()))
    if len(present) > 1 and len(labels) > len(present):
        sample_sil = silhouette_samples(latents, labels)
        global_sil = float(silhouette_score(latents, labels))
    else:
        sample_sil = np.zeros(len(labels), dtype=float)
        global_sil = 0.0
    centroids = {}
    for cls_idx in present:
        centroids[cls_idx] = latents[labels == cls_idx].mean(axis=0)
    rows = []
    for cls_idx in range(config.NUM_CANCER):
        mask = labels == cls_idx
        if cls_idx in centroids and len(centroids) > 1:
            other = np.vstack([v for k, v in centroids.items() if k != cls_idx])
            nearest = float(pairwise_distances(centroids[cls_idx][None], other).min())
        else:
            nearest = 0.0
        rows.append(
            {
                "class": config.CANCER_CLASSES[cls_idx],
                "support": int(mask.sum()),
                "cluster_centroid_distance_to_nearest_neighbor": nearest,
                "silhouette_score": float(sample_sil[mask].mean()) if mask.any() else 0.0,
                "global_silhouette_score": global_sil,
            }
        )
    return pd.DataFrame(rows)


def run_c5_latent_space(
    config: Config,
    loader,
    *,
    checkpoint: str,
    allow_random_init: bool = False,
    max_batches=None,
    max_points=None,
):
    os.makedirs(config.METRICS_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    model, load_report = load_full_checkpoint_model(
        config, checkpoint, allow_random_init=allow_random_init
    )
    if not getattr(model, "use_flow", False):
        raise ValueError("C5 requires a flow-enabled full checkpoint")
    latents, labels, trunks = _collect_flow_latents(
        model, loader, config, max_batches=max_batches, max_points=max_points
    )
    tsne = _embed_tsne(latents, config)
    umap_embedding, umap_name = _embed_umap_or_pca(latents, config)
    tsne_path = _plot_latent_embedding(
        tsne,
        labels,
        config,
        os.path.join(config.PLOTS_DIR, "latent_space_tsne.png"),
        "C5 CINN latent space (t-SNE)",
    )
    umap_path = _plot_latent_embedding(
        umap_embedding,
        labels,
        config,
        os.path.join(config.PLOTS_DIR, "latent_space_umap.png"),
        f"C5 CINN latent space ({umap_name})",
    )
    sep = _latent_separation_table(latents, labels, config)
    sep_path = os.path.join(config.METRICS_DIR, "latent_separation.csv")
    sep.to_csv(sep_path, index=False)
    # Label-free control: the flow latents z = f(trunk, y_true) are conditioned on the
    # ground-truth label, so their silhouette is an upper bound that partly reflects the
    # conditioning, not emergent structure. The trunk embeddings carry no label
    # conditioning, so silhouette(trunk) is the honest baseline. Reporting both lets a
    # reader see how much separation is intrinsic to the encoder (trunk) versus induced by
    # conditioning the flow on the label (latent minus trunk).
    trunk_sep = _latent_separation_table(trunks, labels, config)
    trunk_sep_path = os.path.join(config.METRICS_DIR, "trunk_separation_control.csv")
    trunk_sep.to_csv(trunk_sep_path, index=False)
    latent_global = float(sep["global_silhouette_score"].iloc[0]) if len(sep) else 0.0
    trunk_global = float(trunk_sep["global_silhouette_score"].iloc[0]) if len(trunk_sep) else 0.0
    code_path = os.path.join(config.METRICS_DIR, "latent_codes.csv")
    code_df = pd.DataFrame(latents, columns=[f"z_{i:03d}" for i in range(latents.shape[1])])
    code_df["true_label"] = labels
    code_df.to_csv(code_path, index=False)
    report = {
        "experiment": "C5 backward inference latent-space demonstration",
        "checkpoint": load_report,
        "random_init": bool(allow_random_init),
        "max_batches": max_batches,
        "max_points": max_points,
        "embedding_2": umap_name,
        "label_conditioning_note": (
            "Latent codes are z = flow.forward(trunk, y_true), conditioned on the true "
            "label; global silhouette is therefore label-conditional. Compare against the "
            "label-free trunk control."
        ),
        "global_silhouette_latent": latent_global,
        "global_silhouette_trunk_control": trunk_global,
        "silhouette_gap_latent_minus_trunk": latent_global - trunk_global,
        "outputs": {
            "latent_space_tsne": tsne_path,
            "latent_space_umap": umap_path,
            "latent_separation": sep_path,
            "trunk_separation_control": trunk_sep_path,
            "latent_codes": code_path,
        },
    }
    report_path = os.path.join(config.METRICS_DIR, "c5_report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    report["outputs"]["report"] = report_path
    return sep, report


def _imagenet_mean_std(device):
    from .data import IMAGENET_MEAN, IMAGENET_STD

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return mean, std


def _denorm_batch(images, device):
    mean, std = _imagenet_mean_std(device)
    return (images * std + mean).clamp(0, 1)


def _renorm_batch(images, device):
    mean, std = _imagenet_mean_std(device)
    return (images.clamp(0, 1) - mean) / std


def _corrupt_batch(raw, name):
    import torchvision.transforms.functional as TF

    if name == "clean":
        return raw
    if name == "blur_mild":
        return TF.gaussian_blur(raw, kernel_size=3, sigma=1.0)
    if name == "blur_severe":
        return TF.gaussian_blur(raw, kernel_size=7, sigma=3.0)
    if name == "noise_mild":
        return (raw + 0.05 * torch.randn_like(raw)).clamp(0, 1)
    if name == "noise_severe":
        return (raw + 0.15 * torch.randn_like(raw)).clamp(0, 1)
    if name == "brightness_up":
        return TF.adjust_brightness(raw, 1.4)
    if name == "brightness_down":
        return TF.adjust_brightness(raw, 0.6)
    if name == "contrast_high":
        return TF.adjust_contrast(raw, 1.5)
    if name == "contrast_low":
        return TF.adjust_contrast(raw, 0.5)
    raise ValueError(name)


C6_CORRUPTIONS = OrderedDict(
    [
        ("clean", ("clean", "none")),
        ("blur_mild", ("blur", "mild")),
        ("blur_severe", ("blur", "severe")),
        ("noise_mild", ("noise", "mild")),
        ("noise_severe", ("noise", "severe")),
        ("brightness_up", ("brightness_up", "moderate")),
        ("brightness_down", ("brightness_down", "moderate")),
        ("contrast_high", ("contrast_high", "moderate")),
        ("contrast_low", ("contrast_low", "moderate")),
    ]
)


def _evaluate_corruption(model, loader, config: Config, corruption: str, max_batches=None):
    model.eval()
    logits = []
    labels = []
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= int(max_batches):
                break
            images = batch["image"].to(config.DEVICE)
            raw = _denorm_batch(images, config.DEVICE)
            corrupted = _renorm_batch(_corrupt_batch(raw, corruption), config.DEVICE)
            out = model(corrupted)
            logits.append(out["cancer_logits"].detach().cpu())
            labels.append(batch["cancer"].detach().cpu())
    logits_np = torch.cat(logits, dim=0).numpy()
    labels_np = torch.cat(labels, dim=0).numpy().astype(int)
    probs = F.softmax(torch.as_tensor(logits_np), dim=1).numpy()
    preds = probs.argmax(axis=1)
    return _classification_metrics(labels_np, preds, probs, config)


def _plot_robustness_bar(df: pd.DataFrame, config: Config):
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    x = np.arange(len(df))
    width = 0.36
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - width / 2, df["accuracy"], width, label="Accuracy", color="#3b6ea8")
    ax.bar(x + width / 2, df["macro_f1"], width, label="Macro-F1", color="#477f64")
    ax.set_xticks(x)
    ax.set_xticklabels(df["corruption"], rotation=35, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title("C6 robustness under acquisition variation")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(config.PLOTS_DIR, "robustness_bar.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_robustness_heatmap(df: pd.DataFrame, config: Config):
    heat = df.set_index("corruption")[["accuracy_drop", "f1_drop", "ece_delta"]].copy()
    heat.columns = ["accuracy", "macro-F1", "ECE"]
    fig, ax = plt.subplots(figsize=(8, max(5, 0.5 * len(heat))))
    sns.heatmap(heat, annot=True, fmt=".3f", cmap="Reds", linewidths=0.5, ax=ax)
    ax.set_title("C6 absolute metric change from clean")
    fig.tight_layout()
    path = os.path.join(config.PLOTS_DIR, "robustness_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def run_c6_robustness(
    config: Config,
    loader,
    *,
    checkpoint: str,
    allow_random_init: bool = False,
    max_batches=None,
):
    os.makedirs(config.METRICS_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    model, load_report = load_full_checkpoint_model(
        config, checkpoint, allow_random_init=allow_random_init
    )
    rows = []
    clean_metrics = None
    for corruption, (family, severity) in C6_CORRUPTIONS.items():
        metrics = _evaluate_corruption(
            model, loader, config, corruption, max_batches=max_batches
        )
        if corruption == "clean":
            clean_metrics = metrics
        rows.append(
            {
                "corruption": corruption,
                "severity": severity,
                "family": family,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "ece": metrics["ece"],
                "accuracy_drop": max(0.0, clean_metrics["accuracy"] - metrics["accuracy"])
                if clean_metrics
                else 0.0,
                "f1_drop": max(0.0, clean_metrics["macro_f1"] - metrics["macro_f1"])
                if clean_metrics
                else 0.0,
                "ece_delta": metrics["ece"] - clean_metrics["ece"] if clean_metrics else 0.0,
            }
        )
    df = pd.DataFrame(rows)
    summary_path = os.path.join(config.METRICS_DIR, "robustness_summary.csv")
    df.to_csv(summary_path, index=False)
    bar_path = _plot_robustness_bar(df, config)
    heatmap_path = _plot_robustness_heatmap(df, config)
    report = {
        "experiment": "C6 acquisition-variation robustness",
        "checkpoint": load_report,
        "max_batches": max_batches,
        "outputs": {
            "summary": summary_path,
            "robustness_bar": bar_path,
            "robustness_heatmap": heatmap_path,
        },
    }
    report_path = os.path.join(config.METRICS_DIR, "c6_report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    report["outputs"]["report"] = report_path
    return df, report


def _denormalise_image(image_tensor):
    from .data import IMAGENET_MEAN, IMAGENET_STD

    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (image_tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def _resolve_gradcam_layer(model):
    if hasattr(model, "cnn") and hasattr(model.cnn, "backbone"):
        return model.cnn.backbone.features[-1]
    raise ValueError("C7 Grad-CAM requires a CNN branch")


def _select_representative_batch(loader, config: Config, per_class: int, max_batches=None):
    selected = {idx: [] for idx in range(config.NUM_CANCER)}
    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= int(max_batches):
            break
        for row_idx, label in enumerate(batch["cancer"].numpy().astype(int).tolist()):
            if len(selected[label]) < int(per_class):
                selected[label].append(
                    {
                        "image": batch["image"][row_idx].clone(),
                        "label": label,
                        "cell_id": f"batch{batch_idx}_row{row_idx}",
                    }
                )
        if all(len(v) >= int(per_class) for v in selected.values()):
            break
    return selected


def _peak_activation_region(heatmap):
    y, x = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
    h, w = heatmap.shape
    dy = (y + 0.5) / max(h, 1) - 0.5
    dx = (x + 0.5) / max(w, 1) - 0.5
    radius = float((dx * dx + dy * dy) ** 0.5)
    if radius < 0.18:
        return "nucleus"
    if radius < 0.36:
        return "cytoplasm"
    return "granules/periphery"


def run_c7_gradcam(
    config: Config,
    loader,
    *,
    checkpoint: str,
    allow_random_init: bool = False,
    per_class: int = 3,
    max_batches=None,
):
    from .explain import GradCAM

    os.makedirs(config.METRICS_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    model, load_report = load_full_checkpoint_model(
        config, checkpoint, allow_random_init=allow_random_init
    )
    model.train(False)
    cam = GradCAM(model, _resolve_gradcam_layer(model))
    selected = _select_representative_batch(
        loader, config, per_class=per_class, max_batches=max_batches
    )
    represented = [idx for idx, rows in selected.items() if rows]
    fig, axes = plt.subplots(
        int(per_class),
        max(1, len(represented)),
        figsize=(3.3 * max(1, len(represented)), 3.2 * int(per_class)),
        squeeze=False,
    )
    focus_rows = []
    for col_idx, cls_idx in enumerate(represented):
        rows = selected[cls_idx]
        for row_idx in range(int(per_class)):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if row_idx >= len(rows):
                continue
            item = rows[row_idx]
            image = item["image"].unsqueeze(0).to(config.DEVICE)
            target = torch.tensor([item["label"]], dtype=torch.long, device=config.DEVICE)
            heatmaps, pred_classes = cam(image, class_idx=target)
            with torch.inference_mode():
                out = model(image)
                probs = out["cancer_probs"][0].detach().cpu().numpy()
            pred = int(pred_classes[0])
            conf = float(probs[pred])
            base = _denormalise_image(item["image"])
            heat = heatmaps[0]
            heat_resized = torch.nn.functional.interpolate(
                torch.tensor(heat)[None, None],
                size=base.shape[:2],
                mode="bilinear",
                align_corners=False,
            )[0, 0].numpy()
            ax.imshow(base)
            ax.imshow(heat_resized, cmap="jet", alpha=0.45)
            ax.set_title(
                f"{config.CANCER_CLASSES[cls_idx]}\npred={config.CANCER_CLASSES[pred]} {conf:.2f}",
                fontsize=8,
            )
            focus_rows.append(
                {
                    "class": config.CANCER_CLASSES[cls_idx],
                    "cell_id": item["cell_id"],
                    "predicted_class": config.CANCER_CLASSES[pred],
                    "confidence": conf,
                    "peak_activation_region": _peak_activation_region(heat_resized),
                }
            )
    fig.suptitle("C7 Grad-CAM attribution maps")
    fig.tight_layout()
    grid_path = os.path.join(config.PLOTS_DIR, "gradcam_grid.png")
    fig.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    focus = pd.DataFrame(focus_rows)
    focus_path = os.path.join(config.METRICS_DIR, "gradcam_focus_regions.csv")
    focus.to_csv(focus_path, index=False)
    report = {
        "experiment": "C7 Grad-CAM attribution maps",
        "checkpoint": load_report,
        "per_class": int(per_class),
        "represented_classes": [config.CANCER_CLASSES[i] for i in represented],
        "max_batches": max_batches,
        "outputs": {
            "gradcam_grid": grid_path,
            "focus_regions": focus_path,
        },
    }
    report_path = os.path.join(config.METRICS_DIR, "c7_report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    report["outputs"]["report"] = report_path
    return focus, report


def _audit_gate(name, passed, evidence, action="", severity="required"):
    return {
        "name": name,
        "status": "pass" if bool(passed) else "fail",
        "severity": severity,
        "evidence": evidence,
        "action": action,
    }


def _safe_read_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def _file_gate(name, path, action="Generate the missing Category C artifact."):
    return _audit_gate(
        name,
        os.path.exists(path),
        f"path={path}",
        action,
    )


def _csv_columns(path, required_columns):
    if not os.path.exists(path):
        return False, f"missing path={path}"
    try:
        df = pd.read_csv(path, nrows=5)
    except Exception as exc:
        return False, f"path={path}, read_error={exc}"
    missing = [col for col in required_columns if col not in df.columns]
    return not missing, f"path={path}, missing_columns={missing}"


def _checkpoint_loaded(report_path):
    report = _safe_read_json(report_path) or {}
    checkpoint = report.get("checkpoint") or {}
    loaded = bool(checkpoint.get("checkpoint_loaded"))
    warning = str(checkpoint.get("warning", "")).strip()
    return loaded and not warning, (
        f"path={report_path}, checkpoint_loaded={loaded}, warning={warning or None}"
    )


def _audit_c1(c1_dir, config: Config):
    gates = []
    per_class = os.path.join(c1_dir, "metrics", "per_class_metrics_7class.csv")
    prob = os.path.join(c1_dir, "metrics", "probability_outputs_7class.csv")
    confusion = os.path.join(c1_dir, "plots", "confusion_matrix_7class.png")
    f1_bar = os.path.join(c1_dir, "plots", "per_class_f1_bar.png")
    report_path = os.path.join(c1_dir, "metrics", "c1_report.json")
    gates.extend(
        [
            _file_gate("c1_per_class_metrics_exists", per_class),
            _file_gate("c1_probability_outputs_exists", prob),
            _file_gate("c1_confusion_matrix_exists", confusion),
            _file_gate("c1_per_class_f1_bar_exists", f1_bar),
        ]
    )
    ok_cols, evidence = _csv_columns(
        per_class, ["class", "support", "precision", "recall", "f1"]
    )
    gates.append(
        _audit_gate(
            "c1_per_class_schema",
            ok_cols,
            evidence,
            "Export C1 per-class metrics with the reviewer-required schema.",
        )
    )
    seven_ok = False
    support_evidence = f"path={per_class}, not_read"
    if os.path.exists(per_class):
        try:
            df = pd.read_csv(per_class)
            support = {
                str(row["class"]): int(row["support"]) for _, row in df.iterrows()
            }
            expected = set(config.CANCER_CLASSES)
            seven_ok = (
                set(df["class"].astype(str)) == expected
                and all(support.get(name, 0) > 0 for name in config.CANCER_CLASSES)
            )
            support_evidence = f"support={support}"
        except Exception as exc:
            support_evidence = f"path={per_class}, read_error={exc}"
    gates.append(
        _audit_gate(
            "c1_all_seven_classes_nonzero",
            seven_ok,
            support_evidence,
            "Run C1 on the uncapped balanced_test split with all seven classes present.",
        )
    )
    loaded, evidence = _checkpoint_loaded(report_path)
    gates.append(
        _audit_gate(
            "c1_real_checkpoint_used",
            loaded,
            evidence,
            "Regenerate C1 with a trained checkpoint and without --allow-random-init.",
        )
    )
    return gates


def _audit_c2(c2_dir):
    gates = []
    table = os.path.join(c2_dir, "metrics", "ablation_table.csv")
    summary = os.path.join(c2_dir, "benchmarks", "ablation_summary.png")
    conf = os.path.join(c2_dir, "benchmarks", "ablation_confusion_matrices.png")
    report_path = os.path.join(c2_dir, "metrics", "ablation_report.json")
    gates.extend(
        [
            _file_gate("c2_ablation_table_exists", table),
            _file_gate("c2_ablation_summary_plot_exists", summary),
            _file_gate("c2_confusion_grid_exists", conf),
        ]
    )
    ok_cols, evidence = _csv_columns(
        table, ["config", "accuracy", "macro_f1", "params_M", "samples_per_s"]
    )
    gates.append(
        _audit_gate(
            "c2_ablation_table_schema",
            ok_cols,
            evidence,
            "Export C2 ablation_table.csv with reviewer-required columns.",
        )
    )
    four_ok = False
    evidence = f"path={table}, not_read"
    if os.path.exists(table):
        try:
            df = pd.read_csv(table)
            seen = set(df["config"].astype(str))
            expected = {"YOLO+CNN+CINN", "YOLO+CNN", "CNN+CINN", "YOLO+CINN"}
            four_ok = expected.issubset(seen)
            evidence = f"seen={sorted(seen)}, expected={sorted(expected)}"
        except Exception as exc:
            evidence = f"path={table}, read_error={exc}"
    gates.append(
        _audit_gate(
            "c2_all_four_configs_present",
            four_ok,
            evidence,
            "Run paper-c2-ablation on the trained full checkpoint.",
        )
    )
    loaded, evidence = _checkpoint_loaded(report_path)
    gates.append(
        _audit_gate(
            "c2_real_checkpoint_used",
            loaded,
            evidence,
            "Regenerate C2 with a trained checkpoint and without --allow-random-init.",
        )
    )
    return gates


def _audit_c3(c3_dir):
    gates = []
    summary = os.path.join(c3_dir, "metrics", "seed_summary.csv")
    ci = os.path.join(c3_dir, "metrics", "bootstrap_ci.csv")
    plot = os.path.join(c3_dir, "plots", "seed_stability_bars.png")
    gates.extend(
        [
            _file_gate("c3_seed_summary_exists", summary),
            _file_gate("c3_bootstrap_ci_exists", ci),
            _file_gate("c3_seed_stability_plot_exists", plot),
        ]
    )
    ok_cols, evidence = _csv_columns(
        summary,
        [
            "seed",
            "accuracy",
            "macro_f1",
            "precision_healthy",
            "recall_healthy",
            "f1_healthy",
            "precision_cll",
            "recall_cll",
            "f1_cll",
            "f1_mpn",
        ],
    )
    gates.append(
        _audit_gate(
            "c3_seed_summary_schema",
            ok_cols,
            evidence,
            "Export C3 seed_summary.csv with reviewer-required columns.",
        )
    )
    seed_ok = False
    source_ok = False
    evidence = f"path={summary}, not_read"
    if os.path.exists(summary):
        try:
            df = pd.read_csv(summary)
            seeds = sorted(set(df["seed"].astype(int).tolist()))
            expected = {42, 43, 44, 45, 46}
            seed_ok = expected.issubset(set(seeds))
            source_files = df.get("source_file", pd.Series(dtype=str)).astype(str)
            source_ok = len(source_files) >= 5 and not source_files.str.startswith("/tmp/").any()
            evidence = f"seeds={seeds}, source_files={source_files.tolist()}"
        except Exception as exc:
            evidence = f"path={summary}, read_error={exc}"
    gates.append(
        _audit_gate(
            "c3_five_required_seeds_present",
            seed_ok,
            evidence,
            "Train/export results for seeds 42, 43, 44, 45, and 46.",
        )
    )
    gates.append(
        _audit_gate(
            "c3_not_tmp_debug_sources",
            source_ok,
            evidence,
            "Regenerate C3 from real project seed folders, not /tmp debug inputs.",
        )
    )
    ok_cols, evidence = _csv_columns(
        ci, ["metric", "mean", "std", "ci_lower_95", "ci_upper_95"]
    )
    gates.append(
        _audit_gate(
            "c3_bootstrap_ci_schema",
            ok_cols,
            evidence,
            "Export C3 bootstrap_ci.csv with reviewer-required columns.",
        )
    )
    return gates


def _audit_checkpoint_experiment(
    prefix,
    exp_dir,
    *,
    report_name,
    required_files,
    csv_checks,
):
    gates = []
    for name, path in required_files:
        gates.append(_file_gate(name, os.path.join(exp_dir, path)))
    for name, path, columns in csv_checks:
        ok_cols, evidence = _csv_columns(os.path.join(exp_dir, path), columns)
        gates.append(
            _audit_gate(
                name,
                ok_cols,
                evidence,
                f"Regenerate {prefix.upper()} with the reviewer-required schema.",
            )
        )
    loaded, evidence = _checkpoint_loaded(os.path.join(exp_dir, "metrics", report_name))
    gates.append(
        _audit_gate(
            f"{prefix}_real_checkpoint_used",
            loaded,
            evidence,
            f"Regenerate {prefix.upper()} with a trained checkpoint and without --allow-random-init.",
        )
    )
    return gates


def run_category_c_audit(config: Config, *, result_dirs: dict):
    os.makedirs(config.METRICS_DIR, exist_ok=True)
    gates = []
    gates.extend(_audit_c1(result_dirs["c1"], config))
    gates.extend(_audit_c2(result_dirs["c2"]))
    gates.extend(_audit_c3(result_dirs["c3"]))
    gates.extend(
        _audit_checkpoint_experiment(
            "c4",
            result_dirs["c4"],
            report_name="calibration_report.json",
            required_files=[
                ("c4_reliability_before_after_exists", "plots/reliability_before_after.png"),
                ("c4_calibration_summary_exists", "metrics/calibration_summary.csv"),
                ("c4_calibration_logits_exists", "metrics/calibration_logits.csv"),
            ],
            csv_checks=[
                (
                    "c4_calibration_summary_schema",
                    "metrics/calibration_summary.csv",
                    ["method", "T", "mean_confidence", "ECE", "MCE"],
                )
            ],
        )
    )
    gates.extend(
        _audit_checkpoint_experiment(
            "c5",
            result_dirs["c5"],
            report_name="c5_report.json",
            required_files=[
                ("c5_latent_tsne_exists", "plots/latent_space_tsne.png"),
                ("c5_latent_umap_exists", "plots/latent_space_umap.png"),
                ("c5_latent_separation_exists", "metrics/latent_separation.csv"),
            ],
            csv_checks=[
                (
                    "c5_latent_separation_schema",
                    "metrics/latent_separation.csv",
                    [
                        "class",
                        "cluster_centroid_distance_to_nearest_neighbor",
                        "silhouette_score",
                    ],
                )
            ],
        )
    )
    gates.extend(
        _audit_checkpoint_experiment(
            "c6",
            result_dirs["c6"],
            report_name="c6_report.json",
            required_files=[
                ("c6_robustness_bar_exists", "plots/robustness_bar.png"),
                ("c6_robustness_heatmap_exists", "plots/robustness_heatmap.png"),
                ("c6_robustness_summary_exists", "metrics/robustness_summary.csv"),
            ],
            csv_checks=[
                (
                    "c6_robustness_summary_schema",
                    "metrics/robustness_summary.csv",
                    [
                        "corruption",
                        "severity",
                        "accuracy",
                        "macro_f1",
                        "ece",
                        "accuracy_drop",
                        "f1_drop",
                    ],
                )
            ],
        )
    )
    gates.extend(
        _audit_checkpoint_experiment(
            "c7",
            result_dirs["c7"],
            report_name="c7_report.json",
            required_files=[
                ("c7_gradcam_grid_exists", "plots/gradcam_grid.png"),
                ("c7_focus_regions_exists", "metrics/gradcam_focus_regions.csv"),
            ],
            csv_checks=[
                (
                    "c7_focus_regions_schema",
                    "metrics/gradcam_focus_regions.csv",
                    [
                        "class",
                        "cell_id",
                        "predicted_class",
                        "confidence",
                        "peak_activation_region",
                    ],
                )
            ],
        )
    )

    failures = [gate for gate in gates if gate["status"] != "pass"]
    overall = "ready" if not failures else "not_ready"
    report = {
        "overall_status": overall,
        "result_dirs": result_dirs,
        "gates": gates,
        "blocking_failures": failures,
    }
    json_path = os.path.join(config.METRICS_DIR, "category_c_readiness_report.json")
    md_path = os.path.join(config.METRICS_DIR, "category_c_readiness_report.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    lines = [
        "# Category C Readiness Report",
        "",
        f"Overall status: **{overall}**",
        "",
        "## Gates",
    ]
    for gate in gates:
        lines.append(
            f"- **{gate['status'].upper()}** `{gate['name']}`: {gate['evidence']}"
        )
        if gate["status"] != "pass" and gate.get("action"):
            lines.append(f"  Action: {gate['action']}")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    report["paths"] = {"json": json_path, "markdown": md_path}
    return report
