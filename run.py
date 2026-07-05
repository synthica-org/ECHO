import os
import sys
import argparse
import json
import re

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.config import (
    Config,
    configure_matplotlib_cache,
    set_global_seed,
    dump_run_config,
)

configure_matplotlib_cache()

from src.data import (
    DatasetLoader,
    CellDataset,
    scope_to_active_cancer_classes,
    split_by_patient,
    build_balanced_eval,
    direct_diagnosis_rows,
    export_dataset_stats,
    find_image_root,
    compute_class_weights,
    class_weights_for_loss,
    subsample_splits_by_patient,
)
from src.labels import MORPHOLOGY_PRIOR_DIM


def _auto_num_workers(config: Config) -> int:
    requested = int(getattr(config, "DATALOADER_WORKERS", -1))
    if requested >= 0:
        return requested
    # On macOS/Windows the spawn-based worker startup + tensor IPC costs more than the
    # augmentation it parallelizes (measured: workers slow MPS down), so stay serial.
    if sys.platform.startswith(("darwin", "win")):
        return 0
    cores = os.cpu_count() or 2
    if str(config.DEVICE).startswith("cuda"):
        return min(8, max(2, cores // 2))
    return min(4, max(1, cores // 2))


def _seed_worker(worker_id: int):
    """Give every dataloader worker a fixed, reproducible seed derived from the loader's
    base seed so a multi-worker run is as deterministic as a single-process one."""
    import random as _random

    base_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(base_seed + worker_id)
    _random.seed(base_seed + worker_id)


def _loader_generator(config: Config):
    g = torch.Generator()
    g.manual_seed(int(config.SEED))
    return g


def _set_results_dir(config: Config, results_dir: str):
    Config.RESULTS_DIR = results_dir
    Config.MODEL_DIR = os.path.join(results_dir, "models")
    Config.PLOTS_DIR = os.path.join(results_dir, "plots")
    Config.METRICS_DIR = os.path.join(results_dir, "metrics")
    Config.BENCHMARK_DIR = os.path.join(results_dir, "benchmarks")
    config.RESULTS_DIR = Config.RESULTS_DIR
    config.MODEL_DIR = Config.MODEL_DIR
    config.PLOTS_DIR = Config.PLOTS_DIR
    config.METRICS_DIR = Config.METRICS_DIR
    config.BENCHMARK_DIR = Config.BENCHMARK_DIR


def _set_artifact_dirs(config: Config, *, model_dir, plots_dir, metrics_dir, benchmark_dir=None):
    Config.MODEL_DIR = model_dir
    Config.PLOTS_DIR = plots_dir
    Config.METRICS_DIR = metrics_dir
    if benchmark_dir is not None:
        Config.BENCHMARK_DIR = benchmark_dir
    config.MODEL_DIR = Config.MODEL_DIR
    config.PLOTS_DIR = Config.PLOTS_DIR
    config.METRICS_DIR = Config.METRICS_DIR
    config.BENCHMARK_DIR = Config.BENCHMARK_DIR
    config.create_dirs()


def _sync_config_class(config: Config):
    for key in dir(config):
        if key.isupper():
            try:
                setattr(Config, key, getattr(config, key))
            except Exception:
                pass


def _cap_or_none(value):
    if value is None:
        return None
    value = int(value)
    return None if value <= 0 else value


def _plot_suite_summary(summary: pd.DataFrame, plots_dir: str, suite_name: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(plots_dir, exist_ok=True)
    if summary.empty:
        return []

    written = []
    metric_rows = summary[
        summary.get("kind", pd.Series(dtype=str)).isin(
            ["diagnostic_variant", "neural", "cnn_baseline", "fast_ml"]
        )
    ].copy()
    for col in ["eval_accuracy", "eval_macro_f1", "eval_balanced_acc"]:
        if col in metric_rows:
            metric_rows[col] = pd.to_numeric(metric_rows[col], errors="coerce")
    metric_rows = metric_rows.dropna(
        subset=["eval_accuracy", "eval_macro_f1", "eval_balanced_acc"],
        how="all",
    )
    if len(metric_rows):
        metric_rows["label"] = metric_rows["model"].astype(str) + "\n" + metric_rows[
            "kind"
        ].astype(str)
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
        for ax, col, title in [
            (axes[0], "eval_accuracy", "Accuracy"),
            (axes[1], "eval_macro_f1", "Macro-F1"),
            (axes[2], "eval_balanced_acc", "Balanced Accuracy"),
        ]:
            vals = metric_rows[col].fillna(0.0).to_numpy(dtype=float)
            ax.bar(metric_rows["label"], vals, color="#3b6ea8", alpha=0.85)
            ax.set_title(title)
            ax.set_ylim(0, 1)
            ax.grid(axis="y", alpha=0.25)
            ax.tick_params(axis="x", rotation=45, labelsize=8)
        fig.suptitle(f"{suite_name} model evaluation")
        fig.tight_layout()
        path = os.path.join(plots_dir, f"{suite_name}_model_metrics.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    diagnosis_cols = [
        "diagnosis_balanced_test_accuracy",
        "diagnosis_balanced_test_macro_f1",
        "diagnosis_balanced_test_balanced_acc",
    ]
    if any(col in metric_rows for col in diagnosis_cols):
        diagnosis_rows = metric_rows.copy()
        for col in diagnosis_cols:
            if col in diagnosis_rows:
                diagnosis_rows[col] = pd.to_numeric(diagnosis_rows[col], errors="coerce")
        available_diag = [col for col in diagnosis_cols if col in diagnosis_rows]
        diagnosis_rows = diagnosis_rows.dropna(subset=available_diag, how="all")
        if len(diagnosis_rows):
            if "label" not in diagnosis_rows:
                diagnosis_rows["label"] = (
                    diagnosis_rows["model"].astype(str)
                    + "\n"
                    + diagnosis_rows["kind"].astype(str)
                )
            fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
            for ax, col, title in [
                (axes[0], "diagnosis_balanced_test_accuracy", "Direct Accuracy"),
                (axes[1], "diagnosis_balanced_test_macro_f1", "Direct Macro-F1"),
                (
                    axes[2],
                    "diagnosis_balanced_test_balanced_acc",
                    "Direct Balanced Accuracy",
                ),
            ]:
                vals = (
                    diagnosis_rows[col].fillna(0.0).to_numpy(dtype=float)
                    if col in diagnosis_rows
                    else np.zeros(len(diagnosis_rows), dtype=float)
                )
                ax.bar(diagnosis_rows["label"], vals, color="#8c5a2b", alpha=0.85)
                ax.set_title(title)
                ax.set_ylim(0, 1)
                ax.grid(axis="y", alpha=0.25)
                ax.tick_params(axis="x", rotation=45, labelsize=8)
            fig.suptitle(f"{suite_name} direct-diagnosis evaluation")
            fig.tight_layout()
            path = os.path.join(plots_dir, f"{suite_name}_diagnosis_metrics.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            written.append(path)

    trained_rows = summary[
        summary.get("kind", pd.Series(dtype=str)).isin(
            ["diagnostic_variant", "neural", "cnn_baseline"]
        )
    ].copy()
    for col in ["last_overfit_score", "mean_epoch_seconds", "speed_drift_ratio"]:
        if col in trained_rows:
            trained_rows[col] = pd.to_numeric(trained_rows[col], errors="coerce")
    trained_rows = trained_rows.dropna(
        subset=["last_overfit_score", "mean_epoch_seconds", "speed_drift_ratio"],
        how="all",
    )
    if len(trained_rows):
        labels = trained_rows["model"].astype(str)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for ax, col, title, yline in [
            (axes[0], "last_overfit_score", "Final Overfit Score", 0.3),
            (axes[1], "mean_epoch_seconds", "Mean Epoch Seconds", None),
            (axes[2], "speed_drift_ratio", "Speed Drift Ratio", 1.2),
        ]:
            vals = trained_rows[col].fillna(0.0).to_numpy(dtype=float)
            ax.bar(labels, vals, color="#477f64", alpha=0.85)
            if yline is not None:
                ax.axhline(yline, color="#b35c1e", linestyle="--", linewidth=1)
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.25)
            ax.tick_params(axis="x", rotation=45, labelsize=8)
        fig.suptitle(f"{suite_name} overfit and speed checks")
        fig.tight_layout()
        path = os.path.join(plots_dir, f"{suite_name}_overfit_speed.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    throughput_rows = summary[summary.get("kind", pd.Series(dtype=str)) == "throughput"].copy()
    if len(throughput_rows) and "throughput_mean" in throughput_rows:
        throughput_rows["throughput_mean"] = pd.to_numeric(
            throughput_rows["throughput_mean"], errors="coerce"
        )
        throughput_rows = throughput_rows.dropna(subset=["throughput_mean"])
        if len(throughput_rows):
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.barh(
                throughput_rows["model"].astype(str),
                throughput_rows["throughput_mean"].to_numpy(dtype=float),
                color="#7a5c9e",
                alpha=0.85,
            )
            ax.set_xlabel("Samples / second")
            ax.set_title(f"{suite_name} throughput")
            ax.grid(axis="x", alpha=0.25)
            fig.tight_layout()
            path = os.path.join(plots_dir, f"{suite_name}_throughput.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            written.append(path)

    for path in written:
        print(f"wrote {path}")
    return written


def _secondary_eval_loaders(bundle, primary_split: str):
    loaders = getattr(bundle, "loaders", {}) or {}
    out = {}
    for split_name in ("diagnosis_balanced_test", "diagnosis_test"):
        loader = loaders.get(split_name)
        if loader is not None and split_name != primary_split:
            out[split_name] = loader
    return out


def _secondary_eval_frames(bundle, primary_split: str):
    splits = getattr(bundle, "splits", {}) or {}
    out = {}
    for split_name in ("diagnosis_balanced_test", "diagnosis_test"):
        df = splits.get(split_name)
        if df is not None and len(df) and split_name != primary_split:
            out[split_name] = df
    return out


def _trainer_secondary_eval_columns(trainer, bundle, config):
    columns = {}
    old_val_cap = config.MAX_VAL_BATCHES_PER_EPOCH
    config.MAX_VAL_BATCHES_PER_EPOCH = None
    try:
        for split_name, loader in _secondary_eval_loaders(
            bundle, config.PRIMARY_EVAL_SPLIT
        ).items():
            metrics, store = trainer.evaluate(loader, f"Eval-{split_name}")
            labels = np.array(store.get("cancer_labels", []))
            prefix = split_name
            columns[f"{prefix}_n_eval"] = int(len(labels))
            columns[f"{prefix}_n_classes"] = int(len(set(labels.tolist()))) if len(labels) else 0
            columns[f"{prefix}_accuracy"] = metrics.get("cancer_acc")
            columns[f"{prefix}_macro_f1"] = metrics.get("cancer_macro_f1")
            columns[f"{prefix}_balanced_acc"] = metrics.get("cancer_balanced_acc")
            columns[f"{prefix}_ece"] = metrics.get("ece")
    finally:
        config.MAX_VAL_BATCHES_PER_EPOCH = old_val_cap
    return columns


def _read_json_file(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _flatten_numeric_values(value):
    if isinstance(value, dict):
        out = []
        for item in value.values():
            out.extend(_flatten_numeric_values(item))
        return out
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            out.extend(_flatten_numeric_values(item))
        return out
    if isinstance(value, (int, float, np.integer, np.floating)):
        return [float(value)]
    return []


def _readiness_gate(name, passed, evidence, action="", severity="required"):
    return {
        "name": name,
        "status": "pass" if passed else "fail",
        "severity": severity,
        "evidence": evidence,
        "action": action,
    }


def _write_readiness_reports(report, metrics_dir):
    os.makedirs(metrics_dir, exist_ok=True)
    json_path = os.path.join(metrics_dir, "paper_readiness_report.json")
    md_path = os.path.join(metrics_dir, "paper_readiness_report.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)

    lines = [
        "# Paper Readiness Report",
        "",
        f"Overall status: **{report['overall_status']}**",
        "",
        "## Gates",
    ]
    for gate in report["gates"]:
        lines.append(
            f"- **{gate['status'].upper()}** `{gate['name']}`: {gate['evidence']}"
        )
        if gate.get("action") and gate.get("status") != "pass":
            lines.append(f"  Action: {gate['action']}")
    lines.extend(
        [
            "",
            "## Conclusion Use",
            report["conclusion_use"],
            "",
        ]
    )
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return json_path, md_path


def _audit_summary_artifacts(results_dir, suite_name, target_epochs, min_macro_f1, config):
    metrics_dir = os.path.join(results_dir, "metrics")
    plots_dir = os.path.join(results_dir, "plots")
    summary_path = os.path.join(metrics_dir, f"{suite_name}_summary.csv")
    gates = []
    summary = None
    if os.path.exists(summary_path):
        summary = pd.read_csv(summary_path)
    gates.append(
        _readiness_gate(
            f"{suite_name}_summary_exists",
            summary is not None and len(summary) > 0,
            f"path={summary_path}, rows={0 if summary is None else len(summary)}",
            "Run the full suite before using benchmark conclusions."
            if summary is None or not len(summary)
            else "",
        )
    )
    if summary is None or not len(summary):
        return gates, None

    model_rows = summary[
        summary.get("kind", pd.Series(dtype=str)).isin(
            ["diagnostic_variant", "neural", "cnn_baseline"]
        )
    ].copy()
    if len(model_rows) and {"epochs_completed", "target_epochs"}.issubset(model_rows.columns):
        completed = pd.to_numeric(model_rows["epochs_completed"], errors="coerce")
        target = pd.to_numeric(model_rows["target_epochs"], errors="coerce")
        equal_epoch_ok = bool(
            completed.notna().all()
            and target.notna().all()
            and (completed == target).all()
            and (target == int(target_epochs)).all()
        )
        evidence = (
            f"trained_models={len(model_rows)}, target_epochs="
            f"{sorted(target.dropna().astype(int).unique().tolist())}, "
            f"epochs_completed={sorted(completed.dropna().astype(int).unique().tolist())}"
        )
    else:
        equal_epoch_ok = False
        evidence = "summary lacks epochs_completed/target_epochs for neural rows"
    gates.append(
        _readiness_gate(
            "equal_epoch_training",
            equal_epoch_ok,
            evidence,
            f"Run `{suite_name}-suite --epochs {target_epochs}` without caps for all neural architectures.",
        )
    )

    expected_diag = {"full", "yolo_cnn", "cnn_cinn", "yolo_cinn"}
    diag_seen = set(
        summary.loc[summary.get("kind", "") == "diagnostic_variant", "model"].astype(str)
        if "kind" in summary and "model" in summary
        else []
    )
    gates.append(
        _readiness_gate(
            "all_diagnostic_variants_present",
            expected_diag.issubset(diag_seen),
            f"seen={sorted(diag_seen)}, expected={sorted(expected_diag)}",
            "Train every diagnostic variant in the same suite run.",
        )
    )

    expected_baselines = {"resnet18", "resnet50", "efficientnet_b0", "efficientnet_b3"}
    baseline_seen = set(
        summary.loc[summary.get("kind", "") == "cnn_baseline", "model"].astype(str)
        if "kind" in summary and "model" in summary
        else []
    )
    gates.append(
        _readiness_gate(
            "cnn_baselines_present",
            expected_baselines.issubset(baseline_seen),
            f"seen={sorted(baseline_seen)}, expected={sorted(expected_baselines)}",
            "Run full50-suite without --skip-baselines.",
        )
    )

    fast_rows = summary[summary.get("kind", pd.Series(dtype=str)) == "fast_ml"]
    fast_status = (
        fast_rows["status"].fillna("ok")
        if "status" in fast_rows
        else pd.Series(["ok"] * len(fast_rows), index=fast_rows.index)
    )
    ok_fast = fast_rows[fast_status == "ok"]
    gates.append(
        _readiness_gate(
            "fast_ml_classifiers_present",
            len(ok_fast) >= 5,
            f"ok_fast_models={ok_fast['model'].astype(str).tolist() if 'model' in ok_fast else []}",
            "Run the fast ML suite with the enabled classical classifiers.",
        )
    )

    metric_rows = summary[
        summary.get("kind", pd.Series(dtype=str)).isin(
            ["diagnostic_variant", "neural", "cnn_baseline", "fast_ml"]
        )
    ].copy()
    macro = (
        pd.to_numeric(metric_rows["eval_macro_f1"], errors="coerce")
        if "eval_macro_f1" in metric_rows
        else pd.Series(dtype=float)
    )
    acc = (
        pd.to_numeric(metric_rows["eval_accuracy"], errors="coerce")
        if "eval_accuracy" in metric_rows
        else pd.Series(dtype=float)
    )
    metric_ok = bool(
        len(macro.dropna()) > 0
        and float(macro.max()) >= float(min_macro_f1)
        and (len(acc.dropna()) == 0 or float(acc.max()) < 0.995)
    )
    gates.append(
        _readiness_gate(
            "accuracy_realistic_and_high_enough",
            metric_ok,
            f"max_macro_f1={None if not len(macro.dropna()) else round(float(macro.max()), 4)}, "
            f"max_accuracy={None if not len(acc.dropna()) else round(float(acc.max()), 4)}, "
            f"min_macro_f1_required={min_macro_f1}, perfect_accuracy_limit=0.995",
            "Do not claim strong performance until macro-F1 is high without near-perfect suspicious accuracy.",
        )
    )

    overfit = (
        pd.to_numeric(model_rows["last_overfit_score"], errors="coerce")
        if "last_overfit_score" in model_rows
        else pd.Series(dtype=float)
    )
    overfit_ok = bool(len(overfit.dropna()) > 0 and float(overfit.max()) <= 0.30)
    gates.append(
        _readiness_gate(
            "minimal_overfitting",
            overfit_ok,
            f"max_last_overfit_score={None if not len(overfit.dropna()) else round(float(overfit.max()), 4)}",
            "Inspect overfitting plots and tune regularization/data before claiming minimal overfit.",
        )
    )

    drift = (
        pd.to_numeric(model_rows["speed_drift_ratio"], errors="coerce")
        if "speed_drift_ratio" in model_rows
        else pd.Series(dtype=float)
    )
    drift_ok = bool(
        len(drift.dropna()) > 0
        and float(drift.max()) <= float(config.SPEED_STABILITY_WARN_RATIO)
    )
    gates.append(
        _readiness_gate(
            "speed_stability",
            drift_ok,
            f"max_speed_drift_ratio={None if not len(drift.dropna()) else round(float(drift.max()), 4)}, "
            f"limit={config.SPEED_STABILITY_WARN_RATIO}",
            "Investigate dataloader/device throughput drift before claiming stable training speed.",
        )
    )

    direct_cols = [
        "diagnosis_balanced_test_accuracy",
        "diagnosis_balanced_test_macro_f1",
        "diagnosis_balanced_test_balanced_acc",
    ]
    direct_metric_ok = all(col in metric_rows.columns for col in direct_cols) and bool(
        metric_rows[direct_cols].apply(pd.to_numeric, errors="coerce").notna().any().any()
    )
    gates.append(
        _readiness_gate(
            "direct_diagnosis_secondary_metrics_present",
            direct_metric_ok,
            f"required_columns={direct_cols}",
            "Use the updated suite code so every model row carries direct-diagnosis secondary metrics.",
        )
    )

    expected_plots = [
        f"{suite_name}_model_metrics.png",
        f"{suite_name}_overfit_speed.png",
        f"{suite_name}_throughput.png",
    ]
    if direct_metric_ok:
        expected_plots.append(f"{suite_name}_diagnosis_metrics.png")
    missing_plots = [
        name for name in expected_plots if not os.path.exists(os.path.join(plots_dir, name))
    ]
    gates.append(
        _readiness_gate(
            "paper_plots_exist",
            not missing_plots,
            f"plots_dir={plots_dir}, missing={missing_plots}",
            "Regenerate suite summary plots before writing paper figures.",
        )
    )
    return gates, summary


def cmd_audit_paper_readiness(
    config,
    *,
    results_dir,
    suite_name,
    target_epochs,
    min_macro_f1,
    skip_split_rebuild,
    controlled_manifest,
    controlled_dataset,
    skip_controlled_contract,
):
    _set_results_dir(config, os.path.abspath(results_dir))
    config.create_dirs()
    gates = []

    normalized_path = os.path.join(config.NORMALIZED_DATA_DIR, "normalization_summary.json")
    normalized = _read_json_file(normalized_path)
    quality = (normalized or {}).get("quality", {})
    gates.append(
        _readiness_gate(
            "normalized_real_data_exists",
            bool(normalized and normalized.get("n_rows", 0) > 0),
            f"path={normalized_path}, n_rows={(normalized or {}).get('n_rows')}",
            "Run `python run.py normalize-datasets --manifest data/datasets.json`.",
        )
    )
    gates.append(
        _readiness_gate(
            "normalization_no_duplicate_or_missing_paths",
            bool(
                normalized
                and quality.get("duplicate_image_paths", 1) == 0
                and quality.get("missing_image_paths", 1) == 0
            ),
            f"duplicates={quality.get('duplicate_image_paths')}, missing={quality.get('missing_image_paths')}",
            "Fix duplicate or missing image paths before training.",
        )
    )
    gates.append(
        _readiness_gate(
            "condition_vector_schema",
            bool(normalized and quality.get("condition_vector_dim") == MORPHOLOGY_PRIOR_DIM),
            f"condition_vector_dim={quality.get('condition_vector_dim')}, expected={MORPHOLOGY_PRIOR_DIM}",
            "Normalize every dataset into the fixed condition vector schema.",
        )
    )

    if not skip_controlled_contract:
        from src.controlled_contract import validate_controlled_dataset_contract

        contract_report = validate_controlled_dataset_contract(
            manifest_path=controlled_manifest,
            dataset_name=controlled_dataset,
            output_dir=config.METRICS_DIR,
            config=config,
        )
        gates.append(
            _readiness_gate(
                "controlled_dataset_contract_ready",
                contract_report.get("overall_status") == "ready",
                f"status={contract_report.get('overall_status')}, report={contract_report.get('paths', {}).get('markdown')}",
                "Populate and validate the controlled cohort before paper-ready clinical conclusions.",
            )
        )

    if not skip_split_rebuild:
        build_split_dataframes(config)
    dataset_stats_path = os.path.join(config.METRICS_DIR, "dataset_stats.json")
    dataset_stats = _read_json_file(dataset_stats_path)
    leakage = (dataset_stats or {}).get("leakage_checks", {})
    overlap_values = _flatten_numeric_values(leakage)
    gates.append(
        _readiness_gate(
            "patient_and_image_leakage_zero",
            bool(dataset_stats and overlap_values and max(overlap_values) == 0),
            f"path={dataset_stats_path}, max_overlap={None if not overlap_values else int(max(overlap_values))}",
            "Fix patient/image overlap before using held-out metrics.",
        )
    )

    balanced = (dataset_stats or {}).get("splits", {}).get("balanced_test", {})
    class_counts = balanced.get("class_counts", {})
    nonzero_counts = [int(v) for v in class_counts.values() if int(v) > 0]
    balanced_ok = bool(
        balanced
        and balanced.get("n_classes_present") == config.NUM_CANCER
        and len(set(nonzero_counts)) == 1
    )
    gates.append(
        _readiness_gate(
            "balanced_eval_all_classes_equal",
            balanced_ok,
            f"n_classes_present={balanced.get('n_classes_present')}, class_counts={class_counts}",
            "Use patient-balanced evaluation with every class represented equally.",
        )
    )

    readiness = (dataset_stats or {}).get("clinical_claim_readiness", {})
    direct_ready = bool(readiness.get("all_classes_direct_diagnosis_ready"))
    gates.append(
        _readiness_gate(
            "direct_diagnosis_all_classes_ready",
            direct_ready,
            f"ready={readiness.get('ready_classes')}, not_ready={readiness.get('not_ready_classes')}",
            "Populate the trusted controlled cohort before making all-class clinical diagnosis claims.",
        )
    )

    summary_gates, summary = _audit_summary_artifacts(
        config.RESULTS_DIR,
        suite_name,
        target_epochs,
        min_macro_f1,
        config,
    )
    gates.extend(summary_gates)

    preflight_candidates = [
        os.path.join(config.METRICS_DIR, "training_preflight_report.json"),
        os.path.join(
            config.BASE_DIR,
            "results_preflight",
            "metrics",
            "training_preflight_report.json",
        ),
    ]
    preflight_report = None
    preflight_path = None
    for candidate in preflight_candidates:
        preflight_report = _read_json_file(candidate)
        if preflight_report is not None:
            preflight_path = candidate
            break
    summary_speed_ok = False
    if summary is not None and len(summary):
        speed_cols = {"mean_epoch_seconds", "speed_drift_ratio"}
        if speed_cols.issubset(summary.columns):
            speed_values = summary[list(speed_cols)].apply(pd.to_numeric, errors="coerce")
            summary_speed_ok = bool(speed_values.notna().any().any())
    preflight_ok = bool(preflight_report and preflight_report.get("status") == "ready")
    gates.append(
        _readiness_gate(
            "training_speed_evidence",
            summary_speed_ok or preflight_ok,
            f"suite_speed_columns_present={summary_speed_ok}, "
            f"preflight_status={(preflight_report or {}).get('status')}, "
            f"preflight_path={preflight_path}",
            "Run `python run.py training-preflight` on final hardware or complete the full suite with speed reports.",
        )
    )

    shortcut_path = os.path.join(config.METRICS_DIR, "shortcut_audit_report.json")
    shortcut_report = _read_json_file(shortcut_path)
    shortcut_risks = (shortcut_report or {}).get("shortcut_risks", [])
    shortcut_ok = bool(shortcut_report and shortcut_report.get("overall_status") == "pass")
    gates.append(
        _readiness_gate(
            "metadata_shortcut_audit_passed",
            shortcut_ok,
            f"path={shortcut_path}, status={(shortcut_report or {}).get('overall_status')}, "
            f"risks={shortcut_risks}",
            "Run `python run.py shortcut-audit --out <results-dir>` and fix source/path confounding before paper claims.",
        )
    )

    required_failures = [
        gate for gate in gates if gate["severity"] == "required" and gate["status"] != "pass"
    ]
    overall_status = "ready" if not required_failures else "not_ready"
    if direct_ready:
        conclusion_use = (
            "The artifacts support direct-diagnosis claims for all configured classes, "
            "subject to the metric and overfitting gates above."
        )
    else:
        conclusion_use = (
            "Current artifacts do not support all-class clinical diagnosis conclusions. "
            "Use public morphology results as weak-label pipeline evidence and direct-diagnosis "
            "rows only for the classes marked ready."
        )

    report = {
        "overall_status": overall_status,
        "results_dir": config.RESULTS_DIR,
        "suite_name": suite_name,
        "target_epochs": int(target_epochs),
        "min_macro_f1": float(min_macro_f1),
        "normalization_summary": normalized_path,
        "dataset_stats": dataset_stats_path,
        "suite_summary": os.path.join(
            config.RESULTS_DIR, "metrics", f"{suite_name}_summary.csv"
        ),
        "gates": gates,
        "conclusion_use": conclusion_use,
    }
    _write_readiness_reports(report, config.METRICS_DIR)
    print(f"paper readiness: {overall_status}")
    return report


def cmd_validate_controlled_dataset(config, *, manifest, dataset, out):
    from src.controlled_contract import validate_controlled_dataset_contract

    output_dir = out or config.METRICS_DIR
    report = validate_controlled_dataset_contract(
        manifest_path=manifest,
        dataset_name=dataset,
        output_dir=output_dir,
        config=config,
    )
    print(f"controlled dataset contract: {report['overall_status']}")
    for key, path in report.get("paths", {}).items():
        print(f"  {key}: {path}")
    return report


def cmd_write_controlled_template(config, *, manifest, dataset, out):
    from src.controlled_contract import write_controlled_metadata_template

    result = write_controlled_metadata_template(
        manifest_path=manifest,
        dataset_name=dataset,
        output_dir=out,
        config=config,
    )
    print("controlled metadata template")
    for key, path in result.get("paths", {}).items():
        print(f"  {key}: {path}")
    return result


def _sync_device():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        try:
            torch.mps.synchronize()
        except Exception:
            pass


def _write_training_preflight_report(report, metrics_dir):
    os.makedirs(metrics_dir, exist_ok=True)
    json_path = os.path.join(metrics_dir, "training_preflight_report.json")
    md_path = os.path.join(metrics_dir, "training_preflight_report.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)

    lines = [
        "# Training Preflight Report",
        "",
        f"Status: **{report['status']}**",
        f"Device: `{report['device']}`",
        f"Variant: `{report['variant']}`",
        f"Estimated seconds/epoch: `{report['estimated_seconds_per_epoch']}`",
        f"Target seconds/epoch: `{report['target_seconds_per_epoch']}`",
        "",
        "## Evidence",
        f"- Probe batches: {report['probe_batches_completed']}",
        f"- Probe samples: {report['probe_samples']}",
        f"- Probe seconds: {report['probe_seconds']}",
        f"- Train rows: {report['train_rows']}",
        f"- Train batches/epoch: {report['train_batches_per_epoch']}",
        f"- Samples/second: {report['training_samples_per_second']}",
        f"- Projected full50 neural-hours for selected variant: {report['projected_variant_hours_50_epochs']}",
        "",
        "## Recommendation",
        report["recommendation"],
    ]
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return {"json": json_path, "markdown": md_path}


def cmd_training_preflight(
    config,
    *,
    out,
    variant,
    image_size,
    batch_size,
    workers,
    probe_batches,
    target_epoch_seconds,
    pretrained,
):
    from src.models import DiagnosticModel
    from src.train import Trainer

    _set_results_dir(config, os.path.abspath(out))
    config.IMAGE_SIZE = int(image_size)
    config.BATCH_SIZE = int(batch_size)
    config.DATALOADER_WORKERS = int(workers)
    config.PRETRAINED = bool(pretrained)
    config.HOMOLOGATE_SOURCES = False
    config.MAX_TRAIN_BATCHES_PER_EPOCH = int(probe_batches)
    config.MAX_VAL_BATCHES_PER_EPOCH = 1
    config.NUM_EPOCHS = 1
    config.NN_WARMUP_EPOCHS = 999
    _sync_config_class(config)
    config.create_dirs()

    bundle = build_dataloaders(config)
    model = DiagnosticModel(config, variant=variant)
    trainer = Trainer(
        model,
        config,
        cancer_class_weights=class_weights_for_loss(bundle.class_weights, config),
    )

    _sync_device()
    start = os.times()
    import time

    wall_start = time.perf_counter()
    trainer.train_epoch(bundle.train_loader, scheduler=None, include_flow=False)
    _sync_device()
    wall_seconds = time.perf_counter() - wall_start
    cpu_seconds = (os.times().user + os.times().system) - (start.user + start.system)

    completed_batches = min(int(probe_batches), len(bundle.train_loader))
    probe_samples = min(
        int(len(bundle.splits["train"])),
        completed_batches * int(config.BATCH_SIZE),
    )
    samples_per_second = float(probe_samples / max(wall_seconds, 1e-8))
    estimated_epoch_seconds = float(
        len(bundle.splits["train"]) / max(samples_per_second, 1e-8)
    )
    target_epoch_seconds = float(target_epoch_seconds)
    status = "ready" if estimated_epoch_seconds <= target_epoch_seconds else "not_ready"
    projected_hours = float(estimated_epoch_seconds * 50 / 3600.0)
    device_type = str(config.DEVICE).split(":", 1)[0]
    if status == "ready":
        recommendation = (
            "This configuration is within the requested epoch-time target for the probed "
            "variant. Run the suite only after dataset and paper-readiness gates pass."
        )
    elif device_type == "cpu":
        recommendation = (
            "This CPU-only configuration is not within the requested epoch-time target. "
            "Use a CUDA GPU, reduce image size only for local validation, or treat this "
            "machine as unsuitable for final full50 training."
        )
    else:
        recommendation = (
            "This configuration is slower than the target. Try a larger GPU batch size, "
            "more dataloader workers where supported, channels-last CUDA execution, or a "
            "smaller architecture for non-final experiments."
        )

    report = {
        "status": status,
        "device": str(config.DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ),
        "variant": variant,
        "pretrained": bool(config.PRETRAINED),
        "image_size": int(config.IMAGE_SIZE),
        "batch_size": int(config.BATCH_SIZE),
        "workers": int(config.DATALOADER_WORKERS),
        "probe_batches_requested": int(probe_batches),
        "probe_batches_completed": int(completed_batches),
        "probe_samples": int(probe_samples),
        "probe_seconds": round(float(wall_seconds), 4),
        "probe_cpu_seconds": round(float(cpu_seconds), 4),
        "training_samples_per_second": round(samples_per_second, 4),
        "train_rows": int(len(bundle.splits["train"])),
        "train_batches_per_epoch": int(len(bundle.train_loader)),
        "estimated_seconds_per_epoch": round(estimated_epoch_seconds, 2),
        "target_seconds_per_epoch": round(target_epoch_seconds, 2),
        "projected_variant_hours_50_epochs": round(projected_hours, 3),
        "recommendation": recommendation,
    }
    report["paths"] = _write_training_preflight_report(report, config.METRICS_DIR)
    print(f"training preflight: {status}")
    return report


SHORTCUT_SOURCE_COLUMNS = [
    "dataset_name",
    "source",
    "label_source",
    "image_kind",
    "has_patient_id",
]
SHORTCUT_TARGET_DERIVED_COLUMNS = [
    "cell_type",
    "cell_type_idx",
    "hema_stage",
    "bmp_label",
    "severity",
    "prognosis",
    "cancer_confidence",
]
SHORTCUT_EVAL_SPLITS = [
    "balanced_test",
    "test",
    "diagnosis_balanced_test",
    "diagnosis_test",
]


def _shortcut_path_frame(df: pd.DataFrame, max_depth: int) -> pd.DataFrame:
    rows = []
    for raw_path in df.get("image_path", pd.Series([""] * len(df))).fillna("").astype(str):
        normalized = raw_path.replace("\\", "/")
        parts = [p for p in normalized.split("/") if p]
        filename = parts[-1] if parts else ""
        stem, ext = os.path.splitext(filename)
        parents = parts[:-1]
        item = {"path_ext": ext.lower() or "missing"}
        for depth in range(max(1, int(max_depth))):
            item[f"path_parent_{depth + 1}"] = (
                parents[-(depth + 1)].lower() if len(parents) > depth else "missing"
            )
        alpha_tokens = re.findall(r"[A-Za-z]+", stem)
        item["filename_alpha_prefix"] = (
            alpha_tokens[0].lower() if alpha_tokens else "missing"
        )
        rows.append(item)
    return pd.DataFrame(rows)


def _available_columns(df: pd.DataFrame, columns) -> list:
    return [col for col in columns if col in df.columns]


def _shortcut_feature_frame(
    df: pd.DataFrame,
    feature_set: str,
    *,
    source_columns,
    target_columns,
    path_depth: int,
) -> pd.DataFrame:
    frames = []
    if feature_set in ("source_metadata", "source_plus_path"):
        if source_columns:
            frames.append(df[source_columns].reset_index(drop=True).copy())
    if feature_set in ("path_structure", "source_plus_path"):
        frames.append(_shortcut_path_frame(df, path_depth).reset_index(drop=True))
    if feature_set == "target_derived_forbidden":
        if target_columns:
            frames.append(df[target_columns].reset_index(drop=True).copy())
    if not frames:
        return pd.DataFrame(index=range(len(df)))
    out = pd.concat(frames, axis=1)
    for col in out.columns:
        if pd.api.types.is_bool_dtype(out[col]):
            out[col] = out[col].astype(str)
    return out


def _shortcut_make_preprocessor(numeric_cols, categorical_cols):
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
        try:
            onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        except TypeError:
            onehot = OneHotEncoder(handle_unknown="ignore", sparse=True)
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", onehot),
                    ]
                ),
                categorical_cols,
            )
        )
    if not transformers:
        raise ValueError("shortcut audit received no usable feature columns")
    return ColumnTransformer(
        transformers,
        remainder="drop",
        sparse_threshold=0.3,
        verbose_feature_names_out=False,
    )


def _shortcut_metrics(y_true, y_pred, config: Config) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = sorted(set(y_true.tolist()))
    class_counts = {
        config.CANCER_CLASSES[idx]: int((y_true == idx).sum())
        for idx in labels
        if 0 <= idx < len(config.CANCER_CLASSES)
    }
    pred_counts = {
        config.CANCER_CLASSES[idx]: int((y_pred == idx).sum())
        for idx in sorted(set(y_pred.tolist()))
        if 0 <= idx < len(config.CANCER_CLASSES)
    }
    return {
        "support": int(len(y_true)),
        "n_classes": int(len(labels)),
        "classes_seen": [
            config.CANCER_CLASSES[idx]
            for idx in labels
            if 0 <= idx < len(config.CANCER_CLASSES)
        ],
        "class_counts": class_counts,
        "prediction_counts": pred_counts,
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else None,
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        )
        if len(y_true)
        else None,
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred))
        if len(y_true)
        else None,
    }


def _fit_shortcut_probe_models(X_train, y_train, config: Config):
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeClassifier

    categorical_cols = [
        c for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])
    ]
    numeric_cols = [c for c in X_train.columns if c not in categorical_cols]
    model_defs = {
        "dummy_prior": DummyClassifier(strategy="prior", random_state=config.SEED),
        "logistic_regression": LogisticRegression(
            max_iter=400,
            class_weight="balanced",
            random_state=config.SEED,
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=config.SEED,
        ),
    }
    estimators = {}
    feature_count = None
    for name, classifier in model_defs.items():
        estimator = Pipeline(
            [
                ("normalizer", _shortcut_make_preprocessor(numeric_cols, categorical_cols)),
                ("classifier", classifier),
            ]
        )
        estimator.fit(X_train, y_train)
        estimators[name] = estimator
        if feature_count is None:
            try:
                transformed = estimator.named_steps["normalizer"].transform(X_train[:1])
                feature_count = int(transformed.shape[1])
            except Exception:
                feature_count = None
    return estimators, {
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "transformed_feature_count": feature_count,
        "fit_policy": "normalizer fitted on train split only; held-out splits are transform-only",
    }


def _shortcut_split_threshold(metrics: dict, base_threshold: float, chance_margin: float):
    n_classes = max(int(metrics.get("n_classes") or 0), 1)
    return float(max(base_threshold, (1.0 / n_classes) + chance_margin))


def _write_shortcut_audit_report(report: dict, metrics_dir: str) -> dict:
    os.makedirs(metrics_dir, exist_ok=True)
    json_path = os.path.join(metrics_dir, "shortcut_audit_report.json")
    md_path = os.path.join(metrics_dir, "shortcut_audit_report.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)

    lines = [
        "# Metadata Shortcut Audit",
        "",
        f"Overall status: **{report['overall_status']}**",
        "",
        "This audit trains deliberately forbidden metadata-only probes. High held-out "
        "performance is evidence of shortcut/confounding risk, not usable model accuracy.",
        "",
        "## Held-out Risk Summary",
    ]
    for risk in report.get("shortcut_risks", []):
        lines.append(
            "- "
            f"`{risk['feature_set']}` / `{risk['model']}` on `{risk['split']}`: "
            f"macro-F1={risk['macro_f1']:.4f}, balanced-acc={risk['balanced_acc']:.4f}, "
            f"threshold={risk['threshold']:.4f}"
        )
    if not report.get("shortcut_risks"):
        lines.append("- No non-target-derived metadata probe exceeded the risk threshold.")

    lines.extend(["", "## Probe Details"])
    for feature_set, feature_report in report.get("probes", {}).items():
        lines.append("")
        lines.append(f"### {feature_set}")
        lines.append(f"Policy: {feature_report['policy']}")
        lines.append(f"Raw columns: {feature_report.get('raw_columns', [])}")
        for model_name, model_report in feature_report.get("models", {}).items():
            lines.append(f"- Model `{model_name}` status: {model_report.get('status')}")
            for split_name, metrics in model_report.get("splits", {}).items():
                lines.append(
                    f"  `{split_name}` macro-F1={metrics.get('macro_f1')}, "
                    f"balanced-acc={metrics.get('balanced_acc')}, "
                    f"support={metrics.get('support')}, classes={metrics.get('classes_seen')}"
                )
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return {"json": json_path, "markdown": md_path}


def cmd_shortcut_audit(
    config,
    *,
    out,
    eval_splits,
    risk_threshold,
    chance_margin,
    path_depth,
):
    _set_results_dir(config, os.path.abspath(out))
    config.create_dirs()
    splits = build_split_dataframes(config)
    train_df = splits["train"].reset_index(drop=True)
    y_train = train_df["cancer_label"].astype(int).to_numpy()
    eval_splits = [name for name in eval_splits if name in splits and len(splits[name])]
    eval_frames = {"train": train_df}
    eval_frames.update({name: splits[name].reset_index(drop=True) for name in eval_splits})

    source_columns = _available_columns(train_df, SHORTCUT_SOURCE_COLUMNS)
    target_columns = _available_columns(train_df, SHORTCUT_TARGET_DERIVED_COLUMNS)
    feature_sets = [
        ("source_metadata", "forbidden shortcut audit; not used by production training"),
        ("path_structure", "forbidden path-leakage audit; paths are used only to load pixels"),
        (
            "source_plus_path",
            "forbidden combined shortcut audit for source/path confounding",
        ),
        (
            "target_derived_forbidden",
            "expected to be high if labels are encoded in morphology metadata; blocked from real training",
        ),
    ]

    probes = {}
    shortcut_risks = []
    for feature_set, policy in feature_sets:
        X_train = _shortcut_feature_frame(
            train_df,
            feature_set,
            source_columns=source_columns,
            target_columns=target_columns,
            path_depth=path_depth,
        )
        if X_train.shape[1] == 0:
            probes[feature_set] = {
                "status": "skipped",
                "policy": policy,
                "raw_columns": [],
                "reason": "no available columns",
            }
            continue

        feature_report = {
            "status": "ok",
            "policy": policy,
            "raw_columns": X_train.columns.tolist(),
            "models": {},
        }
        try:
            estimators, normalization = _fit_shortcut_probe_models(
                X_train, y_train, config
            )
            feature_report["normalization"] = normalization
        except Exception as exc:
            feature_report.update({"status": "failed", "error": str(exc)})
            probes[feature_set] = feature_report
            continue

        for model_name, estimator in estimators.items():
            model_report = {"status": "ok", "splits": {}}
            for split_name, split_df in eval_frames.items():
                X_eval = _shortcut_feature_frame(
                    split_df,
                    feature_set,
                    source_columns=source_columns,
                    target_columns=target_columns,
                    path_depth=path_depth,
                )
                X_eval = X_eval[X_train.columns]
                y_eval = split_df["cancer_label"].astype(int).to_numpy()
                pred = estimator.predict(X_eval)
                metrics = _shortcut_metrics(y_eval, pred, config)
                threshold = _shortcut_split_threshold(
                    metrics, risk_threshold, chance_margin
                )
                metrics["risk_threshold"] = threshold
                model_report["splits"][split_name] = metrics
                if (
                    feature_set != "target_derived_forbidden"
                    and split_name != "train"
                    and metrics.get("macro_f1") is not None
                    and metrics.get("balanced_acc") is not None
                    and max(metrics["macro_f1"], metrics["balanced_acc"]) > threshold
                    and model_name != "dummy_prior"
                ):
                    shortcut_risks.append(
                        {
                            "feature_set": feature_set,
                            "model": model_name,
                            "split": split_name,
                            "macro_f1": float(metrics["macro_f1"]),
                            "balanced_acc": float(metrics["balanced_acc"]),
                            "threshold": threshold,
                            "classes_seen": metrics["classes_seen"],
                            "support": metrics["support"],
                        }
                    )
            feature_report["models"][model_name] = model_report
        probes[feature_set] = feature_report

    overall_status = "shortcut_risk" if shortcut_risks else "pass"
    report = {
        "overall_status": overall_status,
        "results_dir": config.RESULTS_DIR,
        "risk_threshold": float(risk_threshold),
        "chance_margin": float(chance_margin),
        "path_depth": int(path_depth),
        "train_rows": int(len(train_df)),
        "eval_splits": eval_splits,
        "shortcut_risks": shortcut_risks,
        "probes": probes,
        "interpretation": (
            "Non-target metadata/path probes above threshold mean held-out labels can be "
            "partly inferred without pixels. Treat that as confounding risk and rely on "
            "controlled direct-diagnosis data before clinical claims."
            if shortcut_risks
            else "No non-target metadata/path probe exceeded the configured held-out risk threshold."
        ),
    }
    report["paths"] = _write_shortcut_audit_report(report, config.METRICS_DIR)
    print(f"shortcut audit: {overall_status}")
    return report


def load_canonical_dataframe(config: Config) -> pd.DataFrame:
    from src.cancer_corpus import CancerCorpusLoader
    from src.normalized_data import normalize_from_manifest

    config.create_dirs()
    if os.path.exists(config.DATASET_MANIFEST):
        print(f"\nUsing dataset manifest: {config.DATASET_MANIFEST}")
        df = normalize_from_manifest(config, config.DATASET_MANIFEST)
        if not len(df):
            print("\nERROR: dataset manifest produced no normalized rows.")
            sys.exit(1)
    else:
        loader = DatasetLoader(config)
        matek_root = find_image_root(config.MATEK_PATH)
        bone = config.BONE_MARROW_PATH if os.path.exists(config.BONE_MARROW_PATH) else None
        morph_df = loader.create_combined_dataset(
            matek_path=matek_root, bone_marrow_path=bone
        )
        if not len(morph_df):
            print(
                f"\nERROR: no morphology data under {config.MATEK_PATH}. "
                "Run setup_datasets.py or create data/datasets.json."
            )
            sys.exit(1)
        morph_df["label_source"] = "morphology"

        corpus_df = pd.DataFrame()
        if config.USE_CANCER_CORPUS and os.path.exists(config.CANCER_CORPUS_PATH):
            corpus_df = CancerCorpusLoader(config).load_cnmc(config.CANCER_CORPUS_PATH)
        elif config.USE_CANCER_CORPUS:
            print(f"warning: corpus missing at {config.CANCER_CORPUS_PATH}")
            print("  run: python setup_datasets.py")

        df = CancerCorpusLoader.merge_with_morphology(corpus_df, morph_df)

    df = scope_to_active_cancer_classes(df, config)
    return df


def build_split_dataframes(config: Config):
    df = load_canonical_dataframe(config)
    train_df, val_df, test_df = split_by_patient(df, config)

    if config.SAMPLE_FRACTION is not None and config.SAMPLE_FRACTION < 1.0:
        train_df, val_df = subsample_splits_by_patient(
            train_df, val_df, config.SAMPLE_FRACTION, config
        )

    balanced_df = build_balanced_eval(test_df, config)
    diagnosis_test_df = direct_diagnosis_rows(test_df, config)
    if len(diagnosis_test_df):
        diagnosis_balanced_df = build_balanced_eval(diagnosis_test_df, config)
    else:
        diagnosis_balanced_df = diagnosis_test_df.copy()
        print("\nDirect-diagnosis eval set: 0 images; no direct labels in test split.")

    export_dataset_stats(
        {
            "train": train_df,
            "val": val_df,
            "test": test_df,
            "balanced_test": balanced_df,
            "diagnosis_test": diagnosis_test_df,
            "diagnosis_balanced_test": diagnosis_balanced_df,
        },
        config,
    )
    return {
        "train": train_df,
        "val": val_df,
        "test": test_df,
        "balanced_test": balanced_df,
        "diagnosis_test": diagnosis_test_df,
        "diagnosis_balanced_test": diagnosis_balanced_df,
    }


def build_dataloaders(config: Config):
    from src.homologate import Homologator
    from src.experiment import DataBundle

    splits = build_split_dataframes(config)
    train_df = splits["train"]
    val_df = splits["val"]
    test_df = splits["test"]
    balanced_df = splits["balanced_test"]
    diagnosis_test_df = splits.get("diagnosis_test", test_df.iloc[[]].copy())
    diagnosis_balanced_df = splits.get(
        "diagnosis_balanced_test", test_df.iloc[[]].copy()
    )

    homologator = None
    if config.HOMOLOGATE_SOURCES:
        homologator = Homologator().fit(train_df)
        homologator.save(os.path.join(config.METRICS_DIR, config.HOMOLOG_STATS))
        print(
            f"Homologated {len(homologator.stats)} scanner/stain sources to common RGB space."
        )

    class_weights = compute_class_weights(train_df, config)
    print("\nTrain cancer-class support / weight:")
    for i, name in enumerate(config.CANCER_CLASSES):
        n = int((train_df["cancer_label"] == i).sum())
        print(f"  {name:8s}: {n:7d} samples  weight={class_weights[i]:.3f}")

    nw = _auto_num_workers(config)
    if config.USE_WEIGHTED_SAMPLER:
        sample_weights = class_weights[train_df["cancer_label"].to_numpy()]
        if config.USE_LABEL_CONFIDENCE_WEIGHTS and "cancer_confidence" in train_df:
            conf = train_df["cancer_confidence"].astype(float).to_numpy()
            conf = np.maximum(conf, float(config.MIN_LABEL_CONFIDENCE_WEIGHT))
            sample_weights = sample_weights * conf
        sample_weights = sample_weights / max(float(np.mean(sample_weights)), 1e-8)
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            len(sample_weights),
            replacement=True,
        )
        train_kwargs = {"sampler": sampler}
    else:
        train_kwargs = {"shuffle": True}

    def mk(dataframe, augment, **kw):
        loader_kwargs = {
            "batch_size": config.BATCH_SIZE,
            "num_workers": nw,
            "pin_memory": bool(config.PIN_MEMORY and str(config.DEVICE).startswith("cuda")),
            **kw,
        }
        if nw > 0:
            loader_kwargs["persistent_workers"] = bool(config.PERSISTENT_WORKERS)
            loader_kwargs["prefetch_factor"] = int(config.PREFETCH_FACTOR)
            # keep the parallel pipeline reproducible run-to-run
            loader_kwargs["worker_init_fn"] = _seed_worker
            loader_kwargs["generator"] = _loader_generator(config)
        return DataLoader(
            CellDataset(dataframe, config, augment=augment, homologator=homologator),
            **loader_kwargs,
        )

    train_loader = mk(train_df, True, **train_kwargs)
    val_loader = mk(val_df, False, shuffle=False)
    test_loader = mk(test_df, False, shuffle=False)
    balanced_loader = mk(balanced_df, False, shuffle=False)
    split_loaders = {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "balanced_test": balanced_loader,
    }
    if len(diagnosis_test_df):
        split_loaders["diagnosis_test"] = mk(diagnosis_test_df, False, shuffle=False)
    if len(diagnosis_balanced_df):
        split_loaders["diagnosis_balanced_test"] = mk(
            diagnosis_balanced_df, False, shuffle=False
        )
    eval_split = str(config.PRIMARY_EVAL_SPLIT)
    if eval_split not in split_loaders:
        available = ", ".join(sorted(split_loaders))
        raise ValueError(
            f"PRIMARY_EVAL_SPLIT='{eval_split}' is unavailable or empty. "
            f"Available non-empty splits: {available}"
        )
    eval_loader = split_loaders[eval_split]

    splits = {
        "train": train_df,
        "val": val_df,
        "test": test_df,
        "balanced_test": balanced_df,
        "diagnosis_test": diagnosis_test_df,
        "diagnosis_balanced_test": diagnosis_balanced_df,
    }
    bundle = DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        eval_loader=eval_loader,
        class_weights=class_weights,
        splits=splits,
        loaders=split_loaders,
    )
    return bundle


def cmd_domain_control(config, *, out, eval_splits, feature_sets, max_train, grayscale=False):
    """Quantify the dataset/domain confound with morphology-free baselines (see FIX.md)."""
    from src.domain_control import run_domain_shortcut_control

    _set_results_dir(config, os.path.abspath(out))
    config.create_dirs()
    splits = build_split_dataframes(config)
    train_df = splits["train"].reset_index(drop=True)
    eval_frames = {
        name: splits[name].reset_index(drop=True)
        for name in eval_splits
        if name in splits and len(splits[name])
    }
    report = run_domain_shortcut_control(
        config,
        out=os.path.abspath(out),
        train_df=train_df,
        eval_frames=eval_frames,
        feature_sets=feature_sets,
        max_train=max_train,
        grayscale=grayscale,
    )
    print(f"domain-only best macro-F1{' (grayscale)' if grayscale else ''}: {report['best_domain_only_macro_f1']:.3f}")
    print(f"interpretation: {report['interpretation']}")
    print(f"wrote {report['report_path']}")
    return report


def cmd_train(config, *, out=None, grayscale_input=False, stain_robust_augment=False):
    from src.models import DiagnosticModel
    from src.train import Trainer

    if out:
        _set_results_dir(config, os.path.abspath(out))
    # Source-robustness experiment knobs (see PAIRED_EXPERIMENTS_GUIDE.md).
    if grayscale_input:
        config.GRAYSCALE_INPUT = True
    if stain_robust_augment:
        config.STAIN_ROBUST_AUGMENT = True
    _sync_config_class(config)
    config.create_dirs()
    if grayscale_input or stain_robust_augment:
        print(f"[source-robustness] GRAYSCALE_INPUT={config.GRAYSCALE_INPUT} "
              f"STAIN_ROBUST_AUGMENT={config.STAIN_ROBUST_AUGMENT}")

    bundle = build_dataloaders(config)
    model = DiagnosticModel(config, variant="full")
    trainer = Trainer(
        model, config, cancer_class_weights=class_weights_for_loss(bundle.class_weights, config)
    )
    trainer.train(bundle.train_loader, bundle.val_loader)
    print(f"\nPrimary eval ({config.PRIMARY_EVAL_SPLIT}):")
    trainer.finalize(bundle.val_loader, bundle.eval_loader)


def cmd_fast_train(
    config,
    names,
    feature_mode=None,
    max_train=None,
    max_eval=None,
    bootstrap_resamples=None,
):
    from src.fast_ml import run_fast_ml_suite

    if feature_mode is not None:
        config.FAST_FEATURE_MODE = feature_mode
    if max_train is not None:
        config.FAST_MAX_TRAIN_SAMPLES = max_train
    if max_eval is not None:
        config.FAST_MAX_EVAL_SAMPLES = max_eval
    if bootstrap_resamples is not None:
        config.FAST_BOOTSTRAP_RESAMPLES = bootstrap_resamples

    splits = build_split_dataframes(config)
    if config.PRIMARY_EVAL_SPLIT not in splits or not len(splits[config.PRIMARY_EVAL_SPLIT]):
        available = [name for name, df in splits.items() if df is not None and len(df)]
        raise ValueError(
            f"PRIMARY_EVAL_SPLIT='{config.PRIMARY_EVAL_SPLIT}' is unavailable. "
            f"Available non-empty splits: {available}"
        )
    eval_df = splits[config.PRIMARY_EVAL_SPLIT]
    extra_eval_dfs = {
        name: df
        for name, df in splits.items()
        if name in ("diagnosis_balanced_test", "diagnosis_test")
        and name != config.PRIMARY_EVAL_SPLIT
        and df is not None
        and len(df)
    }
    run_fast_ml_suite(
        splits["train"],
        splits["val"],
        eval_df,
        config,
        model_names=tuple(names),
        extra_eval_dfs=extra_eval_dfs,
    )


def cmd_speed_test(
    config,
    *,
    epochs,
    sample,
    variant,
    image_size,
    batch_size,
    max_train_batches,
    max_val_batches,
    workers,
    pretrained,
    homologate,
):
    from src.models import DiagnosticModel
    from src.train import Trainer

    _set_results_dir(config, os.path.join(config.BASE_DIR, "results_speedtest"))
    config.create_dirs()
    config.NUM_EPOCHS = int(epochs)
    config.SAMPLE_FRACTION = float(sample) if sample is not None else None
    config.IMAGE_SIZE = int(image_size)
    config.BATCH_SIZE = int(batch_size)
    config.MAX_TRAIN_BATCHES_PER_EPOCH = int(max_train_batches)
    config.MAX_VAL_BATCHES_PER_EPOCH = int(max_val_batches)
    config.DATALOADER_WORKERS = int(workers)
    config.PRETRAINED = bool(pretrained)
    config.HOMOLOGATE_SOURCES = bool(homologate)
    config.NN_WARMUP_EPOCHS = max(config.NN_WARMUP_EPOCHS, config.NUM_EPOCHS + 1)
    config.BOOTSTRAP_RESAMPLES = min(config.BOOTSTRAP_RESAMPLES, 100)
    _sync_config_class(config)
    dump_run_config(
        {
            "command": "speed-test",
            "epochs": config.NUM_EPOCHS,
            "sample_fraction": config.SAMPLE_FRACTION,
            "variant": variant,
            "max_train_batches": config.MAX_TRAIN_BATCHES_PER_EPOCH,
            "max_val_batches": config.MAX_VAL_BATCHES_PER_EPOCH,
        }
    )
    print(
        "\nreal-data speed test "
        f"(epochs={config.NUM_EPOCHS}, variant={variant}, image={config.IMAGE_SIZE}, "
        f"batch={config.BATCH_SIZE}, train_batches={config.MAX_TRAIN_BATCHES_PER_EPOCH}, "
        f"val_batches={config.MAX_VAL_BATCHES_PER_EPOCH}, workers={config.DATALOADER_WORKERS})"
    )
    bundle = build_dataloaders(config)
    model = DiagnosticModel(config, variant=variant)
    trainer = Trainer(
        model,
        config,
        cancer_class_weights=class_weights_for_loss(bundle.class_weights, config),
    )
    best = trainer.train(bundle.train_loader, bundle.val_loader)
    speed_path = os.path.join(config.METRICS_DIR, "training_speed.json")
    print(f"speed-test best val macro-F1={best:.4f}")
    print(f"speed report: {speed_path}")


def cmd_deep10_suite(
    config,
    *,
    epochs,
    sample,
    variants,
    eval_split,
    image_size,
    batch_size,
    max_train_batches,
    max_val_batches,
    fast_max_train,
    fast_max_eval,
    benchmark_batches,
    workers,
    pretrained,
    full_fidelity,
):
    from src.models import DiagnosticModel
    from src.train import Trainer
    from src.fast_ml import run_fast_ml_suite
    from src.benchmark import Benchmark

    result_root = os.path.join(config.BASE_DIR, "results_deep10")
    _set_results_dir(config, result_root)
    if full_fidelity:
        sample = None
        max_train_batches = 0
        max_val_batches = 0
        fast_max_train = 0
        fast_max_eval = 0
        pretrained = True
    config.NUM_EPOCHS = int(epochs)
    config.SAMPLE_FRACTION = float(sample) if sample is not None else None
    config.IMAGE_SIZE = int(image_size)
    config.BATCH_SIZE = int(batch_size)
    config.MAX_TRAIN_BATCHES_PER_EPOCH = _cap_or_none(max_train_batches)
    config.MAX_VAL_BATCHES_PER_EPOCH = _cap_or_none(max_val_batches)
    config.DATALOADER_WORKERS = int(workers)
    config.PRETRAINED = bool(pretrained)
    config.HOMOLOGATE_SOURCES = False
    config.BOOTSTRAP_RESAMPLES = min(config.BOOTSTRAP_RESAMPLES, 200)
    config.FAST_BOOTSTRAP_RESAMPLES = min(config.FAST_BOOTSTRAP_RESAMPLES, 200)
    config.FAST_MAX_TRAIN_SAMPLES = _cap_or_none(fast_max_train)
    config.FAST_MAX_EVAL_SAMPLES = _cap_or_none(fast_max_eval)
    config.PRIMARY_EVAL_SPLIT = str(eval_split)
    config.BENCHMARK_MAX_BATCHES = int(benchmark_batches)
    config.BENCHMARK_REPEATS = 2
    config.BENCHMARK_WARMUP_BATCHES = 1
    _sync_config_class(config)
    config.create_dirs()
    dump_run_config(
        {
            "command": "deep10-suite",
            "epochs": config.NUM_EPOCHS,
            "sample_fraction": config.SAMPLE_FRACTION,
            "variants": variants,
            "eval_split": config.PRIMARY_EVAL_SPLIT,
            "image_size": config.IMAGE_SIZE,
            "batch_size": config.BATCH_SIZE,
            "max_train_batches": config.MAX_TRAIN_BATCHES_PER_EPOCH,
            "max_val_batches": config.MAX_VAL_BATCHES_PER_EPOCH,
            "fast_max_train": config.FAST_MAX_TRAIN_SAMPLES,
            "fast_max_eval": config.FAST_MAX_EVAL_SAMPLES,
            "benchmark_batches": config.BENCHMARK_MAX_BATCHES,
            "pretrained": config.PRETRAINED,
            "full_fidelity": bool(full_fidelity),
        }
    )
    bounded = (
        config.SAMPLE_FRACTION is not None
        or config.MAX_TRAIN_BATCHES_PER_EPOCH is not None
        or config.MAX_VAL_BATCHES_PER_EPOCH is not None
        or not config.PRETRAINED
    )

    print(
        "\ndeep10 suite "
        f"(epochs={config.NUM_EPOCHS}, sample={config.SAMPLE_FRACTION}, "
        f"variants={variants}, eval_split={config.PRIMARY_EVAL_SPLIT}, "
        f"image={config.IMAGE_SIZE}, batch={config.BATCH_SIZE}, "
        f"train_batches={config.MAX_TRAIN_BATCHES_PER_EPOCH}, "
        f"val_batches={config.MAX_VAL_BATCHES_PER_EPOCH})"
    )
    if bounded:
        print(
            "warning: bounded benchmark mode. These metrics validate pipeline wiring, "
            "speed, leakage guards, and class-balance handling; they are not full-training "
            "accuracy claims. Use --full-fidelity for uncapped training/evaluation."
        )
    bundle = build_dataloaders(config)
    base_dirs = {
        "model": os.path.join(result_root, "models"),
        "plots": os.path.join(result_root, "plots"),
        "metrics": os.path.join(result_root, "metrics"),
        "benchmark": os.path.join(result_root, "benchmarks"),
    }
    rows = []

    for variant in variants:
        print(f"\nneural variant: {variant}")
        _set_artifact_dirs(
            config,
            model_dir=os.path.join(base_dirs["model"], variant),
            plots_dir=os.path.join(base_dirs["plots"], variant),
            metrics_dir=os.path.join(base_dirs["metrics"], variant),
            benchmark_dir=base_dirs["benchmark"],
        )
        model = DiagnosticModel(config, variant=variant)
        trainer = Trainer(
            model,
            config,
            cancer_class_weights=class_weights_for_loss(bundle.class_weights, config),
        )
        best = trainer.train(bundle.train_loader, bundle.val_loader)
        trainer.save_training_diagnostics()
        old_val_cap = config.MAX_VAL_BATCHES_PER_EPOCH
        config.MAX_VAL_BATCHES_PER_EPOCH = None
        eval_metrics, _ = trainer.evaluate(bundle.eval_loader, "Eval")
        config.MAX_VAL_BATCHES_PER_EPOCH = old_val_cap
        secondary_eval = _trainer_secondary_eval_columns(trainer, bundle, config)
        seconds = trainer.history.get("epoch_seconds", [])
        row = {
            "model": variant,
            "kind": "neural",
            "bounded_training": bool(bounded),
            "pretrained": bool(config.PRETRAINED),
            "train_steps_per_epoch": int(
                min(len(bundle.train_loader), config.MAX_TRAIN_BATCHES_PER_EPOCH)
                if config.MAX_TRAIN_BATCHES_PER_EPOCH is not None
                else len(bundle.train_loader)
            ),
            "epochs_completed": len(seconds),
            "best_val_macro_f1": best,
            "last_train_acc": trainer.history["train_acc"][-1]
            if trainer.history["train_acc"]
            else None,
            "last_val_acc": trainer.history["val_acc"][-1]
            if trainer.history["val_acc"]
            else None,
            "last_val_balanced_acc": trainer.history["val_balanced_acc"][-1]
            if trainer.history["val_balanced_acc"]
            else None,
            "last_overfit_score": trainer.history["overfit_score"][-1]
            if trainer.history["overfit_score"]
            else None,
            "eval_accuracy": eval_metrics.get("cancer_acc"),
            "eval_macro_f1": eval_metrics.get("cancer_macro_f1"),
            "eval_balanced_acc": eval_metrics.get("cancer_balanced_acc"),
            "mean_epoch_seconds": float(np.mean(seconds)) if seconds else None,
            "speed_drift_ratio": float(seconds[-1] / max(seconds[0], 1e-6))
            if seconds
            else None,
        }
        row.update(secondary_eval)
        rows.append(row)
        del model, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _set_artifact_dirs(
        config,
        model_dir=base_dirs["model"],
        plots_dir=base_dirs["plots"],
        metrics_dir=base_dirs["metrics"],
        benchmark_dir=base_dirs["benchmark"],
    )

    print("\nfast classical classifiers")
    fast_df = run_fast_ml_suite(
        bundle.splits["train"],
        bundle.splits["val"],
        bundle.splits[config.PRIMARY_EVAL_SPLIT],
        config,
        model_names=tuple(config.FAST_MODEL_NAMES),
        extra_eval_dfs=_secondary_eval_frames(bundle, config.PRIMARY_EVAL_SPLIT),
    )
    for _, row in fast_df.iterrows():
        if row.get("status") != "ok":
            rows.append(
                {
                    "model": row.get("model"),
                    "kind": "fast_ml",
                    "status": row.get("status"),
                    "error": row.get("error", ""),
                }
            )
            continue
        rows.append(
            {
                "model": row["model"],
                "kind": "fast_ml",
                "status": "ok",
                "best_val_macro_f1": row.get("val_macro_f1"),
                "last_val_balanced_acc": row.get("val_balanced_acc"),
                "eval_accuracy": row.get("eval_accuracy"),
                "eval_macro_f1": row.get("eval_macro_f1"),
                "eval_balanced_acc": row.get("eval_balanced_acc"),
                "fit_seconds": row.get("fit_seconds"),
                **{
                    key: row.get(key)
                    for key in row.index
                    if str(key).startswith("diagnosis_")
                },
            }
        )

    print("\nthroughput benchmarks")
    bench_rows = Benchmark(config).run_all(
        bundle.eval_loader,
        baseline_names=("resnet18", "efficientnet_b0"),
        diagnostic_variants=tuple(variants),
    )
    for row in bench_rows:
        rows.append(
            {
                "model": row["name"],
                "kind": "throughput",
                "params": row["params"],
                "gflops": row["gflops"],
                "latency_ms_mean": row["latency_ms_mean"],
                "throughput_mean": row["throughput_mean"],
            }
        )

    summary = pd.DataFrame(rows)
    summary_path = os.path.join(config.METRICS_DIR, "deep10_summary.csv")
    summary.to_csv(summary_path, index=False)
    with open(os.path.join(config.METRICS_DIR, "deep10_summary.json"), "w") as handle:
        import json

        json.dump(rows, handle, indent=2, default=float)
    _plot_suite_summary(summary, config.PLOTS_DIR, "deep10")
    print(f"\nwrote {summary_path}")
    print(summary.to_string(index=False))


def cmd_full50_suite(
    config,
    *,
    epochs,
    variants,
    baselines,
    fast_models,
    eval_split,
    image_size,
    batch_size,
    workers,
    benchmark_batches,
    no_pretrained,
    skip_fast,
    skip_baselines,
    skip_benchmark,
    sample_fraction=None,
    seeds=None,
):
    from src import stats
    from src.models import DiagnosticModel
    from src.train import Trainer
    from src.fast_ml import run_fast_ml_suite
    from src.baselines import run_baselines
    from src.benchmark import Benchmark

    result_root = os.path.join(config.BASE_DIR, "results_full50")
    _set_results_dir(config, result_root)

    # Seed handling: the suite consumes a single seed. If several are passed, use the
    # first and warn (multi-seed looping would fork the shared output paths).
    seeds = list(seeds) if seeds else [config.SEED]
    if len(seeds) > 1:
        print(f"warning: multiple seeds {seeds} given; running only seed {seeds[0]}")
    config.SEED = int(seeds[0])
    set_global_seed(config.SEED, config.DETERMINISTIC)

    config.NUM_EPOCHS = int(epochs)
    # Honor an explicit --sample-fraction (0 or negative -> full fidelity). When the flag
    # is omitted it defaults to Config.SAMPLE_FRACTION.
    if sample_fraction is None:
        config.SAMPLE_FRACTION = None
    else:
        config.SAMPLE_FRACTION = float(sample_fraction) if float(sample_fraction) > 0 else None
    config.IMAGE_SIZE = int(image_size)
    config.BATCH_SIZE = int(batch_size)
    config.MAX_TRAIN_BATCHES_PER_EPOCH = None
    config.MAX_VAL_BATCHES_PER_EPOCH = None
    config.DATALOADER_WORKERS = int(workers)
    config.PRETRAINED = not bool(no_pretrained)
    config.HOMOLOGATE_SOURCES = True
    config.FAST_MAX_TRAIN_SAMPLES = None
    config.FAST_MAX_EVAL_SAMPLES = None
    config.PRIMARY_EVAL_SPLIT = str(eval_split)
    config.FAST_BOOTSTRAP_RESAMPLES = max(
        int(config.FAST_BOOTSTRAP_RESAMPLES), int(config.BOOTSTRAP_RESAMPLES)
    )
    config.BENCHMARK_MAX_BATCHES = int(benchmark_batches)
    # Keep early stopping and the overfit guard ACTIVE. Disabling them (patience =
    # NUM_EPOCHS + 1) forces every epoch to run and selects a checkpoint from a run
    # that has already overfit; restore the real guards so the best checkpoint is
    # chosen on genuine validation improvement.
    config.EARLY_STOP_PATIENCE = 8
    config.OVERFIT_PATIENCE = 3
    _sync_config_class(config)
    config.create_dirs()
    dump_run_config(
        {
            "command": "full50-suite",
            "epochs": config.NUM_EPOCHS,
            "sample_fraction": config.SAMPLE_FRACTION,
            "variants": list(variants),
            "baselines": list(baselines),
            "fast_models": list(fast_models),
            "eval_split": config.PRIMARY_EVAL_SPLIT,
            "image_size": config.IMAGE_SIZE,
            "batch_size": config.BATCH_SIZE,
            "max_train_batches": config.MAX_TRAIN_BATCHES_PER_EPOCH,
            "max_val_batches": config.MAX_VAL_BATCHES_PER_EPOCH,
            "fast_max_train": config.FAST_MAX_TRAIN_SAMPLES,
            "fast_max_eval": config.FAST_MAX_EVAL_SAMPLES,
            "benchmark_batches": config.BENCHMARK_MAX_BATCHES,
            "pretrained": config.PRETRAINED,
            "homologate_sources": config.HOMOLOGATE_SOURCES,
            "early_stop_patience": config.EARLY_STOP_PATIENCE,
            "overfit_patience": config.OVERFIT_PATIENCE,
            "bounded_training": True,
        }
    )

    print(
        "\nfull50 suite "
        f"(epochs={config.NUM_EPOCHS}, variants={list(variants)}, "
        f"baselines={list(baselines)}, fast_models={list(fast_models)}, "
        f"eval_split={config.PRIMARY_EVAL_SPLIT}, "
        f"image={config.IMAGE_SIZE}, batch={config.BATCH_SIZE}, "
        "train_batches=uncapped, val_batches=uncapped, fast_rows=uncapped)"
    )
    print(
        "This command is the full-fidelity path: no patient sampling, no batch caps, "
        "no fast-ML row caps, shared split/eval loaders, and 50 epochs unless --epochs "
        "is changed."
    )

    bundle = build_dataloaders(config)
    base_dirs = {
        "model": os.path.join(result_root, "models"),
        "plots": os.path.join(result_root, "plots"),
        "metrics": os.path.join(result_root, "metrics"),
        "benchmark": os.path.join(result_root, "benchmarks"),
    }
    rows = []

    def _last(history, key):
        values = history.get(key, [])
        return values[-1] if values else None

    def _ci_point(ci, key):
        return ci[key]["point"] if key in ci and "point" in ci[key] else None

    def _ci_text(ci, key):
        return stats.format_ci(ci[key]) if key in ci else None

    for variant in variants:
        print(f"\nfull-suite diagnostic variant: {variant}")
        variant_metrics_dir = os.path.join(base_dirs["metrics"], "diagnostic", variant)
        _set_artifact_dirs(
            config,
            model_dir=os.path.join(base_dirs["model"], "diagnostic", variant),
            plots_dir=os.path.join(base_dirs["plots"], "diagnostic", variant),
            metrics_dir=variant_metrics_dir,
            benchmark_dir=base_dirs["benchmark"],
        )
        _sync_config_class(config)
        model = DiagnosticModel(config, variant=variant)
        trainer = Trainer(
            model,
            config,
            cancer_class_weights=class_weights_for_loss(bundle.class_weights, config),
        )
        best = trainer.train(bundle.train_loader, bundle.val_loader)
        trainer.save_training_diagnostics()
        eval_metrics, _, ci, cal = trainer.finalize(
            bundle.val_loader, bundle.eval_loader
        )
        secondary_eval = _trainer_secondary_eval_columns(trainer, bundle, config)
        seconds = trainer.history.get("epoch_seconds", [])
        row = {
            "model": variant,
            "kind": "diagnostic_variant",
            "status": "ok",
            "bounded_training": False,
            "pretrained": bool(config.PRETRAINED),
            "target_epochs": int(config.NUM_EPOCHS),
            "epochs_completed": len(seconds),
            "train_steps_per_epoch": int(len(bundle.train_loader)),
            "best_val_macro_f1": best,
            "last_train_acc": _last(trainer.history, "train_acc"),
            "last_val_acc": _last(trainer.history, "val_acc"),
            "last_val_macro_f1": _last(trainer.history, "val_macro_f1"),
            "last_val_balanced_acc": _last(trainer.history, "val_balanced_acc"),
            "last_overfit_score": _last(trainer.history, "overfit_score"),
            "eval_accuracy": _ci_point(ci, "accuracy"),
            "eval_macro_f1": _ci_point(ci, "macro_f1"),
            "eval_balanced_acc": _ci_point(ci, "balanced_accuracy"),
            "eval_accuracy_ci": _ci_text(ci, "accuracy"),
            "eval_macro_f1_ci": _ci_text(ci, "macro_f1"),
            "eval_balanced_acc_ci": _ci_text(ci, "balanced_accuracy"),
            "eval_ece_before": cal.get("ece_before"),
            "eval_ece_after": cal.get("ece_after"),
            "mean_epoch_seconds": float(np.mean(seconds)) if seconds else None,
            "speed_drift_ratio": float(seconds[-1] / max(seconds[0], 1e-6))
            if seconds
            else None,
            "eval_split": config.PRIMARY_EVAL_SPLIT,
            "eval_loss": eval_metrics.get("loss"),
        }
        row.update(secondary_eval)
        rows.append(row)
        del model, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Option 2 per-task aggregation: build per_task_metrics.csv, aux_significance.json
    # (full-vs-yolo_cnn on BMP + hema-stage, plus the subtype reverse-leak guard), and
    # the grouped-bar macro-F1 plot across the five tasks. Reads the per-variant per-head
    # probability files written by trainer.finalize.
    try:
        from src.evaluation_visuals import build_per_task_report

        report = build_per_task_report(
            diagnostic_metrics_dir=os.path.join(base_dirs["metrics"], "diagnostic"),
            variants=list(variants),
            out_metrics_dir=base_dirs["metrics"],
            out_plots_dir=base_dirs["plots"],
            config=config,
            dataset_stats_path=os.path.join(base_dirs["metrics"], "dataset_stats.json"),
        )
        print(f"\nwrote per-task report: {report['per_task_metrics_csv']}")
        rev = report["significance"].get("reverse_leakage_check", {})
        if rev.get("red_flag_full_beats_yolo_cnn"):
            print("*** subtype reverse-leak RED FLAG set in aux_significance.json ***")
    except Exception as exc:
        print(f"warning: per-task report skipped ({exc})")

    if not skip_baselines:
        print("\nfull-suite CNN baselines")
        _set_artifact_dirs(
            config,
            model_dir=os.path.join(base_dirs["model"], "baselines"),
            plots_dir=os.path.join(base_dirs["plots"], "baselines"),
            metrics_dir=os.path.join(base_dirs["metrics"], "baselines"),
            benchmark_dir=base_dirs["benchmark"],
        )
        _sync_config_class(config)
        baseline_df = run_baselines(
            bundle.train_loader,
            bundle.val_loader,
            bundle.eval_loader,
            config,
            class_weights=class_weights_for_loss(bundle.class_weights, config),
            names=tuple(baselines),
            extra_eval_loaders=_secondary_eval_loaders(
                bundle, config.PRIMARY_EVAL_SPLIT
            ),
        )
        baseline_rows = []
        for _, row in baseline_df.iterrows():
            out = row.to_dict()
            out.update(
                {
                    "kind": "cnn_baseline",
                    "status": "ok",
                    "bounded_training": False,
                    "pretrained": bool(config.PRETRAINED),
                    "target_epochs": int(config.NUM_EPOCHS),
                    "eval_accuracy": row.get("accuracy"),
                    "eval_macro_f1": row.get("macro_f1"),
                    "eval_balanced_acc": row.get("balanced_acc"),
                }
            )
            baseline_rows.append(out)
        rows.extend(baseline_rows)

    if not skip_fast:
        print("\nfull-suite fast classical classifiers")
        _set_artifact_dirs(
            config,
            model_dir=os.path.join(base_dirs["model"], "fast_ml"),
            plots_dir=os.path.join(base_dirs["plots"], "fast_ml"),
            metrics_dir=os.path.join(base_dirs["metrics"], "fast_ml"),
            benchmark_dir=base_dirs["benchmark"],
        )
        _sync_config_class(config)
        fast_df = run_fast_ml_suite(
            bundle.splits["train"],
            bundle.splits["val"],
            bundle.splits[config.PRIMARY_EVAL_SPLIT],
            config,
            model_names=tuple(fast_models),
            extra_eval_dfs=_secondary_eval_frames(bundle, config.PRIMARY_EVAL_SPLIT),
        )
        fast_rows = []
        for _, row in fast_df.iterrows():
            out = row.to_dict()
            out.update(
                {
                    "kind": "fast_ml",
                    "bounded_training": False,
                    "pretrained": None,
                    "target_epochs": None,
                    "epochs_completed": None,
                    "train_steps_per_epoch": None,
                }
            )
            fast_rows.append(out)
        rows.extend(fast_rows)

    if not skip_benchmark:
        print("\nfull-suite throughput benchmarks")
        _set_artifact_dirs(
            config,
            model_dir=base_dirs["model"],
            plots_dir=base_dirs["plots"],
            metrics_dir=base_dirs["metrics"],
            benchmark_dir=base_dirs["benchmark"],
        )
        _sync_config_class(config)
        bench_rows = Benchmark(config).run_all(
            bundle.eval_loader,
            baseline_names=tuple(baselines) if not skip_baselines else (),
            diagnostic_variants=tuple(variants),
        )
        for row in bench_rows:
            rows.append(
                {
                    "model": row["name"],
                    "kind": "throughput",
                    "status": "ok",
                    "bounded_training": False,
                    "params": row["params"],
                    "gflops": row["gflops"],
                    "latency_ms_mean": row["latency_ms_mean"],
                    "latency_ms_std": row["latency_ms_std"],
                    "throughput_mean": row["throughput_mean"],
                    "throughput_std": row["throughput_std"],
                }
            )

    _set_artifact_dirs(
        config,
        model_dir=base_dirs["model"],
        plots_dir=base_dirs["plots"],
        metrics_dir=base_dirs["metrics"],
        benchmark_dir=base_dirs["benchmark"],
    )
    summary = pd.DataFrame(rows)
    summary_path = os.path.join(config.METRICS_DIR, "full50_summary.csv")
    summary.to_csv(summary_path, index=False)
    with open(os.path.join(config.METRICS_DIR, "full50_summary.json"), "w") as handle:
        json.dump(rows, handle, indent=2, default=float)
    _plot_suite_summary(summary, config.PLOTS_DIR, "full50")
    print(f"\nwrote {summary_path}")
    print(summary.to_string(index=False))


def cmd_baselines(config, names):
    from src.baselines import run_baselines

    bundle = build_dataloaders(config)
    run_baselines(
        bundle.train_loader,
        bundle.val_loader,
        bundle.eval_loader,
        config,
        class_weights=class_weights_for_loss(bundle.class_weights, config),
        names=tuple(names),
    )


def cmd_ablation(config):
    from src.ablation import run_ablation

    bundle = build_dataloaders(config)
    run_ablation(
        bundle.train_loader,
        bundle.val_loader,
        bundle.eval_loader,
        config,
        class_weights=class_weights_for_loss(bundle.class_weights, config),
    )


def cmd_benchmark(config):
    from src.benchmark import Benchmark

    bundle = build_dataloaders(config)
    Benchmark(config).run_all(bundle.eval_loader)


def _configure_eval_command(
    config,
    *,
    out,
    eval_split,
    image_size,
    batch_size,
    workers,
    pretrained_init,
):
    _set_results_dir(config, os.path.abspath(out))
    config.PRIMARY_EVAL_SPLIT = str(eval_split)
    config.IMAGE_SIZE = int(image_size)
    config.BATCH_SIZE = int(batch_size)
    config.DATALOADER_WORKERS = int(workers)
    config.PRETRAINED = bool(pretrained_init)
    config.HOMOLOGATE_SOURCES = False
    config.MAX_VAL_BATCHES_PER_EPOCH = None
    config.USE_TORCH_COMPILE = False
    _sync_config_class(config)
    config.create_dirs()


def cmd_paper_c2_ablation(
    config,
    *,
    out,
    checkpoint,
    eval_split,
    image_size,
    batch_size,
    workers,
    max_batches,
    throughput_passes,
    allow_random_init,
    pretrained_init,
):
    from src.paper_experiments import run_c2_ablation

    _configure_eval_command(
        config,
        out=out,
        eval_split=eval_split,
        image_size=image_size,
        batch_size=batch_size,
        workers=workers,
        pretrained_init=pretrained_init,
    )
    dump_run_config(
        {
            "command": "paper-c2-ablation",
            "checkpoint": checkpoint,
            "eval_split": eval_split,
            "max_batches": max_batches,
            "throughput_passes": throughput_passes,
            "allow_random_init": allow_random_init,
            "pretrained_init": pretrained_init,
        }
    )
    bundle = build_dataloaders(config)
    loader = bundle.loaders[config.PRIMARY_EVAL_SPLIT]
    table, report = run_c2_ablation(
        config,
        loader,
        checkpoint=checkpoint,
        allow_random_init=allow_random_init,
        max_batches=max_batches,
        throughput_passes=throughput_passes,
    )
    print(f"wrote {report['outputs']['table']}")
    print(f"wrote {report['outputs']['summary_plot']}")
    print(f"wrote {report['outputs']['confusion_plot']}")
    print(table.to_string(index=False))
    return table, report


def cmd_paper_c1_seven_class(
    config,
    *,
    out,
    checkpoint,
    eval_split,
    image_size,
    batch_size,
    workers,
    max_batches,
    allow_random_init,
    pretrained_init,
):
    from src.paper_experiments import run_c1_seven_class_export

    _configure_eval_command(
        config,
        out=out,
        eval_split=eval_split,
        image_size=image_size,
        batch_size=batch_size,
        workers=workers,
        pretrained_init=pretrained_init,
    )
    dump_run_config(
        {
            "command": "paper-c1-seven-class",
            "checkpoint": checkpoint,
            "eval_split": eval_split,
            "max_batches": max_batches,
            "allow_random_init": allow_random_init,
            "pretrained_init": pretrained_init,
        }
    )
    bundle = build_dataloaders(config)
    loader = bundle.loaders[config.PRIMARY_EVAL_SPLIT]
    table, report = run_c1_seven_class_export(
        config,
        loader,
        checkpoint=checkpoint,
        allow_random_init=allow_random_init,
        max_batches=max_batches,
    )
    print(f"wrote {report['outputs']['per_class_metrics']}")
    print(f"wrote {report['outputs']['probability_outputs']}")
    print(f"wrote {report['outputs']['confusion_matrix']}")
    print(f"wrote {report['outputs']['per_class_f1_bar']}")
    print(table.to_string(index=False))
    return table, report


def cmd_paper_c4_calibration(
    config,
    *,
    out,
    checkpoint,
    eval_split,
    image_size,
    batch_size,
    workers,
    max_batches,
    n_bins,
    allow_random_init,
    pretrained_init,
):
    from src.paper_experiments import run_c4_temperature_scaling

    _configure_eval_command(
        config,
        out=out,
        eval_split=eval_split,
        image_size=image_size,
        batch_size=batch_size,
        workers=workers,
        pretrained_init=pretrained_init,
    )
    dump_run_config(
        {
            "command": "paper-c4-calibration",
            "checkpoint": checkpoint,
            "eval_split": eval_split,
            "max_batches": max_batches,
            "n_bins": n_bins,
            "allow_random_init": allow_random_init,
            "pretrained_init": pretrained_init,
        }
    )
    bundle = build_dataloaders(config)
    loader = bundle.loaders[config.PRIMARY_EVAL_SPLIT]
    summary, report = run_c4_temperature_scaling(
        config,
        bundle.val_loader,
        loader,
        checkpoint=checkpoint,
        allow_random_init=allow_random_init,
        max_batches=max_batches,
        n_bins=n_bins,
    )
    print(f"wrote {report['outputs']['summary']}")
    print(f"wrote {report['outputs']['reliability_plot']}")
    print(summary.to_string(index=False))
    return summary, report


def cmd_paper_c3_seeds(config, *, out, seed_results, bootstrap_resamples):
    from src.paper_experiments import run_c3_seed_analysis

    _set_results_dir(config, os.path.abspath(out))
    _sync_config_class(config)
    config.create_dirs()
    dump_run_config(
        {
            "command": "paper-c3-seeds",
            "seed_results": seed_results,
            "bootstrap_resamples": bootstrap_resamples,
        }
    )
    seed_summary, ci, report = run_c3_seed_analysis(
        config,
        seed_result_dirs=seed_results,
        bootstrap_resamples=bootstrap_resamples,
    )
    print(f"wrote {report['outputs']['seed_summary']}")
    print(f"wrote {report['outputs']['bootstrap_ci']}")
    print(f"wrote {report['outputs']['seed_stability_bars']}")
    print(seed_summary.to_string(index=False))
    print(ci.to_string(index=False))
    return seed_summary, ci, report


def cmd_paper_c3_train_seed(
    config,
    *,
    seed,
    out,
    epochs,
    eval_split,
    image_size,
    batch_size,
    workers,
    max_train_batches,
    max_val_batches,
    bootstrap_resamples,
    no_pretrained,
    homologate_sources,
):
    from src.models import DiagnosticModel
    from src.train import Trainer

    seed = int(seed)
    out = out or os.path.join(config.BASE_DIR, f"results_seed{seed}")
    _set_results_dir(config, os.path.abspath(out))
    config.SEED = seed
    config.NUM_EPOCHS = int(epochs)
    config.PRIMARY_EVAL_SPLIT = str(eval_split)
    config.IMAGE_SIZE = int(image_size)
    config.BATCH_SIZE = int(batch_size)
    config.DATALOADER_WORKERS = int(workers)
    config.MAX_TRAIN_BATCHES_PER_EPOCH = max_train_batches
    config.MAX_VAL_BATCHES_PER_EPOCH = max_val_batches
    config.BOOTSTRAP_RESAMPLES = int(bootstrap_resamples)
    config.PRETRAINED = not bool(no_pretrained)
    config.HOMOLOGATE_SOURCES = bool(homologate_sources)
    config.USE_TORCH_COMPILE = False
    _sync_config_class(config)
    set_global_seed(config.SEED, config.DETERMINISTIC)
    config.create_dirs()
    dump_run_config(
        {
            "command": "paper-c3-train-seed",
            "seed": seed,
            "epochs": config.NUM_EPOCHS,
            "eval_split": config.PRIMARY_EVAL_SPLIT,
            "image_size": config.IMAGE_SIZE,
            "batch_size": config.BATCH_SIZE,
            "workers": config.DATALOADER_WORKERS,
            "max_train_batches": max_train_batches,
            "max_val_batches": max_val_batches,
            "bootstrap_resamples": config.BOOTSTRAP_RESAMPLES,
            "pretrained": config.PRETRAINED,
            "homologate_sources": config.HOMOLOGATE_SOURCES,
        }
    )
    bundle = build_dataloaders(config)
    model = DiagnosticModel(config, variant="full")
    trainer = Trainer(
        model, config, cancer_class_weights=class_weights_for_loss(bundle.class_weights, config)
    )
    history = trainer.train(bundle.train_loader, bundle.val_loader)
    print(f"\nPrimary eval ({config.PRIMARY_EVAL_SPLIT}):")
    summary = trainer.finalize(bundle.val_loader, bundle.eval_loader)
    print(f"wrote {os.path.join(config.METRICS_DIR, 'probability_outputs.csv')}")
    print(f"wrote {os.path.join(config.MODEL_DIR, 'best_model.pth')}")
    return history, summary


def cmd_paper_c5_latent(
    config,
    *,
    out,
    checkpoint,
    eval_split,
    image_size,
    batch_size,
    workers,
    max_batches,
    max_points,
    allow_random_init,
    pretrained_init,
):
    from src.paper_experiments import run_c5_latent_space

    _configure_eval_command(
        config,
        out=out,
        eval_split=eval_split,
        image_size=image_size,
        batch_size=batch_size,
        workers=workers,
        pretrained_init=pretrained_init,
    )
    dump_run_config(
        {
            "command": "paper-c5-latent",
            "checkpoint": checkpoint,
            "eval_split": eval_split,
            "max_batches": max_batches,
            "max_points": max_points,
            "allow_random_init": allow_random_init,
            "pretrained_init": pretrained_init,
        }
    )
    bundle = build_dataloaders(config)
    sep, report = run_c5_latent_space(
        config,
        bundle.loaders[config.PRIMARY_EVAL_SPLIT],
        checkpoint=checkpoint,
        allow_random_init=allow_random_init,
        max_batches=max_batches,
        max_points=max_points,
    )
    print(f"wrote {report['outputs']['latent_space_tsne']}")
    print(f"wrote {report['outputs']['latent_space_umap']}")
    print(f"wrote {report['outputs']['latent_separation']}")
    print(sep.to_string(index=False))
    return sep, report


def cmd_paper_c6_robustness(
    config,
    *,
    out,
    checkpoint,
    eval_split,
    image_size,
    batch_size,
    workers,
    max_batches,
    allow_random_init,
    pretrained_init,
):
    from src.paper_experiments import run_c6_robustness

    _configure_eval_command(
        config,
        out=out,
        eval_split=eval_split,
        image_size=image_size,
        batch_size=batch_size,
        workers=workers,
        pretrained_init=pretrained_init,
    )
    dump_run_config(
        {
            "command": "paper-c6-robustness",
            "checkpoint": checkpoint,
            "eval_split": eval_split,
            "max_batches": max_batches,
            "allow_random_init": allow_random_init,
            "pretrained_init": pretrained_init,
        }
    )
    bundle = build_dataloaders(config)
    summary, report = run_c6_robustness(
        config,
        bundle.loaders[config.PRIMARY_EVAL_SPLIT],
        checkpoint=checkpoint,
        allow_random_init=allow_random_init,
        max_batches=max_batches,
    )
    print(f"wrote {report['outputs']['summary']}")
    print(f"wrote {report['outputs']['robustness_bar']}")
    print(f"wrote {report['outputs']['robustness_heatmap']}")
    print(summary.to_string(index=False))
    return summary, report


def cmd_paper_c7_gradcam(
    config,
    *,
    out,
    checkpoint,
    eval_split,
    image_size,
    batch_size,
    workers,
    per_class,
    max_batches,
    allow_random_init,
    pretrained_init,
):
    from src.paper_experiments import run_c7_gradcam

    _configure_eval_command(
        config,
        out=out,
        eval_split=eval_split,
        image_size=image_size,
        batch_size=batch_size,
        workers=workers,
        pretrained_init=pretrained_init,
    )
    dump_run_config(
        {
            "command": "paper-c7-gradcam",
            "checkpoint": checkpoint,
            "eval_split": eval_split,
            "per_class": per_class,
            "max_batches": max_batches,
            "allow_random_init": allow_random_init,
            "pretrained_init": pretrained_init,
        }
    )
    bundle = build_dataloaders(config)
    focus, report = run_c7_gradcam(
        config,
        bundle.loaders[config.PRIMARY_EVAL_SPLIT],
        checkpoint=checkpoint,
        allow_random_init=allow_random_init,
        per_class=per_class,
        max_batches=max_batches,
    )
    print(f"wrote {report['outputs']['gradcam_grid']}")
    print(f"wrote {report['outputs']['focus_regions']}")
    print(focus.to_string(index=False))
    return focus, report


def cmd_paper_category_c_audit(
    config,
    *,
    out,
    c1_dir,
    c2_dir,
    c3_dir,
    c4_dir,
    c5_dir,
    c6_dir,
    c7_dir,
):
    from src.paper_experiments import run_category_c_audit

    _set_results_dir(config, os.path.abspath(out))
    _sync_config_class(config)
    config.create_dirs()
    result_dirs = {
        "c1": os.path.abspath(c1_dir),
        "c2": os.path.abspath(c2_dir),
        "c3": os.path.abspath(c3_dir),
        "c4": os.path.abspath(c4_dir),
        "c5": os.path.abspath(c5_dir),
        "c6": os.path.abspath(c6_dir),
        "c7": os.path.abspath(c7_dir),
    }
    dump_run_config({"command": "paper-category-c-audit", "result_dirs": result_dirs})
    report = run_category_c_audit(config, result_dirs=result_dirs)
    print(f"category C readiness: {report['overall_status']}")
    print(f"wrote {report['paths']['json']}")
    print(f"wrote {report['paths']['markdown']}")
    return report


def cmd_experiment(config, sample_fraction=None, skip_ablation=False):
    from src.experiment import run_experiment

    if sample_fraction is not None:
        config.SAMPLE_FRACTION = sample_fraction
        tag = f"sample{int(sample_fraction * 100)}"
        config.RESULTS_DIR = os.path.join(config.BASE_DIR, f"results_{tag}")
        config.MODEL_DIR = os.path.join(config.RESULTS_DIR, "models")
        config.PLOTS_DIR = os.path.join(config.RESULTS_DIR, "plots")
        config.METRICS_DIR = os.path.join(config.RESULTS_DIR, "metrics")
        config.BENCHMARK_DIR = os.path.join(config.RESULTS_DIR, "benchmarks")
        if sample_fraction <= 0.25:
            config.NUM_EPOCHS = min(config.NUM_EPOCHS, 12)
            config.BOOTSTRAP_RESAMPLES = min(config.BOOTSTRAP_RESAMPLES, 500)
            config.EARLY_STOP_PATIENCE = 5

    config.create_dirs()
    dump_run_config(
        {"command": "experiment", "sample_fraction": config.SAMPLE_FRACTION}
    )

    bundle = build_dataloaders(config)
    run_experiment(
        config,
        bundle,
        do_train=True,
        do_baselines=True,
        do_ablation=not skip_ablation,
        do_benchmark=True,
    )


def _load_full(config, checkpoint):
    from src.models import DiagnosticModel

    model = DiagnosticModel(config, variant="full")
    if checkpoint and os.path.exists(checkpoint):
        model.load_state_dict(
            torch.load(checkpoint, map_location=config.DEVICE), strict=False
        )
    else:
        print(f"warning: no checkpoint at {checkpoint}")
    return model.to(config.DEVICE)


def cmd_inverse(config, checkpoint):
    from src.inverse import run_inverse

    bundle = build_dataloaders(config)
    model = _load_full(config, checkpoint)
    run_inverse(model, bundle.eval_loader, config)


def cmd_explain(config, checkpoint):
    from src.explain import run_gradcam, run_shap

    bundle = build_dataloaders(config)
    model = _load_full(config, checkpoint)
    run_gradcam(model, bundle.eval_loader, config)
    run_shap(model, bundle.eval_loader, config)


def cmd_robustness(config, checkpoint):
    from src.robustness import run_robustness

    bundle = build_dataloaders(config)
    model = _load_full(config, checkpoint)
    run_robustness(model, bundle.eval_loader, config)


def cmd_external(config, checkpoint, path):
    from src.external_val import evaluate_external

    evaluate_external(checkpoint, path, config)


def main():
    parser = argparse.ArgumentParser(description="Inverse AI Diagnoser pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser(
        "train",
        help="train the full model; --grayscale-input/--stain-robust-augment for source-robustness",
    )
    p_train.add_argument("--out", default=None, help="results directory (default: config RESULTS_DIR)")
    p_train.add_argument("--grayscale-input", action="store_true",
                         help="drop color on every split (source-robustness test)")
    p_train.add_argument("--stain-robust-augment", action="store_true",
                         help="aggressive color/stain augmentation on the train split")
    p_speed = sub.add_parser(
        "speed-test",
        help="real-data bounded epoch timing with optimized device/dataloader path",
    )
    p_speed.add_argument("--epochs", type=int, default=1)
    p_speed.add_argument("--sample", type=float, default=0.02)
    p_speed.add_argument(
        "--variant",
        choices=["full", "yolo_cnn", "cnn_cinn", "yolo_cinn"],
        default="yolo_cnn",
    )
    p_speed.add_argument("--image-size", type=int, default=96)
    p_speed.add_argument("--batch-size", type=int, default=32)
    p_speed.add_argument("--max-train-batches", type=int, default=32)
    p_speed.add_argument("--max-val-batches", type=int, default=8)
    p_speed.add_argument("--workers", type=int, default=-1)
    p_speed.add_argument(
        "--pretrained",
        action="store_true",
        help="use ImageNet weights when available; off by default to avoid downloads during timing",
    )
    p_speed.add_argument(
        "--homologate",
        action="store_true",
        help="include train-only RGB homologation in the timing pipeline",
    )
    p_deep = sub.add_parser(
        "deep10-suite",
        help="10-epoch full-fidelity benchmark across neural variants, fast ML classifiers, and throughput",
    )
    p_deep.add_argument("--epochs", type=int, default=10)
    p_deep.add_argument(
        "--sample",
        type=float,
        default=None,
        help="patient-level train/val sample fraction; default None means full split",
    )
    p_deep.add_argument(
        "--variants",
        nargs="+",
        choices=["full", "yolo_cnn", "cnn_cinn", "yolo_cinn"],
        default=["full", "yolo_cnn", "cnn_cinn", "yolo_cinn"],
    )
    p_deep.add_argument(
        "--eval-split",
        choices=["balanced_test", "test", "diagnosis_test", "diagnosis_balanced_test"],
        default=Config.PRIMARY_EVAL_SPLIT,
        help="held-out split used for suite evaluation",
    )
    p_deep.add_argument("--image-size", type=int, default=224)
    p_deep.add_argument("--batch-size", type=int, default=32)
    p_deep.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
        help="cap train batches per epoch; default 0 is uncapped",
    )
    p_deep.add_argument(
        "--max-val-batches",
        type=int,
        default=0,
        help="cap validation batches during training; default 0 is uncapped",
    )
    p_deep.add_argument(
        "--fast-max-train",
        type=int,
        default=0,
        help="cap fast-ML train rows; default 0 is uncapped",
    )
    p_deep.add_argument(
        "--fast-max-eval",
        type=int,
        default=0,
        help="cap fast-ML eval rows; default 0 is uncapped",
    )
    p_deep.add_argument("--benchmark-batches", type=int, default=8)
    p_deep.add_argument("--workers", type=int, default=-1)
    p_deep.add_argument(
        "--pretrained",
        dest="pretrained",
        action="store_true",
        help="use ImageNet weights when available; enabled by default",
    )
    p_deep.add_argument(
        "--no-pretrained",
        dest="pretrained",
        action="store_false",
        help="disable ImageNet weights only for offline/debug runs",
    )
    p_deep.add_argument(
        "--full-fidelity",
        action="store_true",
        default=True,
        help="uncap train/val/fast-ML rows and force pretrained neural backbones (default)",
    )
    p_deep.set_defaults(pretrained=True)
    p_full50 = sub.add_parser(
        "full50-suite",
        help="50-epoch uncapped training/eval for all diagnostic variants, CNN baselines, fast ML, and throughput",
    )
    p_full50.add_argument("--epochs", type=int, default=50)
    p_full50.add_argument(
        "--variants",
        nargs="+",
        choices=["full", "yolo_cnn", "cnn_cinn", "yolo_cinn"],
        default=["full", "yolo_cnn", "cnn_cinn", "yolo_cinn"],
    )
    p_full50.add_argument(
        "--baselines",
        nargs="+",
        choices=["resnet18", "resnet50", "efficientnet_b0", "efficientnet_b3"],
        default=["resnet18", "resnet50", "efficientnet_b0", "efficientnet_b3"],
    )
    p_full50.add_argument("--fast-models", nargs="+", default=Config.FAST_MODEL_NAMES)
    p_full50.add_argument(
        "--eval-split",
        choices=["balanced_test", "test", "diagnosis_test", "diagnosis_balanced_test"],
        default=Config.PRIMARY_EVAL_SPLIT,
        help="held-out split used for all model comparisons",
    )
    p_full50.add_argument("--image-size", type=int, default=224)
    p_full50.add_argument("--batch-size", type=int, default=32)
    p_full50.add_argument("--workers", type=int, default=-1)
    p_full50.add_argument("--benchmark-batches", type=int, default=32)
    p_full50.add_argument(
        "--sample-fraction",
        type=float,
        default=Config.SAMPLE_FRACTION,
        help="patient sub-sample fraction; None/omit uses the Config default "
        "(0.25 for a same-day run). Pass a value or 0 to force full-fidelity (None).",
    )
    p_full50.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[Config.SEED],
        help="global seed(s); the suite runs the first seed (multi-seed looping is "
        "not wired into the shared summary).",
    )
    p_full50.add_argument(
        "--no-pretrained",
        action="store_true",
        help="debug/offline only: disable ImageNet weights for neural backbones",
    )
    p_full50.add_argument(
        "--skip-fast",
        action="store_true",
        help="skip classical ML classifiers",
    )
    p_full50.add_argument(
        "--skip-baselines",
        action="store_true",
        help="skip CNN baseline training",
    )
    p_full50.add_argument(
        "--skip-benchmark",
        action="store_true",
        help="skip throughput-only benchmarks",
    )
    p_audit = sub.add_parser(
        "audit-paper-readiness",
        help="write a gate-by-gate report for dataset, leakage, suite, plot, and conclusion readiness",
    )
    p_audit.add_argument(
        "--results-dir",
        default=os.path.join(Config.BASE_DIR, "results_full50"),
        help="result directory containing metrics/plots to audit",
    )
    p_audit.add_argument(
        "--suite",
        choices=["full50", "deep10"],
        default="full50",
        help="suite summary prefix to audit",
    )
    p_audit.add_argument("--target-epochs", type=int, default=50)
    p_audit.add_argument(
        "--min-macro-f1",
        type=float,
        default=0.70,
        help="minimum acceptable best macro-F1 for paper readiness",
    )
    p_audit.add_argument(
        "--skip-split-rebuild",
        action="store_true",
        help="read existing dataset_stats.json instead of rebuilding split stats",
    )
    p_audit.add_argument(
        "--controlled-manifest",
        default=os.path.join(Config.BASE_DIR, "setup_datasets.json"),
        help="manifest containing the controlled dataset contract",
    )
    p_audit.add_argument(
        "--controlled-dataset",
        default="trusted_hematology_controlled",
        help="controlled dataset name to validate during the paper audit",
    )
    p_audit.add_argument(
        "--skip-controlled-contract",
        action="store_true",
        help="skip the controlled-cohort contract gate for non-clinical experiments",
    )
    p_eval_report = sub.add_parser(
        "evaluation-report",
        help="aggregate real result artifacts into metric, frequency, overfitting, CNN-weight, ablation, classifier, and reasoning plots",
    )
    p_eval_report.add_argument(
        "--results-dir",
        default=os.path.join(Config.BASE_DIR, "results_full50"),
        help="result directory containing metrics/, plots/, models/, and paper/ artifacts",
    )
    p_eval_report.add_argument(
        "--out",
        default=os.path.join(Config.BASE_DIR, "results_full50", "evaluation_report"),
        help="directory for generated evaluation report artifacts",
    )
    p_eval_report.add_argument("--suite", default="full50")
    p_eval_report.add_argument(
        "--paper-dir",
        default=None,
        help="optional paper artifact directory containing c2/c5/etc.; defaults to <results-dir>/paper",
    )
    p_contract = sub.add_parser(
        "validate-controlled-dataset",
        help="validate the controlled hematology metadata table against its paper-ready data contract",
    )
    p_contract.add_argument(
        "--manifest",
        default=os.path.join(Config.BASE_DIR, "setup_datasets.json"),
        help="manifest containing the controlled dataset entry",
    )
    p_contract.add_argument(
        "--dataset",
        default="trusted_hematology_controlled",
        help="controlled dataset name to validate",
    )
    p_contract.add_argument(
        "--out",
        default=None,
        help="directory for controlled_dataset_contract_report.{json,md}",
    )
    p_template = sub.add_parser(
        "write-controlled-template",
        help="write a header-only controlled cohort metadata template and data dictionary",
    )
    p_template.add_argument(
        "--manifest",
        default=os.path.join(Config.BASE_DIR, "setup_datasets.json"),
        help="manifest containing the controlled dataset contract",
    )
    p_template.add_argument(
        "--dataset",
        default="trusted_hematology_controlled",
        help="controlled dataset name to template",
    )
    p_template.add_argument(
        "--out",
        default=None,
        help="output directory; defaults to the controlled dataset directory",
    )
    p_preflight = sub.add_parser(
        "training-preflight",
        help="time real forward/backward batches and estimate whether full-epoch training can hit the target speed",
    )
    p_preflight.add_argument(
        "--out",
        default=os.path.join(Config.BASE_DIR, "results_preflight"),
        help="directory for training_preflight_report.{json,md}",
    )
    p_preflight.add_argument(
        "--variant",
        choices=["full", "yolo_cnn", "cnn_cinn", "yolo_cinn"],
        default="full",
    )
    p_preflight.add_argument("--image-size", type=int, default=224)
    p_preflight.add_argument("--batch-size", type=int, default=32)
    p_preflight.add_argument("--workers", type=int, default=-1)
    p_preflight.add_argument("--probe-batches", type=int, default=4)
    p_preflight.add_argument(
        "--target-epoch-seconds",
        type=float,
        default=120.0,
        help="target full epoch duration; 120 seconds matches the requested 1-2 minute range",
    )
    p_preflight.add_argument(
        "--no-pretrained",
        action="store_true",
        help="disable pretrained weights for offline/debug preflight only",
    )
    p_shortcut = sub.add_parser(
        "shortcut-audit",
        help="train forbidden metadata-only probes to quantify source/path leakage risk",
    )
    p_shortcut.add_argument(
        "--out",
        default=os.path.join(Config.BASE_DIR, "results_shortcut_audit"),
        help="directory for shortcut_audit_report.{json,md}",
    )
    p_shortcut.add_argument(
        "--eval-splits",
        nargs="+",
        choices=SHORTCUT_EVAL_SPLITS,
        default=["balanced_test", "diagnosis_balanced_test"],
        help="held-out splits to audit; train is always included for overfit context",
    )
    p_shortcut.add_argument(
        "--risk-threshold",
        type=float,
        default=0.35,
        help="minimum suspicious macro-F1/balanced-accuracy for multiclass shortcut probes",
    )
    p_shortcut.add_argument(
        "--chance-margin",
        type=float,
        default=0.10,
        help="extra margin above chance used when a split has few classes",
    )
    p_shortcut.add_argument(
        "--path-depth",
        type=int,
        default=4,
        help="number of parent directories inspected by the forbidden path-structure probe",
    )
    p_domain = sub.add_parser(
        "domain-control",
        help="train morphology-free (color/thumbnail/blur) baselines to quantify the dataset confound",
    )
    p_domain.add_argument(
        "--out",
        default=os.path.join(Config.BASE_DIR, "results_domain_control"),
        help="directory for domain_control_report.json",
    )
    p_domain.add_argument(
        "--eval-splits",
        nargs="+",
        default=["balanced_test", "test"],
        help="held-out splits to score with the morphology-free baselines",
    )
    p_domain.add_argument(
        "--feature-sets",
        nargs="+",
        choices=list(("color_moments", "thumbnail", "blur")),
        default=["color_moments", "thumbnail"],
        help="which morphology-free feature sets to probe",
    )
    p_domain.add_argument(
        "--max-train",
        type=int,
        default=4000,
        help="cap on training images for feature extraction (0 = no cap)",
    )
    p_domain.add_argument(
        "--grayscale",
        action="store_true",
        help="compute the morphology-free features on color-collapsed images (isolates color vs brightness/layout)",
    )
    default_checkpoint = os.path.join(
        Config.BASE_DIR, "results_v5", "models", "best_model.pth"
    )
    p_c1 = sub.add_parser(
        "paper-c1-seven-class",
        help="C1: export balanced seven-class test metrics and plots from a checkpoint",
    )
    p_c1.add_argument("--out", default=os.path.join(Config.BASE_DIR, "results_c1"))
    p_c1.add_argument("--checkpoint", default=default_checkpoint)
    p_c1.add_argument(
        "--eval-split",
        choices=["balanced_test", "test", "diagnosis_test", "diagnosis_balanced_test"],
        default=Config.PRIMARY_EVAL_SPLIT,
    )
    p_c1.add_argument("--image-size", type=int, default=224)
    p_c1.add_argument("--batch-size", type=int, default=32)
    p_c1.add_argument("--workers", type=int, default=-1)
    p_c1.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="cap eval batches for local debugging only; 0 means uncapped",
    )
    p_c1.add_argument(
        "--allow-random-init",
        action="store_true",
        help="debug only: run without a checkpoint using random weights",
    )
    p_c1.add_argument(
        "--pretrained-init",
        action="store_true",
        help="initialize torchvision backbones with ImageNet weights before loading checkpoint",
    )
    p_c2 = sub.add_parser(
        "paper-c2-ablation",
        help="C2: four-way inference-only CINN ablation from a saved full checkpoint",
    )
    p_c2.add_argument("--out", default=os.path.join(Config.BASE_DIR, "results_c2"))
    p_c2.add_argument("--checkpoint", default=default_checkpoint)
    p_c2.add_argument(
        "--eval-split",
        choices=["balanced_test", "test", "diagnosis_test", "diagnosis_balanced_test"],
        default=Config.PRIMARY_EVAL_SPLIT,
    )
    p_c2.add_argument("--image-size", type=int, default=224)
    p_c2.add_argument("--batch-size", type=int, default=32)
    p_c2.add_argument("--workers", type=int, default=-1)
    p_c2.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="cap eval batches for local debugging only; 0 means uncapped",
    )
    p_c2.add_argument("--throughput-passes", type=int, default=5)
    p_c2.add_argument(
        "--allow-random-init",
        action="store_true",
        help="debug only: run without a checkpoint using random weights",
    )
    p_c2.add_argument(
        "--pretrained-init",
        action="store_true",
        help="initialize torchvision backbones with ImageNet weights before loading checkpoint",
    )
    p_c4 = sub.add_parser(
        "paper-c4-calibration",
        help="C4: fit temperature on validation logits and export before/after calibration",
    )
    p_c4.add_argument("--out", default=os.path.join(Config.BASE_DIR, "results_c4"))
    p_c4.add_argument("--checkpoint", default=default_checkpoint)
    p_c4.add_argument(
        "--eval-split",
        choices=["balanced_test", "test", "diagnosis_test", "diagnosis_balanced_test"],
        default=Config.PRIMARY_EVAL_SPLIT,
    )
    p_c4.add_argument("--image-size", type=int, default=224)
    p_c4.add_argument("--batch-size", type=int, default=32)
    p_c4.add_argument("--workers", type=int, default=-1)
    p_c4.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="cap val/eval batches for local debugging only; 0 means uncapped",
    )
    p_c4.add_argument("--n-bins", type=int, default=15)
    p_c4.add_argument(
        "--allow-random-init",
        action="store_true",
        help="debug only: run without a checkpoint using random weights",
    )
    p_c4.add_argument(
        "--pretrained-init",
        action="store_true",
        help="initialize torchvision backbones with ImageNet weights before loading checkpoint",
    )
    p_c3 = sub.add_parser(
        "paper-c3-seeds",
        help="C3: aggregate seed result folders into stability bars and bootstrap CIs",
    )
    p_c3.add_argument("--out", default=os.path.join(Config.BASE_DIR, "results_c3"))
    p_c3.add_argument(
        "--seed-results",
        nargs="+",
        default=[
            os.path.join(Config.BASE_DIR, f"results_seed{seed}")
            for seed in (42, 43, 44, 45, 46)
        ],
        help="result folders containing metrics/probability_outputs*.csv",
    )
    p_c3.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=Config.BOOTSTRAP_RESAMPLES,
    )
    p_c3_train = sub.add_parser(
        "paper-c3-train-seed",
        help="C3: train the full pipeline for one seed and export seed metrics",
    )
    p_c3_train.add_argument("--seed", type=int, required=True)
    p_c3_train.add_argument(
        "--out",
        default=None,
        help="seed result folder; default is results_seed<seed>",
    )
    p_c3_train.add_argument("--epochs", type=int, default=Config.NUM_EPOCHS)
    p_c3_train.add_argument(
        "--eval-split",
        choices=["balanced_test", "test", "diagnosis_test", "diagnosis_balanced_test"],
        default=Config.PRIMARY_EVAL_SPLIT,
    )
    p_c3_train.add_argument("--image-size", type=int, default=224)
    p_c3_train.add_argument("--batch-size", type=int, default=32)
    p_c3_train.add_argument("--workers", type=int, default=-1)
    p_c3_train.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
        help="cap train batches for local debugging only; 0 means uncapped",
    )
    p_c3_train.add_argument(
        "--max-val-batches",
        type=int,
        default=0,
        help="cap val/eval batches for local debugging only; 0 means uncapped",
    )
    p_c3_train.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=Config.BOOTSTRAP_RESAMPLES,
        help="bootstrap resamples for final CI export; reduce only for local debugging",
    )
    p_c3_train.add_argument(
        "--no-pretrained",
        action="store_true",
        help="disable ImageNet initialization, mainly for offline debugging",
    )
    p_c3_train.add_argument(
        "--homologate-sources",
        action="store_true",
        help="enable source homologation; off by default to match Category C eval commands",
    )
    p_c5 = sub.add_parser(
        "paper-c5-latent",
        help="C5: export CINN latent-space t-SNE/UMAP and separation metrics",
    )
    p_c5.add_argument("--out", default=os.path.join(Config.BASE_DIR, "results_c5"))
    p_c5.add_argument("--checkpoint", default=default_checkpoint)
    p_c5.add_argument(
        "--eval-split",
        choices=["balanced_test", "test", "diagnosis_test", "diagnosis_balanced_test"],
        default=Config.PRIMARY_EVAL_SPLIT,
    )
    p_c5.add_argument("--image-size", type=int, default=224)
    p_c5.add_argument("--batch-size", type=int, default=32)
    p_c5.add_argument("--workers", type=int, default=-1)
    p_c5.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="cap eval batches for local debugging only; 0 means uncapped",
    )
    p_c5.add_argument(
        "--max-points",
        type=int,
        default=0,
        help="cap embedded points for local debugging only; 0 means uncapped",
    )
    p_c5.add_argument("--allow-random-init", action="store_true")
    p_c5.add_argument("--pretrained-init", action="store_true")
    p_c6 = sub.add_parser(
        "paper-c6-robustness",
        help="C6: evaluate acquisition corruptions and export robustness plots",
    )
    p_c6.add_argument("--out", default=os.path.join(Config.BASE_DIR, "results_c6"))
    p_c6.add_argument("--checkpoint", default=default_checkpoint)
    p_c6.add_argument(
        "--eval-split",
        choices=["balanced_test", "test", "diagnosis_test", "diagnosis_balanced_test"],
        default=Config.PRIMARY_EVAL_SPLIT,
    )
    p_c6.add_argument("--image-size", type=int, default=224)
    p_c6.add_argument("--batch-size", type=int, default=32)
    p_c6.add_argument("--workers", type=int, default=-1)
    p_c6.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="cap eval batches for local debugging only; 0 means uncapped",
    )
    p_c6.add_argument("--allow-random-init", action="store_true")
    p_c6.add_argument("--pretrained-init", action="store_true")
    p_c7 = sub.add_parser(
        "paper-c7-gradcam",
        help="C7: export representative Grad-CAM attribution grid and focus table",
    )
    p_c7.add_argument("--out", default=os.path.join(Config.BASE_DIR, "results_c7"))
    p_c7.add_argument("--checkpoint", default=default_checkpoint)
    p_c7.add_argument(
        "--eval-split",
        choices=["balanced_test", "test", "diagnosis_test", "diagnosis_balanced_test"],
        default=Config.PRIMARY_EVAL_SPLIT,
    )
    p_c7.add_argument("--image-size", type=int, default=224)
    p_c7.add_argument("--batch-size", type=int, default=16)
    p_c7.add_argument("--workers", type=int, default=-1)
    p_c7.add_argument("--per-class", type=int, default=3)
    p_c7.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="cap eval batches for local debugging only; 0 means uncapped",
    )
    p_c7.add_argument("--allow-random-init", action="store_true")
    p_c7.add_argument("--pretrained-init", action="store_true")
    p_caudit = sub.add_parser(
        "paper-category-c-audit",
        help="audit C1-C7 reviewer artifacts for paper-ready completeness",
    )
    p_caudit.add_argument(
        "--out", default=os.path.join(Config.BASE_DIR, "results_category_c")
    )
    p_caudit.add_argument("--c1-dir", default=os.path.join(Config.BASE_DIR, "results_c1"))
    p_caudit.add_argument("--c2-dir", default=os.path.join(Config.BASE_DIR, "results_c2"))
    p_caudit.add_argument("--c3-dir", default=os.path.join(Config.BASE_DIR, "results_c3"))
    p_caudit.add_argument("--c4-dir", default=os.path.join(Config.BASE_DIR, "results_c4"))
    p_caudit.add_argument("--c5-dir", default=os.path.join(Config.BASE_DIR, "results_c5"))
    p_caudit.add_argument("--c6-dir", default=os.path.join(Config.BASE_DIR, "results_c6"))
    p_caudit.add_argument("--c7-dir", default=os.path.join(Config.BASE_DIR, "results_c7"))
    p_fast = sub.add_parser(
        "fast-train",
        help="fast classical ML suite on normalized, train-only scaled features",
    )
    p_fast.add_argument("--models", nargs="+", default=Config.FAST_MODEL_NAMES)
    p_fast.add_argument(
        "--feature-mode",
        choices=["image"],
        default=Config.FAST_FEATURE_MODE,
        help="leakage-safe image-derived features only",
    )
    p_fast.add_argument(
        "--max-train",
        type=int,
        default=Config.FAST_MAX_TRAIN_SAMPLES,
        help="stratified cap for fast training rows; 0 disables the cap",
    )
    p_fast.add_argument(
        "--max-eval",
        type=int,
        default=Config.FAST_MAX_EVAL_SAMPLES,
        help="stratified cap for val/eval rows; 0 disables the cap",
    )
    p_fast.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=Config.FAST_BOOTSTRAP_RESAMPLES,
        help="bootstrap resamples for fast metrics confidence intervals",
    )
    p_base = sub.add_parser("baselines")
    p_base.add_argument("--models", nargs="+", default=["resnet50", "efficientnet_b0"])
    sub.add_parser("ablation")
    sub.add_parser("benchmark")
    p_exp = sub.add_parser("experiment", help="train + baselines + ablation + benchmark")
    p_exp.add_argument(
        "--sample",
        type=float,
        default=None,
        help="subsample train/val patients (e.g. 0.25); results -> results_sample25/",
    )
    p_exp.add_argument(
        "--skip-ablation", action="store_true", help="skip ablation variants (faster)"
    )
    for name in ("inverse", "explain", "robustness"):
        p = sub.add_parser(name)
        p.add_argument(
            "--checkpoint", default=os.path.join(Config.MODEL_DIR, "best_model.pth")
        )
    p_ext = sub.add_parser("external")
    p_ext.add_argument("--path", required=True)
    p_ext.add_argument(
        "--checkpoint", default=os.path.join(Config.MODEL_DIR, "best_model.pth")
    )
    p_norm = sub.add_parser("normalize-datasets")
    p_norm.add_argument(
        "--manifest",
        default=Config.DATASET_MANIFEST,
        help="JSON manifest listing separate datasets to normalize",
    )
    p_norm.add_argument(
        "--out",
        default=Config.NORMALIZED_DATA_DIR,
        help="directory for normalized CSV exports",
    )
    args = parser.parse_args()

    config = Config()
    set_global_seed(config.SEED, config.DETERMINISTIC)
    if args.command not in (
        "normalize-datasets",
        "speed-test",
        "deep10-suite",
        "full50-suite",
        "audit-paper-readiness",
        "evaluation-report",
        "validate-controlled-dataset",
        "write-controlled-template",
        "training-preflight",
        "shortcut-audit",
        "paper-c1-seven-class",
        "paper-c2-ablation",
        "paper-c3-train-seed",
        "paper-c3-seeds",
        "paper-c4-calibration",
        "paper-c5-latent",
        "paper-c6-robustness",
        "paper-c7-gradcam",
        "paper-category-c-audit",
    ):
        config.create_dirs()
        dump_run_config({"command": args.command})

    if args.command == "train":
        cmd_train(
            config,
            out=args.out,
            grayscale_input=args.grayscale_input,
            stain_robust_augment=args.stain_robust_augment,
        )
    elif args.command == "speed-test":
        cmd_speed_test(
            config,
            epochs=args.epochs,
            sample=args.sample,
            variant=args.variant,
            image_size=args.image_size,
            batch_size=args.batch_size,
            max_train_batches=args.max_train_batches,
            max_val_batches=args.max_val_batches,
            workers=args.workers,
            pretrained=args.pretrained,
            homologate=args.homologate,
        )
    elif args.command == "deep10-suite":
        cmd_deep10_suite(
            config,
            epochs=args.epochs,
            sample=args.sample,
            variants=args.variants,
            eval_split=args.eval_split,
            image_size=args.image_size,
            batch_size=args.batch_size,
            max_train_batches=args.max_train_batches,
            max_val_batches=args.max_val_batches,
            fast_max_train=args.fast_max_train,
            fast_max_eval=args.fast_max_eval,
            benchmark_batches=args.benchmark_batches,
            workers=args.workers,
            pretrained=args.pretrained,
            full_fidelity=args.full_fidelity,
        )
    elif args.command == "full50-suite":
        cmd_full50_suite(
            config,
            epochs=args.epochs,
            variants=args.variants,
            baselines=args.baselines,
            fast_models=args.fast_models,
            eval_split=args.eval_split,
            image_size=args.image_size,
            batch_size=args.batch_size,
            workers=args.workers,
            benchmark_batches=args.benchmark_batches,
            no_pretrained=args.no_pretrained,
            skip_fast=args.skip_fast,
            skip_baselines=args.skip_baselines,
            skip_benchmark=args.skip_benchmark,
            sample_fraction=args.sample_fraction,
            seeds=args.seeds,
        )
    elif args.command == "audit-paper-readiness":
        cmd_audit_paper_readiness(
            config,
            results_dir=args.results_dir,
            suite_name=args.suite,
            target_epochs=args.target_epochs,
            min_macro_f1=args.min_macro_f1,
            skip_split_rebuild=args.skip_split_rebuild,
            controlled_manifest=args.controlled_manifest,
            controlled_dataset=args.controlled_dataset,
            skip_controlled_contract=args.skip_controlled_contract,
        )
    elif args.command == "evaluation-report":
        from src.evaluation_visuals import generate_evaluation_report

        report = generate_evaluation_report(
            os.path.abspath(args.results_dir),
            os.path.abspath(args.out),
            suite=args.suite,
            paper_dir=os.path.abspath(args.paper_dir) if args.paper_dir else None,
        )
        print(f"wrote evaluation report to {os.path.abspath(args.out)}")
        print(f"generated graphs: {len(report.get('generated_graphs', []))}")
        if report.get("logic_validation", {}).get("blocked_items"):
            print("blocked/limited items:")
            for item in report["logic_validation"]["blocked_items"]:
                print(f"  - {item}")
    elif args.command == "validate-controlled-dataset":
        cmd_validate_controlled_dataset(
            config,
            manifest=args.manifest,
            dataset=args.dataset,
            out=args.out,
        )
    elif args.command == "write-controlled-template":
        cmd_write_controlled_template(
            config,
            manifest=args.manifest,
            dataset=args.dataset,
            out=args.out,
        )
    elif args.command == "training-preflight":
        cmd_training_preflight(
            config,
            out=args.out,
            variant=args.variant,
            image_size=args.image_size,
            batch_size=args.batch_size,
            workers=args.workers,
            probe_batches=args.probe_batches,
            target_epoch_seconds=args.target_epoch_seconds,
            pretrained=not args.no_pretrained,
        )
    elif args.command == "shortcut-audit":
        cmd_shortcut_audit(
            config,
            out=args.out,
            eval_splits=args.eval_splits,
            risk_threshold=args.risk_threshold,
            chance_margin=args.chance_margin,
            path_depth=args.path_depth,
        )
    elif args.command == "domain-control":
        cmd_domain_control(
            config,
            out=args.out,
            eval_splits=args.eval_splits,
            feature_sets=args.feature_sets,
            max_train=args.max_train,
            grayscale=args.grayscale,
        )
    elif args.command == "paper-c2-ablation":
        cmd_paper_c2_ablation(
            config,
            out=args.out,
            checkpoint=args.checkpoint,
            eval_split=args.eval_split,
            image_size=args.image_size,
            batch_size=args.batch_size,
            workers=args.workers,
            max_batches=_cap_or_none(args.max_batches),
            throughput_passes=args.throughput_passes,
            allow_random_init=args.allow_random_init,
            pretrained_init=args.pretrained_init,
        )
    elif args.command == "paper-c1-seven-class":
        cmd_paper_c1_seven_class(
            config,
            out=args.out,
            checkpoint=args.checkpoint,
            eval_split=args.eval_split,
            image_size=args.image_size,
            batch_size=args.batch_size,
            workers=args.workers,
            max_batches=_cap_or_none(args.max_batches),
            allow_random_init=args.allow_random_init,
            pretrained_init=args.pretrained_init,
        )
    elif args.command == "paper-c4-calibration":
        cmd_paper_c4_calibration(
            config,
            out=args.out,
            checkpoint=args.checkpoint,
            eval_split=args.eval_split,
            image_size=args.image_size,
            batch_size=args.batch_size,
            workers=args.workers,
            max_batches=_cap_or_none(args.max_batches),
            n_bins=args.n_bins,
            allow_random_init=args.allow_random_init,
            pretrained_init=args.pretrained_init,
        )
    elif args.command == "paper-c3-seeds":
        cmd_paper_c3_seeds(
            config,
            out=args.out,
            seed_results=args.seed_results,
            bootstrap_resamples=args.bootstrap_resamples,
        )
    elif args.command == "paper-c3-train-seed":
        cmd_paper_c3_train_seed(
            config,
            seed=args.seed,
            out=args.out,
            epochs=args.epochs,
            eval_split=args.eval_split,
            image_size=args.image_size,
            batch_size=args.batch_size,
            workers=args.workers,
            max_train_batches=_cap_or_none(args.max_train_batches),
            max_val_batches=_cap_or_none(args.max_val_batches),
            bootstrap_resamples=args.bootstrap_resamples,
            no_pretrained=args.no_pretrained,
            homologate_sources=args.homologate_sources,
        )
    elif args.command == "paper-c5-latent":
        cmd_paper_c5_latent(
            config,
            out=args.out,
            checkpoint=args.checkpoint,
            eval_split=args.eval_split,
            image_size=args.image_size,
            batch_size=args.batch_size,
            workers=args.workers,
            max_batches=_cap_or_none(args.max_batches),
            max_points=_cap_or_none(args.max_points),
            allow_random_init=args.allow_random_init,
            pretrained_init=args.pretrained_init,
        )
    elif args.command == "paper-c6-robustness":
        cmd_paper_c6_robustness(
            config,
            out=args.out,
            checkpoint=args.checkpoint,
            eval_split=args.eval_split,
            image_size=args.image_size,
            batch_size=args.batch_size,
            workers=args.workers,
            max_batches=_cap_or_none(args.max_batches),
            allow_random_init=args.allow_random_init,
            pretrained_init=args.pretrained_init,
        )
    elif args.command == "paper-c7-gradcam":
        cmd_paper_c7_gradcam(
            config,
            out=args.out,
            checkpoint=args.checkpoint,
            eval_split=args.eval_split,
            image_size=args.image_size,
            batch_size=args.batch_size,
            workers=args.workers,
            per_class=args.per_class,
            max_batches=_cap_or_none(args.max_batches),
            allow_random_init=args.allow_random_init,
            pretrained_init=args.pretrained_init,
        )
    elif args.command == "paper-category-c-audit":
        cmd_paper_category_c_audit(
            config,
            out=args.out,
            c1_dir=args.c1_dir,
            c2_dir=args.c2_dir,
            c3_dir=args.c3_dir,
            c4_dir=args.c4_dir,
            c5_dir=args.c5_dir,
            c6_dir=args.c6_dir,
            c7_dir=args.c7_dir,
        )
    elif args.command == "fast-train":
        cmd_fast_train(
            config,
            args.models,
            feature_mode=args.feature_mode,
            max_train=None if args.max_train == 0 else args.max_train,
            max_eval=None if args.max_eval == 0 else args.max_eval,
            bootstrap_resamples=args.bootstrap_resamples,
        )
    elif args.command == "baselines":
        cmd_baselines(config, args.models)
    elif args.command == "ablation":
        cmd_ablation(config)
    elif args.command == "benchmark":
        cmd_benchmark(config)
    elif args.command == "experiment":
        cmd_experiment(
            config, sample_fraction=args.sample, skip_ablation=args.skip_ablation
        )
    elif args.command == "inverse":
        cmd_inverse(config, args.checkpoint)
    elif args.command == "explain":
        cmd_explain(config, args.checkpoint)
    elif args.command == "robustness":
        cmd_robustness(config, args.checkpoint)
    elif args.command == "external":
        cmd_external(config, args.checkpoint, args.path)
    elif args.command == "normalize-datasets":
        from src.normalized_data import normalize_from_manifest

        normalize_from_manifest(config, args.manifest, args.out)


if __name__ == "__main__":
    main()
