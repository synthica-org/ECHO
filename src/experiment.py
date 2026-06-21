"""Unified experiment runner — one data pipeline, one eval protocol, all comparators.

Every model (full architecture, ablation variants, ResNet/EfficientNet baselines)
trains on the same loaders and is scored on the same primary eval split so there
is no hidden advantage from a different holdout or preprocessing path.
"""

import json
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import Config, dump_run_config
from .models import CompleteDiagnosticModelV5
from .train import TrainerV5
from . import stats as stats_mod
from .baselines import run_baselines
from .ablation import run_ablation
from .benchmark import ArchitectureBenchmark


@dataclass
class ExperimentBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    eval_loader: DataLoader
    class_weights: np.ndarray
    splits: Dict[str, pd.DataFrame]


# Settings that must match across main model, baselines, and ablations.
FAIR_TRAINING_KEYS = (
    "BATCH_SIZE", "LEARNING_RATE", "WEIGHT_DECAY", "NUM_EPOCHS", "WARMUP_EPOCHS",
    "LABEL_SMOOTHING", "FOCAL_GAMMA", "EARLY_STOP_PATIENCE", "GRAD_CLIP_NORM",
    "PRETRAINED", "USE_WEIGHTED_SAMPLER", "USE_CLASS_WEIGHTED_LOSS", "CLASS_WEIGHT_CAP",
    "HOMOLOGATE_SOURCES", "IMAGE_SIZE", "SAMPLE_FRACTION", "SEED",
)


def fairness_manifest(config: Config, splits: Dict[str, pd.DataFrame]) -> dict:
    eval_name = config.PRIMARY_EVAL_SPLIT
    return {
        "protocol": "fair_unified_eval",
        "primary_eval_split": eval_name,
        "sample_fraction": config.SAMPLE_FRACTION,
        "shared_training": {k: getattr(config, k) for k in FAIR_TRAINING_KEYS},
        "notes": [
            "All classifiers share train/val loaders (homologation, augment, weighted sampler).",
            "Headline accuracy/F1 are computed on PRIMARY_EVAL_SPLIT only.",
            "Compute benchmark times inference on the same eval batches (no extra tuning).",
            "Full model flow warmup (NN_WARMUP_EPOCHS) is architectural, not a data advantage.",
        ],
        "split_sizes": {name: len(df) for name, df in splits.items() if df is not None},
    }


def save_fairness_manifest(config: Config, splits: Dict[str, pd.DataFrame]) -> str:
    config.create_dirs()
    path = os.path.join(config.METRICS_DIR, "fairness_manifest.json")
    with open(path, "w") as fh:
        json.dump(fairness_manifest(config, splits), fh, indent=2)
    print(f"Saved fairness protocol -> {path}")
    return path


def _cw_tensor(class_weights, config: Config):
    return class_weights if config.USE_CLASS_WEIGHTED_LOSS else None


def run_unified_experiment(
    config: Config,
    bundle: ExperimentBundle,
    *,
    do_train: bool = True,
    do_baselines: bool = True,
    do_ablation: bool = True,
    do_benchmark: bool = True,
    baseline_names=("resnet50", "efficientnet_b0"),
) -> pd.DataFrame:
    """Train/score every comparator under identical data conditions."""
    save_fairness_manifest(config, bundle.splits)
    cw = _cw_tensor(bundle.class_weights, config)
    eval_loader = bundle.eval_loader
    comparison_rows = []

    if do_train:
        print(f"\n{'#' * 60}\nFULL MODEL (fair protocol)\n{'#' * 60}")
        model = CompleteDiagnosticModelV5(config, variant="full")
        trainer = TrainerV5(model, config, cancer_class_weights=cw)
        trainer.train(bundle.train_loader, bundle.val_loader)
        _, store, ci, _ = trainer.finalize(bundle.val_loader, eval_loader)
        comparison_rows.append({
            "model": "full_pipeline",
            "kind": "proposed",
            "accuracy": ci["accuracy"]["point"],
            "macro_f1": ci["macro_f1"]["point"],
            "balanced_acc": ci["balanced_accuracy"]["point"],
            "accuracy_ci": stats_mod.format_ci(ci["accuracy"]),
            "macro_f1_ci": stats_mod.format_ci(ci["macro_f1"]),
            "eval_split": config.PRIMARY_EVAL_SPLIT,
            "n_eval": len(store["cancer_labels"]),
        })
        del model, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if do_baselines:
        print(f"\n{'#' * 60}\nBASELINES (same loaders / eval)\n{'#' * 60}")
        base_df = run_baselines(
            bundle.train_loader, bundle.val_loader, eval_loader, config,
            class_weights=cw, names=baseline_names,
        )
        for _, row in base_df.iterrows():
            comparison_rows.append({
                "model": row["model"],
                "kind": "baseline",
                "accuracy": row["accuracy"],
                "macro_f1": row["macro_f1"],
                "balanced_acc": row["balanced_acc"],
                "accuracy_ci": row["accuracy_ci"],
                "macro_f1_ci": row["macro_f1_ci"],
                "eval_split": config.PRIMARY_EVAL_SPLIT,
                "n_eval": int(bundle.splits[config.PRIMARY_EVAL_SPLIT].shape[0]),
            })

    if do_ablation:
        print(f"\n{'#' * 60}\nABLATION (same loaders / eval)\n{'#' * 60}")
        ab_df, _ = run_ablation(
            bundle.train_loader, bundle.val_loader, eval_loader, config,
            class_weights=cw,
        )
        for _, row in ab_df.iterrows():
            comparison_rows.append({
                "model": row["variant"],
                "kind": "ablation",
                "accuracy": row["accuracy"],
                "macro_f1": row["macro_f1"],
                "balanced_acc": row["balanced_acc"],
                "accuracy_ci": "",
                "macro_f1_ci": row["macro_f1_ci"],
                "eval_split": config.PRIMARY_EVAL_SPLIT,
                "n_eval": int(bundle.splits[config.PRIMARY_EVAL_SPLIT].shape[0]),
            })

    if do_benchmark:
        print(f"\n{'#' * 60}\nCOMPUTE BENCHMARK (same eval batches)\n{'#' * 60}")
        ArchitectureBenchmark(config).run_all(eval_loader, baseline_names=baseline_names)

    if comparison_rows:
        cmp_df = pd.DataFrame(comparison_rows)
        path = os.path.join(config.METRICS_DIR, "fair_comparison.csv")
        cmp_df.to_csv(path, index=False)
        print(f"\n{'=' * 60}\nFAIR COMPARISON (identical eval: {config.PRIMARY_EVAL_SPLIT})\n{'=' * 60}")
        print(cmp_df.to_string(index=False))
        print(f"\nSaved -> {path}")
        return cmp_df
    return pd.DataFrame()
