import json
import os
from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import Config
from .models import DiagnosticModel
from .train import Trainer
from . import stats
from .baselines import run_baselines
from .ablation import run_ablation
from .benchmark import Benchmark
from .data import class_weights_for_loss


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    eval_loader: DataLoader
    class_weights: np.ndarray
    splits: Dict[str, pd.DataFrame]
    loaders: Dict[str, DataLoader] = field(default_factory=dict)


LOG_KEYS = (
    "BATCH_SIZE",
    "LEARNING_RATE",
    "WEIGHT_DECAY",
    "NUM_EPOCHS",
    "WARMUP_EPOCHS",
    "LABEL_SMOOTHING",
    "FOCAL_GAMMA",
    "EARLY_STOP_PATIENCE",
    "GRAD_CLIP_NORM",
    "PRETRAINED",
    "USE_WEIGHTED_SAMPLER",
    "USE_CLASS_WEIGHTED_LOSS",
    "CLASS_WEIGHT_CAP",
    "HOMOLOGATE_SOURCES",
    "IMAGE_SIZE",
    "SAMPLE_FRACTION",
    "SEED",
)


def write_eval_log(config: Config, splits: Dict[str, pd.DataFrame]) -> str:
    config.create_dirs()
    path = os.path.join(config.METRICS_DIR, "eval_log.json")
    payload = {
        "eval_split": config.PRIMARY_EVAL_SPLIT,
        "sample_fraction": config.SAMPLE_FRACTION,
        "training": {k: getattr(config, k) for k in LOG_KEYS},
        "split_sizes": {name: len(df) for name, df in splits.items() if df is not None},
    }
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    return path


def run_experiment(
    config: Config,
    bundle: DataBundle,
    *,
    do_train: bool = True,
    do_baselines: bool = True,
    do_ablation: bool = True,
    do_benchmark: bool = True,
    baseline_names=("resnet50", "efficientnet_b0"),
) -> pd.DataFrame:
    write_eval_log(config, bundle.splits)
    cw = class_weights_for_loss(bundle.class_weights, config)
    eval_loader = bundle.eval_loader
    rows = []

    if do_train:
        print("\nfull model")
        model = DiagnosticModel(config, variant="full")
        trainer = Trainer(model, config, cancer_class_weights=cw)
        trainer.train(bundle.train_loader, bundle.val_loader)
        _, store, ci, _ = trainer.finalize(bundle.val_loader, eval_loader)
        rows.append(
            {
                "model": "full",
                "kind": "main",
                "accuracy": ci["accuracy"]["point"],
                "macro_f1": ci["macro_f1"]["point"],
                "balanced_acc": ci["balanced_accuracy"]["point"],
                "accuracy_ci": stats.format_ci(ci["accuracy"]),
                "macro_f1_ci": stats.format_ci(ci["macro_f1"]),
                "eval_split": config.PRIMARY_EVAL_SPLIT,
                "n_eval": len(store["cancer_labels"]),
            }
        )
        del model, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if do_baselines:
        print("\nbaselines")
        base_df = run_baselines(
            bundle.train_loader,
            bundle.val_loader,
            eval_loader,
            config,
            class_weights=cw,
            names=baseline_names,
        )
        for _, row in base_df.iterrows():
            rows.append(
                {
                    "model": row["model"],
                    "kind": "baseline",
                    "accuracy": row["accuracy"],
                    "macro_f1": row["macro_f1"],
                    "balanced_acc": row["balanced_acc"],
                    "accuracy_ci": row["accuracy_ci"],
                    "macro_f1_ci": row["macro_f1_ci"],
                    "eval_split": config.PRIMARY_EVAL_SPLIT,
                    "n_eval": int(bundle.splits[config.PRIMARY_EVAL_SPLIT].shape[0]),
                }
            )

    if do_ablation:
        print("\nablation")
        ab_df, _ = run_ablation(
            bundle.train_loader,
            bundle.val_loader,
            eval_loader,
            config,
            class_weights=cw,
        )
        for _, row in ab_df.iterrows():
            rows.append(
                {
                    "model": row["variant"],
                    "kind": "ablation",
                    "accuracy": row["accuracy"],
                    "macro_f1": row["macro_f1"],
                    "balanced_acc": row["balanced_acc"],
                    "accuracy_ci": "",
                    "macro_f1_ci": row["macro_f1_ci"],
                    "eval_split": config.PRIMARY_EVAL_SPLIT,
                    "n_eval": int(bundle.splits[config.PRIMARY_EVAL_SPLIT].shape[0]),
                }
            )

    if do_benchmark:
        print("\nbenchmark")
        Benchmark(config).run_all(eval_loader, baseline_names=baseline_names)

    if not rows:
        return pd.DataFrame()
    cmp_df = pd.DataFrame(rows)
    path = os.path.join(config.METRICS_DIR, "comparison.csv")
    cmp_df.to_csv(path, index=False)
    print(f"\ncomparison ({config.PRIMARY_EVAL_SPLIT})")
    print(cmp_df.to_string(index=False))
    print(f"wrote {path}")
    return cmp_df


ExperimentBundle = DataBundle
run_unified_experiment = run_experiment
