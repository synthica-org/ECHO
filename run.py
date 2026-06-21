"""Command-line entry point for the Inverse AI Diagnoser pipeline.

Subcommands
-----------
    smoke        offline self-test on synthetic tensors (no data, no download)
    train        train the full model with patient-level splits + honest eval
    baselines    train fairly-tuned ResNet/EfficientNet comparators
    ablation     YOLO+CNN / CNN+CINN / YOLO+CINN / Full with significance tests
    benchmark    compute-cost (params / FLOPs / latency) comparison
    inverse      backward-sampling and counterfactual analysis (needs a checkpoint)
    explain      Grad-CAM (+ optional SHAP) saliency (needs a checkpoint)
    robustness   image-degradation stress tests (needs a checkpoint)
    external     evaluate a checkpoint on an independent dataset directory

Examples
--------
    python run.py smoke
    python run.py train
    python run.py baselines --models resnet50 efficientnet_b0
    python run.py ablation
    python run.py inverse --checkpoint results_v5/models/best_model.pth
    python run.py external --path /data/other_hospital --checkpoint results_v5/models/best_model.pth
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# Make matplotlib writable and seed everything before heavy imports use them.
from src.config import Config, configure_matplotlib_cache, set_global_seed, dump_run_config

configure_matplotlib_cache()

from src.data import (
    LargeScaleDatasetLoader, CellDataset, split_by_patient, build_balanced_eval,
    export_dataset_stats, find_image_root, compute_class_weights,
    subsample_splits_by_patient,
)
from src.experiment import ExperimentBundle, run_unified_experiment
from src.models import CompleteDiagnosticModelV5
from src.train import TrainerV5
from src.labels import BiologicalMapper, MORPHOLOGY_PRIOR_DIM


# --------------------------------------------------------------------------
# Real-data loaders
# --------------------------------------------------------------------------
def build_dataloaders(config: Config):
    from src.homologate import SourceHomologator
    from src.cancer_corpus import CancerCorpusLoader

    config.create_dirs()

    loader = LargeScaleDatasetLoader(config)
    matek_root = find_image_root(config.MATEK_PATH)
    bone = config.BONE_MARROW_PATH if os.path.exists(config.BONE_MARROW_PATH) else None
    morph_df = loader.create_combined_dataset(matek_path=matek_root, bone_marrow_path=bone)
    if not len(morph_df):
        print(f"\nERROR: no morphology data under {config.MATEK_PATH}. Run setup_datasets.py.")
        sys.exit(1)
    morph_df["label_source"] = "morphology"

    corpus_df = pd.DataFrame()
    if config.USE_CANCER_CORPUS and os.path.exists(config.CANCER_CORPUS_PATH):
        corpus_df = CancerCorpusLoader(config).load_cnmc(config.CANCER_CORPUS_PATH)
    elif config.USE_CANCER_CORPUS:
        print(f"\n[warn] cancer corpus not found at {config.CANCER_CORPUS_PATH}")
        print("       run: python setup_datasets.py   (downloads C-NMC ALL/hem labels)")

    df = CancerCorpusLoader.merge_with_morphology(corpus_df, morph_df)

    train_df, val_df, test_df = split_by_patient(df, config)

    if config.SAMPLE_FRACTION is not None and config.SAMPLE_FRACTION < 1.0:
        train_df, val_df = subsample_splits_by_patient(train_df, val_df, config.SAMPLE_FRACTION, config)

    balanced_df = build_balanced_eval(test_df, config)

    homologator = None
    if config.HOMOLOGATE_SOURCES:
        homologator = SourceHomologator().fit(train_df)
        homologator.save(os.path.join(config.METRICS_DIR, config.HOMOLOG_STATS))
        print(f"Homologated {len(homologator.stats)} scanner/stain sources to common RGB space.")

    export_dataset_stats(
        {"train": train_df, "val": val_df, "test": test_df, "balanced_test": balanced_df}, config
    )

    class_weights = compute_class_weights(train_df, config)
    print("\nTrain cancer-class support / weight:")
    for i, name in enumerate(config.CANCER_CLASSES):
        n = int((train_df["cancer_label"] == i).sum())
        print(f"  {name:8s}: {n:7d} samples  weight={class_weights[i]:.3f}")

    # Multiprocess loaders break on some macOS/sandbox setups (torch shm).
    nw = 0 if sys.platform.startswith(("win", "darwin")) else 2
    if config.USE_WEIGHTED_SAMPLER:
        sample_weights = class_weights[train_df["cancer_label"].to_numpy()]
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double), len(sample_weights), replacement=True
        )
        train_kwargs = {"sampler": sampler}
    else:
        train_kwargs = {"shuffle": True}

    def mk(dataframe, augment, **kw):
        return DataLoader(
            CellDataset(dataframe, config, augment=augment, homologator=homologator),
            batch_size=config.BATCH_SIZE, num_workers=nw, pin_memory=True, **kw,
        )

    train_loader = mk(train_df, True, **train_kwargs)
    val_loader = mk(val_df, False, shuffle=False)
    test_loader = mk(test_df, False, shuffle=False)
    balanced_loader = mk(balanced_df, False, shuffle=False)
    eval_loader = balanced_loader if config.PRIMARY_EVAL_SPLIT == "balanced_test" else test_loader

    splits = {
        "train": train_df, "val": val_df, "test": test_df, "balanced_test": balanced_df,
    }
    bundle = ExperimentBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        eval_loader=eval_loader,
        class_weights=class_weights,
        splits=splits,
    )
    return bundle


def build_dataloaders_legacy(config: Config):
    """Backward-compatible tuple return for commands that unpack loaders directly."""
    b = build_dataloaders(config)
    return b.train_loader, b.val_loader, b.test_loader, b.eval_loader, b.class_weights


def _cw_tensor(class_weights, config):
    return class_weights if config.USE_CLASS_WEIGHTED_LOSS else None


# --------------------------------------------------------------------------
# Synthetic loaders for the offline smoke test
# --------------------------------------------------------------------------
class _SyntheticDataset(Dataset):
    def __init__(self, n, config):
        self.n = n
        self.config = config
        rng = np.random.default_rng(config.SEED)
        # Cover every cancer class so metrics and the flow exercise all labels.
        self.cells = rng.choice(config.MATEK_CLASSES, size=n)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        cell = str(self.cells[i])
        lab = BiologicalMapper.derived_labels(cell)
        image = torch.randn(3, self.config.IMAGE_SIZE, self.config.IMAGE_SIZE)
        return {
            "image": image,
            "cell_type": torch.tensor(lab["cell_type_idx"], dtype=torch.long),
            "cancer": torch.tensor(lab["cancer_label"], dtype=torch.long),
            "hema_stage": torch.tensor(lab["hema_stage"], dtype=torch.long),
            "bmp": torch.tensor(lab["bmp_label"], dtype=torch.long),
            "severity": torch.tensor(lab["severity"], dtype=torch.long),
            "prognosis": torch.tensor(lab["prognosis"], dtype=torch.long),
            "condition": torch.tensor(lab["condition_vector"], dtype=torch.float32),
            "cancer_confidence": torch.tensor(lab["cancer_confidence"], dtype=torch.float32),
        }


def cmd_smoke(config: Config):
    """Exercise every code path on tiny synthetic tensors; no data/download."""
    print("=" * 60 + "\nSMOKE TEST (synthetic data, no download)\n" + "=" * 60)
    # Never pollute real results: route every artefact to results_smoke/.
    Config.RESULTS_DIR = os.path.join(Config.BASE_DIR, "results_smoke")
    Config.MODEL_DIR = os.path.join(Config.RESULTS_DIR, "models")
    Config.PLOTS_DIR = os.path.join(Config.RESULTS_DIR, "plots")
    Config.METRICS_DIR = os.path.join(Config.RESULTS_DIR, "metrics")
    Config.BENCHMARK_DIR = os.path.join(Config.RESULTS_DIR, "benchmarks")
    config.create_dirs()
    config.PRETRAINED = False
    config.HOMOLOGATE_SOURCES = False
    config.USE_CANCER_CORPUS = False
    config.NUM_EPOCHS = 2
    config.NN_WARMUP_EPOCHS = 1
    config.EARLY_STOP_PATIENCE = 5
    config.IMAGE_SIZE = 64
    config.CINN_NUM_COUPLING = 4
    config.BOOTSTRAP_RESAMPLES = 200

    def mk(n, augment=False, shuffle=False):
        return DataLoader(_SyntheticDataset(n, config), batch_size=8, shuffle=shuffle)

    train_loader, val_loader, test_loader = mk(48, shuffle=True), mk(24), mk(24)

    from src import calibration, stats, inverse, explain, robustness
    from src.baselines import build_baseline, _infer
    from src.models import VARIANTS

    # 1) full model forward + invertibility round-trip
    print("\n[1/6] model forward + inverse round-trip")
    model = CompleteDiagnosticModelV5(config, variant="full")
    batch = next(iter(test_loader))
    out = model(batch["image"], cancer_labels=batch["cancer"])
    x = out["trunk"]
    z, logdet = model.flow.forward(x, batch["cancer"])
    x_hat = model.flow.inverse(z, batch["cancer"])
    recon = (x - x_hat).abs().mean().item()
    assert recon < 1e-3, f"flow not invertible (recon err {recon:.2e})"
    print(f"      reconstruction error = {recon:.2e}  (OK, < 1e-3)")
    samples = model.flow.sample(0, n=5)
    assert samples.shape == (5, config.TRUNK_DIM)
    print(f"      conditional sample shape = {tuple(samples.shape)}  (OK)")

    # 2) a short training run (no leakage: model never sees the label as input)
    print("\n[2/6] full-model training (2 epochs)")
    trainer = TrainerV5(model, config, cancer_class_weights=None)
    trainer.train(train_loader, val_loader)
    metrics, store, ci, cal = trainer.finalize(val_loader, test_loader)
    print(f"      test acc CI = {stats.format_ci(ci['accuracy'])}")
    print(f"      ECE before/after = {cal['ece_before']:.3f}/{cal['ece_after']:.3f}, T={cal['temperature']:.2f}")

    # 3) every ablation variant builds and forwards
    print("\n[3/6] ablation variants forward")
    for v in VARIANTS:
        m = CompleteDiagnosticModelV5(config, variant=v)
        o = m(batch["image"], cancer_labels=batch["cancer"])
        assert o["cancer_logits"].shape == (batch["image"].size(0), config.NUM_CANCER)
        print(f"      {v:10s} -> OK (flow={m.use_flow})")

    # 4) baseline builds, one inference
    print("\n[4/6] baseline build + inference")
    base = build_baseline("resnet18", config)
    preds, labels = _infer(base, test_loader, config.DEVICE)
    print(f"      resnet18 produced {len(preds)} predictions (OK)")

    # 5) explain (Grad-CAM) + robustness (one perturbation)
    print("\n[5/6] Grad-CAM + robustness")
    explain.run_gradcam(model, test_loader, config, n_images=4)
    acc, f1 = robustness.evaluate_under(model, test_loader, config,
                                        robustness._gaussian_noise, 0.1, max_batches=2)
    print(f"      perturbed acc={acc:.3f} macroF1={f1:.3f} (OK)")

    # 6) inverse analysis end-to-end
    print("\n[6/6] inverse analysis")
    inv, cf = inverse.run_inverse_analysis(model, test_loader, config, per_class=20)
    print(f"      invertibility mean recon err={inv['mean_reconstruction_error']:.2e}")

    print("\n" + "=" * 60 + "\nSMOKE TEST PASSED\n" + "=" * 60)


# --------------------------------------------------------------------------
# Data-backed commands
# --------------------------------------------------------------------------
def cmd_train(config):
    bundle = build_dataloaders(config)
    model = CompleteDiagnosticModelV5(config, variant="full")
    trainer = TrainerV5(model, config, cancer_class_weights=_cw_tensor(bundle.class_weights, config))
    trainer.train(bundle.train_loader, bundle.val_loader)
    print(f"\nPrimary eval ({config.PRIMARY_EVAL_SPLIT}):")
    trainer.finalize(bundle.val_loader, bundle.eval_loader)


def cmd_baselines(config, names):
    from src.baselines import run_baselines

    bundle = build_dataloaders(config)
    run_baselines(
        bundle.train_loader, bundle.val_loader, bundle.eval_loader, config,
        class_weights=_cw_tensor(bundle.class_weights, config), names=tuple(names),
    )


def cmd_ablation(config):
    from src.ablation import run_ablation

    bundle = build_dataloaders(config)
    run_ablation(
        bundle.train_loader, bundle.val_loader, bundle.eval_loader, config,
        class_weights=_cw_tensor(bundle.class_weights, config),
    )


def cmd_benchmark(config):
    from src.benchmark import ArchitectureBenchmark

    bundle = build_dataloaders(config)
    ArchitectureBenchmark(config).run_all(bundle.eval_loader)


def cmd_experiment(config, sample_fraction=None, skip_ablation=False):
    """Run full model + baselines + ablation + benchmark on identical data."""
    if sample_fraction is not None:
        config.SAMPLE_FRACTION = sample_fraction
        tag = f"sample{int(sample_fraction * 100)}"
        config.RESULTS_DIR = os.path.join(config.BASE_DIR, f"results_{tag}")
        config.MODEL_DIR = os.path.join(config.RESULTS_DIR, "models")
        config.PLOTS_DIR = os.path.join(config.RESULTS_DIR, "plots")
        config.METRICS_DIR = os.path.join(config.RESULTS_DIR, "metrics")
        config.BENCHMARK_DIR = os.path.join(config.RESULTS_DIR, "benchmarks")
        # Shorter budget for subsample smoke runs; full NUM_EPOCHS for production.
        if sample_fraction <= 0.25:
            config.NUM_EPOCHS = min(config.NUM_EPOCHS, 12)
            config.BOOTSTRAP_RESAMPLES = min(config.BOOTSTRAP_RESAMPLES, 500)
            config.EARLY_STOP_PATIENCE = 5

    config.create_dirs()
    dump_run_config({"command": "experiment", "sample_fraction": config.SAMPLE_FRACTION})

    bundle = build_dataloaders(config)
    run_unified_experiment(
        config, bundle,
        do_train=True,
        do_baselines=True,
        do_ablation=not skip_ablation,
        do_benchmark=True,
    )


def _load_full(config, checkpoint):
    model = CompleteDiagnosticModelV5(config, variant="full")
    if checkpoint and os.path.exists(checkpoint):
        model.load_state_dict(torch.load(checkpoint, map_location=config.DEVICE), strict=False)
    else:
        print(f"[warn] checkpoint {checkpoint} not found; using current weights.")
    return model.to(config.DEVICE)


def cmd_inverse(config, checkpoint):
    from src.inverse import run_inverse_analysis

    bundle = build_dataloaders(config)
    model = _load_full(config, checkpoint)
    run_inverse_analysis(model, bundle.eval_loader, config)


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


# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Inverse AI Diagnoser pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("smoke")
    sub.add_parser("train")
    p_base = sub.add_parser("baselines")
    p_base.add_argument("--models", nargs="+", default=["resnet50", "efficientnet_b0"])
    sub.add_parser("ablation")
    sub.add_parser("benchmark")
    p_exp = sub.add_parser("experiment", help="unified fair comparison (train + baselines + ablation + benchmark)")
    p_exp.add_argument("--sample", type=float, default=None,
                       help="subsample train/val patients (e.g. 0.25); results -> results_sample25/")
    p_exp.add_argument("--skip-ablation", action="store_true", help="skip ablation variants (faster)")
    for name in ("inverse", "explain", "robustness"):
        p = sub.add_parser(name)
        p.add_argument("--checkpoint", default=os.path.join(Config.MODEL_DIR, "best_model.pth"))
    p_ext = sub.add_parser("external")
    p_ext.add_argument("--path", required=True)
    p_ext.add_argument("--checkpoint", default=os.path.join(Config.MODEL_DIR, "best_model.pth"))
    args = parser.parse_args()

    config = Config()
    set_global_seed(config.SEED, config.DETERMINISTIC)
    if args.command != "smoke":
        config.create_dirs()
        dump_run_config({"command": args.command})

    if args.command == "smoke":
        cmd_smoke(config)
    elif args.command == "train":
        cmd_train(config)
    elif args.command == "baselines":
        cmd_baselines(config, args.models)
    elif args.command == "ablation":
        cmd_ablation(config)
    elif args.command == "benchmark":
        cmd_benchmark(config)
    elif args.command == "experiment":
        cmd_experiment(config, sample_fraction=args.sample, skip_ablation=args.skip_ablation)
    elif args.command == "inverse":
        cmd_inverse(config, args.checkpoint)
    elif args.command == "explain":
        cmd_explain(config, args.checkpoint)
    elif args.command == "robustness":
        cmd_robustness(config, args.checkpoint)
    elif args.command == "external":
        cmd_external(config, args.checkpoint, args.path)


if __name__ == "__main__":
    main()
