"""Inverse AI Diagnoser - modular research pipeline.

Submodules:
    config       reproducibility, label spaces, optimisation budget
    labels       weak-label provenance and morphology priors
    data         dataset loading, patient-level splitting, transparency stats
    models       YOLO branch, CNN branch, invertible conditional flow
    losses       focal / label-smoothing classification loss
    calibration  ECE and temperature scaling
    stats        confidence intervals and significance tests
    train        joint multi-task trainer with honest evaluation
    baselines    fairly-tuned ResNet / EfficientNet comparators
    ablation     component ablation with significance testing
    inverse      backward sampling and counterfactual analysis
    explain      Grad-CAM / SHAP attribution
    robustness   image-degradation stress tests
    external_val independent-dataset evaluation harness
    benchmark    speed / parameter / FLOP comparison
"""

__all__ = [
    "config",
    "labels",
    "data",
    "models",
    "losses",
    "calibration",
    "stats",
    "train",
    "baselines",
    "ablation",
    "inverse",
    "explain",
    "robustness",
    "external_val",
    "benchmark",
]
