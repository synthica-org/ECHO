<div align="center">

# ECHO

**Evaluating Cellular Hematopoiesis Origins**

A research pipeline for class-conditional modeling of single-cell hematology morphology using a hybrid convolutional encoder and conditional invertible neural network (CINN).

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![Research code](https://img.shields.io/badge/status-research%20code-blue)](#disclaimer)

[Quick Start](#quick-start) · [Architecture](#architecture) · [Datasets](#datasets) · [Commands](#commands) · [Documentation](#documentation) · [Citation](#citation)

</div>

---

> **Disclaimer:** ECHO is **research software only**. It is not a medical device and must not be used for clinical diagnosis, triage, or treatment decisions.

ECHO couples a lightweight morphology branch and EfficientNet-B0 encoder with a **CINN that is architecturally isolated from the forward classifier**. The invertible core provides class-conditional density modeling, exact inverse maps, and backward sampling—not a boost to headline classification accuracy.

The current codebase supersedes our earlier exploratory [Research Square preprint](https://doi.org/10.21203/rs.3.rs-9626461/v1) with patient-grouped splits, leakage audits, narrowed evaluation scope, and conservative reporting.

---

## Table of contents

- [Features](#features)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Datasets](#datasets)
- [Commands](#commands)
- [Evaluation & outputs](#evaluation--outputs)
- [Project structure](#project-structure)
- [Labels & leakage control](#labels--leakage-control)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [Citation](#citation)
- [Authors](#authors)

---

## Features

| | |
|---|---|
| **Hybrid encoder** | Morphology conv branch + EfficientNet-B0 fusion stack (cross-attention, soft decision tree, prototype head) |
| **Isolated CINN** | Detached trunk, zero flow blend into classifier; invertibility for sampling & counterfactual analysis |
| **Patient-grouped splits** | Repeated `GroupShuffleSplit` search; programmatic overlap audits |
| **Leakage guards** | Condition vector excluded from classifier; fast-ML rejects target-derived metadata; shortcut audit |
| **Reproducible runs** | Seeded training, exported configs, metrics CSVs, and paper-readiness audits |
| **Ablation suite** | Four variants: `full`, `yolo_cnn`, `cnn_cinn`, `yolo_cinn` |
| **Baselines & fast ML** | Matched-budget CNN baselines + classical ML on image-derived features |

---

## Architecture

```mermaid
flowchart TD
  img["Single-cell image"] --> pre["Preprocess · augment"]
  pre --> morph["Morphology branch"]
  pre --> cnn["EfficientNet-B0"]
  morph --> trunk["256-d fusion trunk"]
  cnn --> trunk
  trunk --> cls["Subtype classifier"]
  cls --> out["Forward probabilities"]
  trunk -. detach .-> flow["Conditional CINN"]
  embed["Label embedding"] --> flow
  flow --> lat["Latent codes"]
  flow --> inv["Inverse · sampling"]
```

**Forward path:** morphology branch + CNN → fusion trunk → discriminative heads.

**Invertible path:** a *detached* copy of the trunk passes through affine coupling layers conditioned on a learned subtype embedding. The flow is trained by conditional NLL and does not alter forward logits (`FLOW_BLEND = 0`).

<details>
<summary><strong>Component details</strong></summary>

### Morphology branch (`MorphBranch`)

Compact conv stack → cell-type read-outs, auxiliary BMP/hema cues, and a 256-d branch embedding. Not an object detector—inputs are pre-cropped single cells.

### CNN branch

EfficientNet-B0 (ImageNet init, lower layers frozen) → 512-d projection fused into the shared trunk.

### Fusion stack (`fusion.py`)

1. **BranchAttn** — cross-branch attention with residual update  
2. **Trunk** — concat → linear → BN → SiLU → dropout → SE → BN  
3. **Heads** — logistic, soft decision tree (4 splits / 8 leaves), prototype (L2-to-centroid logits)  
4. **Ensemble** — learnable softmax blend (default `[0.5, 0.25, 0.25]`)

### Conditional flow (`models.py`)

Stack of affine coupling layers + feature-reversal permutations, conditioned on a learned disease-label embedding. Exposes `forward`, `inverse`, `sample`, and `log_prob`. Flow warmup: `NN_WARMUP_EPOCHS = 3`.

### Ablation variants

| Variant | Morph | CNN | Flow |
|---------|:-----:|:---:|:----:|
| `full` | ✓ | ✓ | ✓ |
| `yolo_cnn` | ✓ | ✓ | — |
| `cnn_cinn` | — | ✓ | ✓ |
| `yolo_cinn` | ✓ | — | ✓ |

</details>

---

## Quick start

### 1. Install

```bash
git clone https://github.com/synthica-org/ECHO.git
cd ECHO

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> On macOS, dataloaders default to `num_workers=0` to avoid shared-memory issues.

### 2. Download datasets

Place a Kaggle API token at `~/.kaggle/kaggle.json`, then:

```bash
python setup_datasets.py
```

This materializes `data/datasets.json` from `setup_datasets.json`. See [OPEN_SOURCE_DATASETS.md](OPEN_SOURCE_DATASETS.md) for source details.

### 3. Train

```bash
python run.py train
```

Checkpoints, metrics, and plots land in `results_v5/` by default.

### 4. Run a paper-style experiment (optional)

```bash
# Full pipeline: train + baselines + ablation + benchmark (25% patient sample)
python run.py experiment --sample 0.25

# Audit before citing results
python run.py audit-paper-readiness --results-dir results_full50 --suite full50
```

---

## Datasets

| Source | Kaggle slug | Role |
|--------|-------------|------|
| **Matek-19** | [`inhvnnhn/matek-19-dataset`](https://www.kaggle.com/datasets/inhvnnhn/matek-19-dataset) | 15 cell-type morphology classes |
| **Bone marrow** | [`andrewmvd/bone-marrow-cell-classification`](https://www.kaggle.com/datasets/andrewmvd/bone-marrow-cell-classification) | Dysplastic / erythroid morphology |
| **C-NMC** | [`andrewmvd/leukemia-classification`](https://www.kaggle.com/datasets/andrewmvd/leukemia-classification) | Direct **ALL / Healthy** diagnosis labels |

**Pipeline stages:** normalize → load → merge → patient split → optional subsample → stain homologation → balanced eval export.

Register a custom dataset:

```bash
python setup_datasets.py --skip-defaults \
  --extra-name my_dataset \
  --extra-path data/my_dataset \
  --extra-type generic_image_tree
```

Controlled-access cohorts (metadata-table loader) are supported—see [DATA_NORMALIZATION.md](DATA_NORMALIZATION.md) and `run.py validate-controlled-dataset`.

---

## Commands

All entry points run through `run.py`:

```bash
python run.py <command> [options]
```

### Core training

| Command | Description |
|---------|-------------|
| `train` | Train the full ECHO diagnostic pipeline |
| `baselines` | ResNet-50 / EfficientNet-B0 under matched budget |
| `ablation` | Train and compare all four architecture variants |
| `benchmark` | Params, latency, and FLOPs summary |
| `experiment` | End-to-end train + baselines + ablation + benchmark |

### Fast & lightweight paths

| Command | Description |
|---------|-------------|
| `fast-train` | Classical ML on image-derived features (leakage-safe) |
| `speed-test` | Bounded real-data epoch timing profile |
| `deep10-suite` | Full 10-epoch neural + fast-ML benchmark |
| `full50-suite` | Uncapped 50-epoch all-model training suite |
| `training-preflight` | Hardware feasibility check before long runs |

### Analysis & paper artifacts

| Command | Description |
|---------|-------------|
| `inverse` | Round-trip error, t-SNE, conditional sampling |
| `explain` | Grad-CAM overlays (optional SHAP) |
| `robustness` | Blur / noise / JPEG / magnification curves |
| `shortcut-audit` | Metadata-only shortcut probe |
| `audit-paper-readiness` | Strict gate for paper-ready result dirs |
| `paper-c1-seven-class` … `paper-c7-gradcam` | Checkpoint-based paper experiments |
| `paper-c3-seeds` | Multi-seed aggregation |

<details>
<summary><strong>Example: paper experiments from a checkpoint</strong></summary>

```bash
CKPT=results_v5/models/best_model.pth

python run.py paper-c2-ablation  --checkpoint "$CKPT" --out results_c2
python run.py paper-c4-calibration --checkpoint "$CKPT" --out results_c4
python run.py paper-c5-latent     --checkpoint "$CKPT" --out results_c5
python run.py paper-c7-gradcam    --checkpoint "$CKPT" --out results_c7
```

Multi-seed training:

```bash
for seed in 42 43 44 45 46; do
  python run.py paper-c3-train-seed --seed "$seed" --out "results_seed${seed}" --epochs 40
done
python run.py paper-c3-seeds --out results_c3
```

</details>

---

## Evaluation & outputs

**Primary metrics:** accuracy, macro-F1, balanced accuracy with bootstrap CIs (`stats.py`), Wilson intervals per class, temperature scaling + ECE (`calibration.py`), McNemar for ablation significance.

Default results layout:

```
results_v5/
├── models/          # checkpoints
├── metrics/         # CSV / JSON metrics
├── plots/           # confusion matrices, curves
└── benchmarks/      # architecture summaries
```

After any run, inspect `dataset_stats.json` for per-split class counts and label provenance.

---

## Project structure

```
ECHO/
├── run.py                 # CLI entry point
├── setup_datasets.py      # Dataset download & manifest builder
├── setup_datasets.json    # Dataset registry template
├── requirements.txt
├── paper/                 # Manuscript (LaTeX + figures)
├── src/
│   ├── config.py          # Hyperparameters & paths
│   ├── models.py          # Morph branch, CNN, CINN, full model
│   ├── fusion.py          # Cross-attn, soft tree, prototype
│   ├── data.py            # Loaders, splits, balanced eval
│   ├── labels.py          # Cell-type → weak targets, condition vector
│   ├── train.py           # Training loop & metric export
│   ├── baselines.py       # CNN comparators
│   ├── ablation.py        # Variant training + McNemar
│   ├── calibration.py     # ECE, temperature scaling
│   ├── stats.py           # Bootstrap CI, Wilson, McNemar
│   ├── inverse.py         # Round-trip, sampling, counterfactuals
│   ├── explain.py         # Grad-CAM
│   ├── robustness.py      # Degradation suite
│   ├── fast_ml.py         # Leakage-safe classical ML
│   └── paper_experiments.py
└── tests/
    └── test_regressions.py
```

---

## Labels & leakage control

Public datasets ship **cell-type** annotations. Cancer, severity, prognosis, and bone-marrow-process targets are **deterministic maps from cell type** in `src/labels.py` (WHO-informed morphology priors)—they are **not** confirmed diagnoses.

| Label source | Classes | Use |
|--------------|---------|-----|
| **Diagnosis** (C-NMC) | Healthy, ALL | Primary clinical metrics |
| **Morphology** (Matek, bone marrow) | Mapped subtypes | Weak auxiliary / morphology scope |

The 25-dim `condition_vector` is a synthetic morphology prior used **only** by the generative flow and is **never** fed to the cancer classifier.

Key methodology fixes (vs. the original monolithic prototype):

- Removed label leakage (condition vector isolated from classifier)
- Patient-level splits instead of row-level shuffle
- Masked proxy labels on diagnosis rows in auxiliary losses
- Fast ML rejects target-derived metadata features
- Real invertible flow with inverse / sampling
- Temperature scaling instead of per-logit z-score hacks

See [METHODOLOGY.md](METHODOLOGY.md) for the full protocol.

---

## Documentation

| Document | Contents |
|----------|----------|
| [METHODOLOGY.md](METHODOLOGY.md) | Study design, splits, leakage control, training |
| [DATA_NORMALIZATION.md](DATA_NORMALIZATION.md) | Canonical row schema & homologation |
| [OPEN_SOURCE_DATASETS.md](OPEN_SOURCE_DATASETS.md) | Public dataset notes |
| [COLAB_RUNBOOK.md](COLAB_RUNBOOK.md) | Colab execution guide |
| [paper/main.tex](paper/main.tex) | Manuscript source |

---

## Limitations

- Weak, morphology-derived labels for most cancer classes; only C-NMC carries direct diagnosis labels for Healthy / ALL.
- Single-cell images—not patient-level diagnoses from a full smear review.
- Class may be confounded with dataset of origin (scanner, stain, specimen type).
- Homologation is linear RGB alignment, not full stain normalization.
- No external multi-site validation in the default public-data configuration.

Run `python run.py shortcut-audit` to quantify source/path shortcut risk on your result directory.

---

## Citation

If you use this code or build on the ECHO framework, please cite:

```bibtex
@article{Bui2026ECHO,
  author  = {Quang Bui and Adit Rajaram and Saharsh Ambati and Gokul Hari},
  title   = {{ECHO}: A Conditional Invertible Framework for Class-Conditional Latent Modeling of Hematologic Cell Morphology},
  journal = {Synthica Research Group},
  year    = {2026},
  note    = {Manuscript in preparation}
}
```

Prior exploratory work:

```bibtex
@article{Bui2026preprint,
  author  = {Quang Bui and Adit Rajaram and Saharsh Ambati and Gokul Hari},
  title   = {Predicting Hematologic Malignancies Cancer With an Inverse {AI} Diagnoser},
  journal = {Research Square},
  year    = {2026},
  doi     = {10.21203/rs.3.rs-9626461/v1},
  note    = {Preprint, superseded by ECHO}
}
```

---

## Authors

**Synthica Research Group**

| | |
|---|---|
| Quang Bui | Dataset normalization, evaluation protocol, manuscript |
| Adit Rajaram | Experimental design, CINN implementation, statistics |
| Saharsh Ambati | Encoder & morphology-branch architecture |
| Gokul Hari | Morphological analysis & documentation |

---

<div align="center">

**Research code · Not for clinical use**

</div>
