<div align="center">

# ECHO

**Evaluating Cellular Hematopoiesis Origins**

An evaluation protocol and audit toolkit for single-cell hematology cytomorphology: patient-grouped splits with leakage checks, plus morphology-free controls that quantify when high accuracy is driven by dataset-of-origin rather than cell morphology.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![Research code](https://img.shields.io/badge/status-research%20code-blue)](#disclaimer)

[Quick Start](#quick-start) · [Domain shortcut audit](#domain-shortcut-audit) · [Architecture](#architecture) · [Commands](#commands) · [Documentation](#documentation) · [Citation](#citation)

</div>

---

> **Disclaimer:** ECHO is **research software only**. It is not a medical device and must not be used for clinical diagnosis, triage, or treatment decisions.

When public single-cell corpora are merged into a multi-class task, each class often comes from a different dataset—and therefore a different scanner, stain, specimen type, and background. A patient-grouped split controls donor leakage but **does not** remove this dataset-level confound. ECHO packages both checks together:

1. **Patient-grouped partitioning** with programmatic zero-overlap audits.
2. **Domain-shortcut controls** that train deliberately morphology-free classifiers (color statistics, 8×8 thumbnails, heavy blur) on the *same* split.

On the default three-class benchmark (Healthy / ALL / MDS), a tuned CNN reaches macro-F1 ~0.94, while morphology-free controls reach **0.96–0.99** on the balanced test set—meaning most of the headline accuracy is reachable without seeing cell structure. The repository releases the audit tooling and a full training pipeline (hybrid encoder + isolated CINN) so others can reproduce the finding and run source-matched or leave-one-source-out extensions.

The current codebase supersedes our earlier exploratory [Research Square preprint](https://doi.org/10.21203/rs.3.rs-9626461/v1). See [FIX.md](FIX.md) for the confound analysis and [paper/main.tex](paper/main.tex) for the manuscript (*ECHO: Auditing Leakage and Source Confounding in Hematologic Cell-Morphology Classification*).

---

## Table of contents

- [Features](#features)
- [Domain shortcut audit](#domain-shortcut-audit)
- [Quick start](#quick-start)
- [Architecture](#architecture)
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
| **Domain-shortcut control** | Morphology-free baselines (`color_moments`, `thumbnail`, `blur`) on the same patient-grouped split — quantifies dataset-of-origin confounding |
| **Leakage audits** | Programmatic train/val/test overlap checks; metadata-only shortcut probes; label-independence audit for auxiliary targets |
| **Patient-grouped splits** | Repeated `GroupShuffleSplit` search; zero identifier overlap asserted in code |
| **Hybrid encoder + isolated CINN** | Morphology branch + EfficientNet-B0 fusion; CINN on a detached trunk for invertible / generative analysis (not forward accuracy) |
| **Reproducible runs** | Seeded training, exported configs, metrics CSVs, paper-readiness gates |
| **Ablation suite** | Four variants: `full`, `yolo_cnn`, `cnn_cinn`, `yolo_cinn` |
| **Baselines & fast ML** | Matched-budget CNN baselines + classical ML on image-derived features (leakage-safe) |

---

## Domain shortcut audit

The fastest way to reproduce the paper's central finding — **no GPU and no trained model required**:

```bash
# If you already have Matek-19 locally:
export KAGGLE_API_TOKEN="KGAT_..."   # for C-NMC download
MATEK_DIR="/path/to/matek19" ./run_domain_control.sh
```

This stages Healthy (Matek-19), ALL (C-NMC), and MDS (figshare), runs `python run.py domain-control`, and writes `results_domain_control/domain_control_report.json`. The key field is `best_domain_only_macro_f1`.

| Control | What it sees | Typical balanced-test macro-F1 |
|---------|--------------|-------------------------------|
| **Color moments** | Per-channel mean/std/percentiles | ~0.96 |
| **8×8 thumbnail** | Downsampled color layout | ~0.99 |
| **Grayscale variant** | Same features, color collapsed | ~0.95 |

If these numbers approach or exceed the full model's macro-F1 (~0.87–0.94), the task is largely solvable by acquisition domain. See [MATEK19GUIDE.md](MATEK19GUIDE.md) for collaborator instructions and [PAIRED_EXPERIMENTS_GUIDE.md](PAIRED_EXPERIMENTS_GUIDE.md) for head-to-head model vs. shortcut runs on a GPU.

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

Place a Kaggle API token at `~/.kaggle/kaggle.json` (or export `KAGGLE_API_TOKEN`), then:

```bash
python setup_datasets.py
```

This materializes `data/datasets.json` from `setup_datasets.json`. See [OPEN_SOURCE_DATASETS.md](OPEN_SOURCE_DATASETS.md) for source details.

### 3. Run the domain-shortcut control (recommended first)

```bash
python run.py domain-control --out results_domain_control --eval-splits balanced_test
```

### 4. Train the full pipeline (optional)

```bash
python run.py train
```

Checkpoints, metrics, and plots land in `results_v5/` by default.

### 5. Run a paper-style experiment (optional)

```bash
# Full pipeline: train + baselines + ablation + benchmark (25% patient sample)
python run.py experiment --sample 0.25

# Audit before citing results
python run.py audit-paper-readiness --results-dir results_full50 --suite full50
```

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
  embed["Morphology prior c"] --> flow
  flow --> lat["Latent codes"]
  flow --> inv["Inverse · sampling"]
  img --> dc["Domain-shortcut control"]
  dc --> dom["Color / thumbnail / blur baselines"]
  dom --> audit["Confound magnitude"]
```

**Forward path:** morphology branch + CNN → fusion trunk → discriminative heads.

**Invertible path:** a *detached* copy of the trunk passes through affine coupling layers conditioned on a morphological prior. The flow is trained by conditional NLL and does not alter forward logits (`FLOW_BLEND = 0`).

**Audit path:** morphology-free scikit-learn classifiers on the same split report how much accuracy survives without cellular detail.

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

Stack of affine coupling layers + feature-reversal permutations, conditioned on a morphological prior. Exposes `forward`, `inverse`, `sample`, and `log_prob`. Flow warmup: `NN_WARMUP_EPOCHS = 3`.

### Ablation variants

| Variant | Morph | CNN | Flow |
|---------|:-----:|:---:|:----:|
| `full` | ✓ | ✓ | ✓ |
| `yolo_cnn` | ✓ | ✓ | — |
| `cnn_cinn` | — | ✓ | ✓ |
| `yolo_cinn` | ✓ | — | ✓ |

</details>

---

## Datasets

Default three-class evaluation scope:

| Class | Primary source | Role |
|-------|----------------|------|
| **Healthy** | Matek-19 controls + C-NMC hem | Normal reference |
| **ALL** | C-NMC (`andrewmvd/leukemia-classification`) | Diagnosis-labeled lymphoid malignancy |
| **MDS** | MDS bone-marrow set (figshare) / bone-marrow Kaggle | Dysplastic morphology |

Additional registered sources (Matek-19 cell types, bone marrow, controlled-access tables):

| Source | Registry / slug | Notes |
|--------|-----------------|-------|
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

### Audit & confound quantification

| Command | Description |
|---------|-------------|
| `domain-control` | Morphology-free baselines (color / thumbnail / blur) on the same split |
| `shortcut-audit` | Metadata-only shortcut probe (source, path, target-derived features) |
| `audit-paper-readiness` | Strict gate for paper-ready result directories |
| `evaluation-report` | Aggregate metrics, frequency, ablation, and reasoning plots |

### Core training

| Command | Description |
|---------|-------------|
| `train` | Train the full ECHO diagnostic pipeline |
| `baselines` | ResNet-50 / EfficientNet-B0 under matched budget |
| `ablation` | Train and compare all four architecture variants |
| `benchmark` | Params, latency, and FLOPs summary |
| `experiment` | End-to-end train + baselines + ablation + benchmark |

Training flags for source-robustness experiments (see [PAIRED_EXPERIMENTS_GUIDE.md](PAIRED_EXPERIMENTS_GUIDE.md)):

```bash
python run.py train --out results_model_gray --grayscale-input
python run.py train --out results_model_stain --stain-robust-augment
```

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

### Shell helpers

| Script | Purpose |
|--------|---------|
| [`run_domain_control.sh`](run_domain_control.sh) | Stage data + run domain-control (no GPU) |
| [`run_paired_experiments.sh`](run_paired_experiments.sh) | Paired model vs. shortcut + grayscale ablation (GPU) |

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

results_domain_control/
└── domain_control_report.json   # morphology-free baseline scores + interpretation
```

After any run, inspect `dataset_stats.json` for per-split class counts, label provenance, and source composition by class.

---

## Project structure

```
ECHO/
├── run.py                      # CLI entry point
├── run_domain_control.sh       # One-shot domain-shortcut audit (no GPU)
├── run_paired_experiments.sh   # Paired model vs. shortcut experiments
├── setup_datasets.py           # Dataset download & manifest builder
├── setup_datasets.json         # Dataset registry template
├── requirements.txt
├── paper/                      # Manuscript (LaTeX + figures)
├── src/
│   ├── config.py               # Hyperparameters & paths
│   ├── models.py               # Morph branch, CNN, CINN, full model
│   ├── fusion.py               # Cross-attn, soft tree, prototype
│   ├── data.py                 # Loaders, splits, balanced eval
│   ├── labels.py               # Cell-type → weak targets, condition vector
│   ├── domain_control.py       # Morphology-free confound baselines
│   ├── leakage_audit.py        # Label-independence & overlap audits
│   ├── train.py                # Training loop & metric export
│   ├── baselines.py            # CNN comparators
│   ├── ablation.py             # Variant training + McNemar
│   ├── calibration.py          # ECE, temperature scaling
│   ├── stats.py                # Bootstrap CI, Wilson, McNemar
│   ├── inverse.py              # Round-trip, sampling, counterfactuals
│   ├── explain.py              # Grad-CAM
│   ├── robustness.py           # Degradation suite
│   ├── fast_ml.py              # Leakage-safe classical ML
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
| **Morphology** (Matek, bone marrow, MDS) | Mapped subtypes | Weak auxiliary / morphology scope |

The 25-dim `condition_vector` is a synthetic morphology prior used **only** by the generative flow and is **never** fed to the cancer classifier.

Key methodology properties:

- Patient-level splits instead of row-level shuffle; zero-overlap audits in code
- Condition vector isolated from the classifier; auxiliary losses masked on diagnosis rows
- Fast ML rejects target-derived metadata features
- Domain-shortcut control quantifies dataset-of-origin confounding on the same split
- `shortcut-audit` probes source/path metadata shortcuts separately

See [METHODOLOGY.md](METHODOLOGY.md) for the full protocol and [FIX.md](FIX.md) for the confound tier plan.

---

## Documentation

| Document | Contents |
|----------|----------|
| [FIX.md](FIX.md) | Dataset confound analysis, tiered remediation plan, measured results |
| [MATEK19GUIDE.md](MATEK19GUIDE.md) | Collaborator guide for the domain-shortcut control |
| [PAIRED_EXPERIMENTS_GUIDE.md](PAIRED_EXPERIMENTS_GUIDE.md) | Paired model vs. shortcut + grayscale experiments |
| [METHODOLOGY.md](METHODOLOGY.md) | Study design, splits, leakage control, training |
| [DATA_NORMALIZATION.md](DATA_NORMALIZATION.md) | Canonical row schema & homologation |
| [OPEN_SOURCE_DATASETS.md](OPEN_SOURCE_DATASETS.md) | Public dataset notes |
| [COLAB_RUNBOOK.md](COLAB_RUNBOOK.md) | Colab execution guide |
| [paper/main.tex](paper/main.tex) | Manuscript source |

---

## Limitations

- **Source confounded with class:** Healthy, ALL, and MDS draw from largely distinct datasets; morphology-free controls reach macro-F1 0.96–0.99 on the balanced test set, so headline CNN accuracy is largely explainable by acquisition domain.
- Weak, morphology-derived labels for most cancer classes; only C-NMC carries direct diagnosis labels for Healthy / ALL.
- Single-cell images—not patient-level diagnoses from a full smear review.
- Homologation is linear RGB alignment, not full stain normalization; grayscale controls show the shortcut is not color alone (~0.95 macro-F1).
- No external multi-site validation in the default public-data configuration.

A morphology-specific claim on assembled public data requires **source-matched or leave-one-source-out evaluation**. Run `python run.py domain-control` and `python run.py shortcut-audit` to quantify shortcut risk on your result directory.

---

## Citation

If you use this code or build on the ECHO evaluation protocol, please cite:

```bibtex
@article{Bui2026ECHO,
  author  = {Quang Bui and Adit Rajaram and Saharsh Ambati and Gokul Hari},
  title   = {{ECHO}: Auditing Leakage and Source Confounding in Hematologic Cell-Morphology Classification},
  journal = {Synthica Research Group},
  year    = {2026},
  note    = {Manuscript in preparation}
}
```

Prior exploratory work (superseded):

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
