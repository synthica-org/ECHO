# Inverse AI Diagnoser

Single-cell hematology imaging pipeline: YOLO-style morphology branch, EfficientNet-B0,
fusion stack (cross-attention, soft decision tree, prototype head), and a conditional
invertible flow for forward classification and backward sampling.

Research code only — not a clinical device.

## Labels

Public datasets ship **cell type** annotations. Cancer, severity, prognosis, and bone-marrow
process targets are **deterministic maps from cell type** in `src/labels.py` (WHO-informed
morphology priors). They are not confirmed diagnoses.

The 25-dim `condition_vector` in `labels.py` is a synthetic morphology prior used **only**
by the generative flow. It is never fed to the cancer classifier (that was the old leakage bug).

Direct diagnosis labels exist for **ALL** and **Healthy** via the C-NMC corpus; other cancer
classes come from Matek/bone-marrow morphology mapping. See `dataset_stats.json` after any run
for per-split class counts.

## Architecture

```mermaid
flowchart TD
  img["Cell image"] --> morph["MorphBranch (conv stack)"]
  img --> cnn["EfficientNet-B0"]
  morph --> fusion["FusionStack"]
  cnn --> fusion
  fusion --> heads["cancer / severity / prognosis"]
  embed["Label embedding"] --> flow["ConditionalFlow"]
  fusion --> flow
  flow --> bayes["log p(x|y)"]
  flow --> gen["inverse sampling"]
```

### Morph branch (`MorphBranch` in `models.py`)

Small conv stack → cell type, hema stage, BMP, 256-d features. Not a YOLO detector — just a lightweight morphology encoder.

### CNN branch (`models.py`)

EfficientNet-B0 (ImageNet weights, lower layers frozen) → 512-d projection + supervised
cancer head (`cnn_cancer`).

### Fusion stack (`fusion.py`)

1. **BranchAttn** — each branch attends to the other; residual update.
2. **Concat → Linear → BatchNorm → SiLU → Dropout → SE block → BatchNorm** = shared trunk.
3. Three heads on the trunk:
   - **Logistic** (`nn.Linear`) — primary discriminative path.
   - **SoftDecisionTree** — 4 split nodes, 8 leaves; sigmoid gates route softly to leaf logits.
   - **PrototypeHead** — learned class centroids; logits = negative L2 distance (manual expand/subtract for MPS; `torch.cdist` backward breaks on Apple GPU).
4. **Ensemble** — softmax blend of learnable weights default `[0.5, 0.25, 0.25]`.

Reported cancer logits: logistic trunk, optionally mixed with ensemble (`FUSION_BLEND=0.25`)
and flow Bayes term (`FLOW_BLEND=0.0` default). See `DiagnosticModel.forward`.

### Conditional flow (`models.py`)

Stack of affine coupling layers + feature-reversal permutations, conditioned on a learned
disease-label embedding. Trained with negative log-likelihood (`FLOW_NLL_WEIGHT`). Exposes
`forward`, `inverse`, `sample`, `log_prob`, and a Bayes classifier over classes.

Flow training starts after `NN_WARMUP_EPOCHS` (3); variants without a flow save checkpoints from
epoch 1.

### Ablation variants

| `variant`   | Morph | CNN | Flow |
|-------------|------|-----|------|
| `full`      | ✓    | ✓   | ✓    |
| `yolo_cnn`  | ✓    | ✓   | —    |
| `cnn_cinn`  | —    | ✓   | ✓    |
| `yolo_cinn` | ✓    | —   | ✓    |

## Data pipeline

1. **Normalize** — optional manifest-driven exports keep datasets separate on disk while
   converting them to the same canonical row schema (`DATA_NORMALIZATION.md`).
2. **Load** — Matek-19 + optional PBC + optional bone marrow + optional C-NMC corpus.
3. **Merge** — corpus rows keep direct ALL/Healthy labels; morphology rows fill missing classes.
4. **Split** — `GroupShuffleSplit` on `patient_id` (70/15/15 train/val/test); hard assert no
   patient overlap. C-NMC patient ids from `UID_<pid>_…_(all|hem)` via `CNMC_PATIENT_REGEX`.
5. **Subsample** — optional `SAMPLE_FRACTION` (e.g. 0.25) on train/val patients only; test fixed.
6. **Homologate** — per-source RGB mean/std on train split → linear map to pooled reference
   (`homologate.py`), then ImageNet normalize in `CellDataset`.
7. **Balanced eval** — downsample test to min-class count per cancer label for macro-F1 reporting
   (`PRIMARY_EVAL_SPLIT=balanced_test`).

Class weights: inverse frequency on train, capped at `CLASS_WEIGHT_CAP`. Train loader uses
`WeightedRandomSampler` when `USE_WEIGHTED_SAMPLER=True`.

## Training

Shared budget for full model and baselines: AdamW, OneCycleLR, focal loss + label smoothing,
same epochs, early stop on val macro-F1, grad clip 2.0.

Multi-task loss weights in `config.py` (`CANCER_WEIGHT`, `CNN_CANCER_WEIGHT`, `FUSION_LOSS_WEIGHT`,
`FLOW_NLL_WEIGHT`, etc.). Baselines (`baselines.py`) are single-network ResNet/EfficientNet
classifiers with the same sampler, weights, and eval split.

`python run.py experiment --sample 0.25` runs full model + baselines + ablation + benchmark on
identical loaders and writes `comparison.csv` under `results_sample25/`.

## Evaluation & outputs

Primary metrics: accuracy, macro-F1, balanced accuracy with bootstrap CIs (`stats.py`), Wilson
intervals per class, temperature scaling + ECE (`calibration.py`), McNemar for ablation
significance.

| Command | Output dir | Notes |
|---------|------------|-------|
| `train` | `results_v5/` | full model |
| `baselines` | `results_v5/metrics/baseline_comparison.csv` | |
| `ablation` | `ablation_metrics.csv`, `ablation_significance.csv` | |
| `inverse` | `inverse_summary.json`, t-SNE plot | needs flow checkpoint |
| `explain` | `gradcam_overlays.png` | optional SHAP |
| `robustness` | blur/noise/jpeg/mag curves | |
| `benchmark` | `benchmarks/architecture_summary.png` | latency/FLOPs only |
| `smoke` | `results_smoke/` | synthetic tensors, no download |
| `experiment --sample 0.25` | `results_sample25/` | full pipeline comparison |

## Datasets

| Source | Kaggle slug | Role |
|--------|-------------|------|
| Matek-19 | `inhvnnhn/matek-19-dataset` | 15 cell types |
| Bone marrow | `andrewmvd/bone-marrow-cell-classification` | extra morphology |
| C-NMC | `andrewmvd/leukemia-classification` | direct ALL / Healthy |

```bash
python setup_datasets.py   # needs ~/.kaggle/kaggle.json
```

## Install & run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py smoke
python run.py train
```

On macOS, dataloaders use `num_workers=0` to avoid shared-memory issues.

## Module map

| File | Role |
|------|------|
| `config.py` | hyperparameters, paths, device |
| `labels.py` | cell-type → weak targets, condition vector |
| `data.py` | loaders, patient split, balanced eval |
| `homologate.py` | stain RGB alignment |
| `cancer_corpus.py` | C-NMC direct labels |
| `fusion.py` | cross-attn, SE, soft tree, prototype |
| `models.py` | YOLO, CNN, flow, full model |
| `train.py` | training loop, metrics export |
| `baselines.py` | ResNet / EfficientNet comparators |
| `ablation.py` | variant training + McNemar |
| `experiment.py` | unified train/baseline/ablation/benchmark |
| `calibration.py` | ECE, temperature scaling |
| `stats.py` | bootstrap CI, Wilson, McNemar |
| `inverse.py` | round-trip check, sampling, counterfactuals |
| `explain.py` | Grad-CAM, optional SHAP |
| `robustness.py` | degradation suite |
| `external_val.py` | checkpoint on external folder |
| `benchmark.py` | params / latency / FLOPs |

## Methodology fixes (vs old monolithic `model.py`)

- Removed label leakage (condition vector no longer in classifier).
- Patient-level splits instead of row-level shuffle.
- Balanced 7-class eval export; absent classes reported in stats.
- CNN cancer head actually trained; baselines get equal budget.
- Real invertible flow with inverse/sampling.
- No per-logit z-score before softmax; calibration via temperature scaling.

Manuscript edits: `CLAIMS_TO_FIX.md`. Old results backup note: `RESULTS_BACKUP.md`.

## Limitations

Weak labels, single-cell not patient-level, no WBC/biomarker metadata in these datasets,
homologation is linear RGB not full stain normalization. External eval on cell-type-only data
measures morphology transfer, not diagnostic transfer.
