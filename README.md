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

Diagnosis-only rows use proxy cell types only to satisfy the canonical row schema; those proxy
targets are masked out of auxiliary morphology losses during training.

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
4. **Split** — repeated `GroupShuffleSplit` search on `patient_id` (70/15/15 train/val/test);
   the selected split keeps patient separation and best preserves class distribution. C-NMC
   patient ids from `UID_<pid>_…_(all|hem)` via `CNMC_PATIENT_REGEX`.
5. **Subsample** — optional `SAMPLE_FRACTION` (e.g. 0.25) on train/val patients only; test fixed.
6. **Homologate** — per-source RGB mean/std on train split → linear map to pooled reference
   (`homologate.py`), then ImageNet normalize in `CellDataset`.
7. **Balanced eval** — downsample test to min-class count per cancer label for macro-F1 reporting
   (`PRIMARY_EVAL_SPLIT=balanced_test`).
8. **Fast ML normalization** — `fast-train` fits a scikit-learn normalizer on train only,
   transforms val/eval without refitting, and defaults to image-derived features to avoid
   target-derived metadata leakage.

Class weights: effective-number weights on train, capped at `CLASS_WEIGHT_CAP`. Train loader
uses `WeightedRandomSampler` when `USE_WEIGHTED_SAMPLER=True`, and cancer losses use per-row
`cancer_confidence`.

## Training

Shared budget for full model and baselines: AdamW, OneCycleLR, focal loss + label smoothing,
same epochs, early stop on val macro-F1, grad clip 2.0.

Multi-task loss weights in `config.py` (`CANCER_WEIGHT`, `CNN_CANCER_WEIGHT`, `FUSION_LOSS_WEIGHT`,
`FLOW_NLL_WEIGHT`, etc.). Baselines (`baselines.py`) are single-network ResNet/EfficientNet
classifiers with the same sampler, weights, and eval split.

`python run.py experiment --sample 0.25` runs full model + baselines + ablation + benchmark on
identical loaders and writes `comparison.csv` under `results_sample25/`.

For a much faster classical ML route:

```bash
python run.py fast-train
```

This trains Decision Tree, Random Forest, Extra Trees, HistGradientBoosting,
Logistic Regression, Linear SVM, and optional XGBoost when installed. Fast training only
accepts image-derived features; target-derived morphology/source metadata is rejected by
the leakage guard. It writes
`fast_model_comparison.csv`, `fast_model_metrics.json`, `fast_normalization_report.json`,
`fast_best_model.joblib`, and `fast_normalizer.joblib`. Use `--max-train 0 --max-eval 0`
to disable the default stratified speed caps.

To quantify whether forbidden metadata could explain accuracy without image signal, run:

```bash
python run.py shortcut-audit --out results_shortcut_audit
```

This trains metadata-only leakage probes on the train split and evaluates held-out splits.
High source/path probe performance is reported as shortcut risk, not usable model accuracy.
The paper-readiness audit requires this report to pass for the target results directory.

For real-data neural timing:

```bash
python run.py speed-test --epochs 1
python run.py speed-test --epochs 10 --max-train-batches 2 --max-val-batches 1
```

`speed-test` writes `results_speedtest/metrics/training_speed.json`. On the local CPU-only
Mac test environment, the bounded 1-epoch profile (`yolo_cnn`, 96px, 18 train batches,
8 val batches) completed in 102.7s. The tiny 10-epoch stability profile stopped at epoch 9
via early stopping and reported a last-vs-first speed ratio of 0.94x.

For a full 10-epoch benchmark, do not cap batches or sample the split:

```bash
python run.py deep10-suite
```

`deep10-suite` defaults to full train/validation splits, uncapped neural batches,
uncapped fast-ML rows, pretrained backbones, and 224px images. It writes a unified
`results_deep10/metrics/deep10_summary.csv` with neural, fast-ML, and throughput rows.
Use `--quick-smoke` only for code-path validation; capped smoke runs are not accuracy
claims and should not be compared against fully trained models.

For the cohesive 50-epoch all-model run:

```bash
python run.py training-preflight \
  --out results_preflight \
  --variant full \
  --image-size 224 \
  --batch-size 32 \
  --probe-batches 4

python run.py full50-suite
```

`full50-suite` trains the full diagnostic pipeline, all diagnostic ablations, all
ResNet/EfficientNet baselines, and all enabled fast classical classifiers from one shared
normalized train/val/eval split. It forces uncapped train/validation batches, uncapped
fast-ML rows, no patient sampling, train-only normalizers, class-balanced weighting, and
50 completed neural epochs by setting early-stop and overfit-stop patience beyond the
epoch count while still recording overfitting metrics. Outputs are written to
`results_full50/`, with `metrics/full50_summary.csv` as the top-level comparison.
The primary `balanced_test` evaluation is patient/group-balanced by default: each present
class contributes the same number of held-out patients or fallback groups, capped to one
image per selected patient/group unless changed in `Config`.
For clinical-claim checks, the same suite commands can use
`--eval-split diagnosis_balanced_test`, which evaluates only direct-diagnosis rows. With the
currently available public/local data this direct split covers Healthy and ALL only; all-class
clinical claims require populating the trusted controlled cohort.
`training-preflight` times real forward/backward optimizer steps on the current hardware
and estimates full-epoch duration. Treat a failing preflight as evidence that the machine is
not suitable for final full50 training, even if smoke tests run quickly.

Before using results in the paper, run:

```bash
python run.py audit-paper-readiness --results-dir results_full50 --suite full50
```

The report is intentionally strict: it fails if direct-diagnosis support is missing, if the
full all-model suite has not run equally, if leakage checks are nonzero, or if required plots
are absent.

Reviewer-requested no-retraining experiments can be run against a saved full checkpoint:

```bash
python run.py paper-c1-seven-class \
  --checkpoint results_v5/models/best_model.pth \
  --out results_c1

python run.py paper-c2-ablation \
  --checkpoint results_v5/models/best_model.pth \
  --out results_c2

python run.py paper-c4-calibration \
  --checkpoint results_v5/models/best_model.pth \
  --out results_c4

python run.py paper-c5-latent \
  --checkpoint results_v5/models/best_model.pth \
  --out results_c5

python run.py paper-c6-robustness \
  --checkpoint results_v5/models/best_model.pth \
  --out results_c6

python run.py paper-c7-gradcam \
  --checkpoint results_v5/models/best_model.pth \
  --out results_c7
```

`paper-c1-seven-class` exports `results_c1/metrics/per_class_metrics_7class.csv`,
`results_c1/metrics/probability_outputs_7class.csv`,
`results_c1/plots/confusion_matrix_7class.png`, and
`results_c1/plots/per_class_f1_bar.png`. `paper-c2-ablation` exports
`results_c2/metrics/ablation_table.csv`,
`results_c2/benchmarks/ablation_summary.png`, and
`results_c2/benchmarks/ablation_confusion_matrices.png`. `paper-c4-calibration`
exports `results_c4/metrics/calibration_summary.csv` and
`results_c4/plots/reliability_before_after.png`, plus the validation/eval logits used
to fit and apply the temperature scaler. Both commands require a real checkpoint by
default; `--allow-random-init` exists only for smoke testing.

For multi-seed rigor, train the full pipeline once per seed into `results_seed42/`
through `results_seed46/`, then aggregate the completed runs:

```bash
for seed in 42 43 44 45 46; do
  python run.py paper-c3-train-seed \
    --seed "$seed" \
    --out "results_seed${seed}" \
    --epochs 40
done

python run.py paper-c3-seeds --out results_c3
```

Each seed run uses the full model trainer and writes `models/best_model.pth`,
`metrics/probability_outputs.csv`, `metrics/per_class_metrics.csv`, and the normal
training plots. The aggregation step writes `seed_summary.csv`, `bootstrap_ci.csv`,
and `seed_stability_bars.png`. Batch caps such as `--max-train-batches` and
`--max-val-batches` are smoke-test controls only; leave them at `0` for paper runs.
Likewise, keep `--bootstrap-resamples` at its default for paper metrics.
To check whether every reviewer artifact is genuinely paper-ready, run:

```bash
python run.py paper-category-c-audit
```

The audit writes `results_category_c/metrics/category_c_readiness_report.md` and
fails if required files are missing, seven-class support is incomplete, seed runs are
missing, or any checkpoint-based experiment was generated with `--allow-random-init`.

## Evaluation & outputs

Primary metrics: accuracy, macro-F1, balanced accuracy with bootstrap CIs (`stats.py`), Wilson
intervals per class, temperature scaling + ECE (`calibration.py`), McNemar for ablation
significance. Paper-facing seven-class cancer metrics average over all configured cancer
classes; absent-class F1/recall is zero, not silently removed from the denominator.

| Command | Output dir | Notes |
|---------|------------|-------|
| `train` | `results_v5/` | full model |
| `baselines` | `results_v5/metrics/baseline_comparison.csv` | |
| `ablation` | `ablation_metrics.csv`, `ablation_significance.csv` | |
| `inverse` | `inverse_summary.json`, t-SNE plot | needs flow checkpoint |
| `explain` | `gradcam_overlays.png` | optional SHAP |
| `robustness` | blur/noise/jpeg/mag curves | |
| `benchmark` | `benchmarks/architecture_summary.png` | latency/FLOPs only |
| `fast-train` | `fast_model_comparison.csv`, `fast_best_model.joblib` | train-only normalized classical ML |
| `deep10-suite` | `results_deep10/metrics/deep10_summary.csv` | full 10-epoch neural + fast-ML + throughput benchmark |
| `full50-suite` | `results_full50/metrics/full50_summary.csv` | uncapped 50-epoch all-model training + eval |
| `audit-paper-readiness` | `results_full50/metrics/paper_readiness_report.md` | gate-by-gate dataset, leakage, training, plot, and conclusion readiness |
| `training-preflight` | `results_preflight/metrics/training_preflight_report.md` | real-batch optimizer timing and full-epoch speed feasibility |
| `shortcut-audit` | `results_shortcut_audit/metrics/shortcut_audit_report.md` | forbidden metadata/path shortcut probe |
| `paper-c1-seven-class` | `results_c1/metrics/per_class_metrics_7class.csv` | balanced seven-class test export |
| `paper-c2-ablation` | `results_c2/metrics/ablation_table.csv` | four-way checkpoint ablation: Full, YOLO+CNN, CNN+CINN, YOLO+CINN |
| `paper-c3-train-seed` | `results_seed*/metrics/probability_outputs.csv` | full-pipeline seed training run for C3 stability |
| `paper-c3-seeds` | `results_c3/metrics/seed_summary.csv` | multi-seed summary and bootstrap CIs from seed result folders |
| `paper-c4-calibration` | `results_c4/metrics/calibration_summary.csv` | validation-fit temperature scaling and before/after reliability |
| `paper-c5-latent` | `results_c5/metrics/latent_separation.csv` | CINN latent t-SNE/UMAP and separation metrics |
| `paper-c6-robustness` | `results_c6/metrics/robustness_summary.csv` | acquisition corruption robustness bar/heatmap |
| `paper-c7-gradcam` | `results_c7/metrics/gradcam_focus_regions.csv` | representative Grad-CAM grid and focus-region table |
| `paper-category-c-audit` | `results_category_c/metrics/category_c_readiness_report.md` | C1-C7 artifact and real-checkpoint readiness gate |
| `speed-test` | `results_speedtest/metrics/training_speed.json` | bounded real-data epoch timing |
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

`setup_datasets.py` materializes `data/datasets.json` from `setup_datasets.json`, where each
dataset has the same `storage`, `normalization`, `labels`, `split`, and `training` blocks.

To register the next dataset once you provide it:

```bash
python setup_datasets.py --skip-defaults --extra-name my_dataset \
  --extra-path data/my_dataset --extra-type generic_image_tree
```

For a trusted controlled-access hematology cohort, use a metadata table instead of folder-name
labels:

```bash
python setup_datasets.py --skip-defaults \
  --extra-name trusted_hematology_controlled \
  --extra-type controlled_hematology_table \
  --extra-path data/trusted_hematology_controlled \
  --extra-metadata-table metadata.csv \
  --extra-image-column single_cell_image \
  --extra-image-column roi_image \
  --extra-image-column wsi_tile_image \
  --extra-patient-column patient_id \
  --extra-diagnosis-column diagnosis
```

Expected columns include `patient_id`, `diagnosis`, optional `subtype`, optional `cell_type`,
image path columns, and clinical biomarker columns such as `blast_pct`, `wbc`, `hemoglobin`,
`platelets`, `ldh`, `urate`, `neutrophil_pct`, `lymphocyte_pct`, `granule_size`,
`marrow_blast_pct`, `dysplasia_score`, and `molecular_risk_score`.

Before enabling that cohort for paper conclusions, run the contract validator:

```bash
python run.py write-controlled-template \
  --manifest setup_datasets.json \
  --dataset trusted_hematology_controlled

python run.py validate-controlled-dataset \
  --manifest setup_datasets.json \
  --dataset trusted_hematology_controlled
```

The template command writes a header-only `metadata_template.csv` plus a data dictionary. The
validator writes `controlled_dataset_contract_report.json` and `.md`, and fails until all
required classes, patient IDs, image modalities, biomarkers, subtype labels, and image files
are present.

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
- Masked proxy diagnosis-derived auxiliary labels out of multi-task losses.
- Fast ML path rejects target-derived morphology/source metadata.
- Patient-level splits instead of row-level shuffle.
- Repeated split search and effective-number class weights reduce imbalance artifacts.
- Balanced 7-class eval export; absent classes reported in stats.
- CNN cancer head actually trained; baselines get equal budget.
- Real invertible flow with inverse/sampling.
- No per-logit z-score before softmax; calibration via temperature scaling.

Manuscript edits: `CLAIMS_TO_FIX.md`. Old results backup note: `RESULTS_BACKUP.md`.

## Limitations

Weak labels, single-cell not patient-level, no WBC/biomarker metadata in these datasets,
homologation is linear RGB not full stain normalization. External eval on cell-type-only data
measures morphology transfer, not diagnostic transfer.
