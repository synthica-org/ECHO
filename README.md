# Inverse AI Diagnoser for Hematologic Cell Morphology

A research pipeline for single-cell hematology imaging that couples a YOLO-style
cell-type branch, an EfficientNet feature extractor, and a **conditional
invertible neural network (CINN)**. The CINN is used in both directions: forward
for classification and backward for conditional generation, which is what makes
the "inverse" framing more than a name.

This is a research prototype for computational pathology and weak-supervision
research. **It is not a clinical device and its outputs are not medical
diagnoses.**

> ### Read this first: what the labels actually are
> The public datasets used here ship exactly one expert annotation per image: the
> **cell type**. Every other target in this repository - cancer category,
> hematopoietic stage, bone-marrow process, severity, prognosis - is a
> **deterministic, weakly-supervised mapping from cell type**, defined and cited in
> [`src/labels.py`](src/labels.py). They were **not** confirmed by flow cytometry,
> cytogenetics, molecular testing, or chart review. Any "cancer accuracy" therefore
> measures *agreement with that mapping*, i.e. morphology recognition, not
> diagnostic accuracy. The manuscript must state this and must not claim
> patient-level diagnostic performance.

## Why the previous results were misleading (and what changed)

The earlier single-file pipeline produced a headline "100% accuracy / 1.000
macro-F1". That number was an artifact. The corrected pipeline removes its causes:

| Problem (reviewer) | Root cause in the old code | Fix in this repo |
| --- | --- | --- |
| 100% accuracy, only 3/7 classes tested | the cancer label is a function of cell type, and the cell type was fed to the classifier through the morphology condition vector -> **label leakage** | discriminative heads now consume **image features only**; the morphology prior never enters the classifier ([`src/models.py`](src/models.py)) |
| Patient leakage | row-level `train_test_split` | **patient-disjoint** `GroupShuffleSplit` with a hard assertion ([`src/data.py`](src/data.py)) |
| Only Healthy/CLL/MPN in the test export | natural 99.7% Healthy skew preserved by the split | **balanced multi-class evaluation** + explicit reporting of absent classes |
| "CNN-only" baseline at 0.5% | its cancer head was **never supervised** | the CNN head is supervised; **fairly-tuned** ResNet/EfficientNet baselines with focal loss, class weighting, oversampling, equal budget ([`src/baselines.py`](src/baselines.py)) |
| Unproven inverse claim | the flow had no inverse and no sampling | a **genuinely invertible** flow with `inverse`, `sample`, `log_prob`, plus counterfactual analysis ([`src/inverse.py`](src/inverse.py)) |
| 100% acc vs 58.4% confidence | each ensemble logit was z-scored before softmax, flattening confidence | that step is removed; **temperature scaling** with ECE before/after ([`src/calibration.py`](src/calibration.py)) |
| No statistics | single point estimates | **bootstrap CIs**, Wilson intervals, McNemar tests ([`src/stats.py`](src/stats.py)) |
| No explainability / robustness / external test | absent | Grad-CAM/SHAP, degradation suite, external harness ([`src/explain.py`](src/explain.py), [`src/robustness.py`](src/robustness.py), [`src/external_val.py`](src/external_val.py)) |

A full mapping from reviewer comments to manuscript edits is in
[`CLAIMS_TO_FIX.md`](CLAIMS_TO_FIX.md).

## Repository layout

```text
.
|-- run.py               # CLI (train / baselines / ablation / inverse / ...)
|-- setup_datasets.py    # Kaggle downloader (Matek-19, bone marrow, C-NMC)
|-- requirements.txt
|-- src/
|   |-- config.py        # paths, seeds, hyperparams
|   |-- labels.py        # cell-type -> weak disease labels (cited)
|   |-- data.py          # loading, patient split, balanced eval
|   |-- homologate.py    # per-source RGB stats -> common stain space
|   |-- cancer_corpus.py # C-NMC direct ALL / Healthy labels
|   |-- fusion.py        # cross-attn, SE, soft tree, prototype head + BatchNorm
|   |-- models.py        # YOLO + EfficientNet + CINN + fusion stack
|   |-- train.py         # training loop, metrics, calibration
|   |-- baselines.py     # ResNet / EfficientNet comparators
|   |-- ablation.py      # component ablation
|   |-- inverse.py       # backward sampling + counterfactuals
|   |-- explain.py       # Grad-CAM / SHAP
|   |-- robustness.py    # degradation tests
|   |-- external_val.py  # hold-out cohort evaluation
|   `-- benchmark.py     # params / FLOPs / latency
`-- tests/test_smoke.py
```

Datasets live under `data/`; training outputs go to `results_v5/`. Smoke tests write
only to `results_smoke/` and never touch your saved runs.

> **If you had a previous `results_v5/` folder:** it was removed during an early
> smoke-test cleanup by mistake. See [`RESULTS_BACKUP.md`](RESULTS_BACKUP.md).
> Check Time Machine or any backup copy you kept locally.

## Architecture

```mermaid
flowchart TD
  img["Cell image"] --> yolo["YOLO branch"]
  img --> cnn["EfficientNet branch"]
  img --> fusion["Fusion stack (cross-attn + SE + BatchNorm)"]
  yolo --> fusion
  cnn --> fusion
  fusion --> heads["Discriminative heads: cancer / severity / prognosis (image-only)"]
  label["Disease-label embedding"] --> flow["Conditional invertible flow x &lt;-&gt; z"]
  fusion --> flow
  flow -->|forward x-&gt;z| bayes["Per-class log p(x|y): Bayes classifier"]
  flow -->|inverse z,y-&gt;x| gen["Sampled / counterfactual morphology"]
```

* **YOLO branch** - lightweight conv net predicting cell type, hematopoietic
  stage, and bone-marrow process; also emits a feature embedding.
* **Fusion stack** ([`src/fusion.py`](src/fusion.py)) — cross-branch attention,
  squeeze-excitation, a soft decision tree, and a prototype (SVM-style) head, all
  with BatchNorm on the trunk. The ensemble is supervised separately; it never sees
  label-derived morphology.
* **Source homologation** ([`src/homologate.py`](src/homologate.py)) — per-dataset
  RGB mean/std are estimated on the train split and each source (Matek, bone marrow,
  C-NMC) is mapped into one pooled reference space before ImageNet normalisation.
  This reduces scanner/stain bias so per-class scores are more comparable.
* **Conditional invertible flow** — affine coupling layers with feature-reversal
  permutations, conditioned on a learned disease-label embedding. Trained with NLL;
  provides `forward`/`inverse`, Bayes classification, and conditional sampling.

The **reported** cancer prediction blends the fusion logistic head (primary) with
optional ensemble/flow terms (`FUSION_BLEND`, `FLOW_BLEND` in config). Neither path
receives the label-derived morphology vector.

## Datasets (structured, IEEE-ready)

| Source | Kaggle slug | Role |
| --- | --- | --- |
| Matek-19 | `inhvnnhn/matek-19-dataset` | 15 cell types → weak 7-class cancer map |
| Bone marrow | `andrewmvd/bone-marrow-cell-classification` | extra morphology (optional) |
| C-NMC leukemia | `andrewmvd/leukemia-classification` | **direct** ALL vs Healthy labels (73 patients) |

Run `python setup_datasets.py` once with Kaggle credentials. C-NMC gives ground-truth
ALL/Healthy; AML, CML, CLL, MDS, MPN come from the morphology mapping on Matek/bone
marrow. `dataset_stats.json` lists exactly which classes appear in each split — absent
classes are reported, never silently dropped from the paper.

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`thop`, `shap`, and `grad-cam` are optional; the pipeline degrades gracefully
without them (a self-contained Grad-CAM is included).

## Quick start

```bash
python run.py smoke          # offline self-test on synthetic tensors (no data/GPU)
python setup_datasets.py     # download Matek-19 (+ optional bone marrow) from Kaggle
python run.py train          # train full model, patient-level split, honest eval
python run.py baselines      # fairly-tuned ResNet50 / EfficientNet-B0
python run.py ablation       # YOLO+CNN / CNN+CINN / YOLO+CINN / Full + significance
python run.py inverse        # backward sampling + counterfactuals (needs a checkpoint)
python run.py explain        # Grad-CAM (+ SHAP if installed)
python run.py robustness     # blur / noise / colour / compression / magnification
python run.py benchmark      # parameters / FLOPs / latency / throughput
python run.py external --path /data/other_cohort   # independent-dataset evaluation
```

`python run.py smoke` runs the entire stack (forward, invertible round-trip,
training step, calibration, ablation variants, baselines, Grad-CAM, robustness,
inverse analysis) on synthetic tensors and is the fastest way to confirm the code
is healthy before committing real compute.

## Patient-level splitting

Splits are made over patient/donor groups so no patient appears in two splits, and
the code asserts disjointness. The public Matek-19 / bone-marrow exports do **not**
ship a stable patient id, so `Config.PATIENT_ID_REGEX` is unset by default; set it
to a regex matching your filenames to enable true patient-level separation. When no
id is recoverable the limitation is printed and recorded in
`results_v5/metrics/dataset_stats.json` rather than silently ignored.

## Evaluation outputs

Written under `results_v5/`:

```text
results_v5/
|-- run_config.json                 # seeds, versions, device, git commit
|-- models/                         # checkpoints (full model, baselines, ablations)
|-- metrics/
|   |-- dataset_stats.json          # per-split per-class per-patient counts
|   |-- per_class_metrics.csv       # precision/recall/F1 + Wilson CIs + "evaluated" flag
|   |-- probability_outputs.csv
|   |-- final_summary.json          # headline metrics with bootstrap CIs + calibration
|   |-- baseline_comparison.csv
|   |-- ablation_metrics.csv / ablation_significance.csv
|   |-- counterfactual_shift.csv / inverse_summary.json
|   `-- robustness_metrics.csv
|-- plots/                          # confusion matrices, reliability (before/after),
|   |                               # convergence, Grad-CAM, inverse t-SNE, robustness
`-- benchmarks/                     # compute-cost comparison
```

## Reproducibility

`set_global_seed` seeds Python/NumPy/Torch and enables deterministic kernels;
`dump_run_config` records seeds, library versions, device, and git commit at the
start of every experiment. Report these alongside any result.

## Limitations

- Disease, severity, prognosis, and marrow-process labels are weak, cell-type-derived
  proxies, not confirmed patient diagnoses or outcomes.
- The model operates on isolated single cells, not whole-slide or patient-level
  evidence.
- No stain normalisation or scanner-domain adaptation is performed by default
  (robustness to such shifts is *measured*, not corrected).
- Several headline classes (e.g. ALL) have no dedicated source morphology and may
  be absent from a given data export; absent classes are reported, never claimed.
- The "clinical metadata" some manuscripts describe (WBC counts, plasma
  biomarkers, patient features) **does not exist** in these datasets and is not used
  here; the only auxiliary descriptor is a synthetic morphology prior.
- External validation requires genuinely independent data; with cell-type-only
  external labels it measures morphological transfer, not diagnostic transfer.

## Intended use

Biomedical machine-learning experimentation, computational hematology research,
architecture comparison, weak-supervision and calibration studies, and
reproducibility review. Not for clinical triage, diagnosis, treatment selection,
or deployment.
