# Methodology

## Study Design

This work evaluates an image-based hematology diagnosis pipeline under a manifest-driven,
patient-grouped experimental design. All train, validation, and test rows are normalized into
a single canonical schema before model training. The pipeline supports single-cell images,
multi-cell regions of interest, whole-slide-derived tiles, and controlled-access metadata-table
cohorts when legally obtained patient-level clinical data are available.

Synthetic tensors are used only by `python run.py smoke` to check code paths. They are not used
for reported training, validation, testing, calibration, ablation, or benchmark conclusions.

## Dataset Normalization

Each dataset is declared in `setup_datasets.json` and materialized into `data/datasets.json`.
Every entry uses the same blocks:

- `storage`: local path, download policy, metadata table, and image root.
- `normalization`: loader type, image columns, label source, and column mapping.
- `labels`: diagnosis or cell-type mapping and confidence policy.
- `condition_vector`: optional clinical biomarker normalization into fixed indices.
- `split`: patient/group identifier policy.
- `training`: whether the dataset contributes to training/evaluation and auxiliary heads.

The canonical row schema contains image path, dataset/source identifiers, patient ID, cancer
label, label confidence, cell type, hema stage, bone-marrow-process label, severity,
prognosis, condition vector, and label source. Additional metadata columns such as
`cancer_subtype` and `image_kind` are preserved when provided by metadata-table datasets.

The current public image sources are Matek-19, bone marrow cytomorphology images, and C-NMC.
Matek-19 and bone marrow cytomorphology provide cell-type labels; diagnosis targets derived
from those sources are treated as weak morphology priors. C-NMC provides direct ALL/Healthy
diagnosis labels. A controlled-access table loader is implemented for legally obtained cohorts
that include patient-level diagnosis, subtype, biomarkers, and image paths.

No single public hematology image repository identified during this work satisfied all desired
requirements at once: confirmed multi-subtype cancer labels, patient-level linkage, single-cell
and multi-cell images, bone-marrow slide or tile images, and real biomarker columns. The trusted
controlled cohort entry is therefore designed as a legal join point: clinical and molecular
tables can come from controlled sources such as GDC BEATAML/TARGET projects, while image paths
must come from a matching institutional or data-use-agreement export.

The split builder also creates direct-diagnosis-only evaluation partitions:
`diagnosis_test` and `diagnosis_balanced_test`. These contain only rows whose `label_source`
is a configured direct clinical/diagnosis source. The all-label `balanced_test` split is useful
for measuring whether the complete image pipeline behaves sensibly across all seven target
classes, but the direct-diagnosis splits are the evidence gate for clinical diagnosis claims.

## Leakage Control

The primary classifier receives image pixels only. Target-derived columns such as cell type,
condition vector, severity, prognosis, dataset name, source, and label source are excluded
from the fast classical ML feature set by default. Fast ML uses image-derived numeric features
with a scikit-learn `Pipeline` whose imputer and scaler are fit on the training split only and
then reused for validation and evaluation.

Diagnosis-only rows may require proxy cell types to satisfy the canonical schema. Those proxy
labels are masked out of auxiliary morphology losses by setting auxiliary sample weight to zero
unless `label_source == "morphology"`. This prevents direct diagnosis rows from training
cell-type, hema-stage, and bone-marrow-process heads using synthetic auxiliary targets.

Patient leakage is controlled by grouping splits on `patient_id` when available. Split
candidates are searched over multiple random seeds, and the selected train/validation/test
partition preserves patient separation while improving class coverage. If a dataset lacks
patient identifiers, the row is marked with `has_patient_id = false`, and the image path is
used as the fallback group. Such rows are reported in normalization summaries and should be
interpreted as weaker evidence.

The pipeline also includes a negative-control shortcut audit:
`python run.py shortcut-audit --out <results-dir>`. This audit trains deliberately forbidden
metadata-only probes on the train split and evaluates held-out splits using source metadata,
path structure, source plus path, and target-derived morphology metadata. A high score from
source or path features is treated as confounding evidence, not model accuracy. A high score
from target-derived morphology metadata is expected on weak-label rows and documents why those
features are blocked from real classifiers.

## Class Imbalance

Cancer-class imbalance is addressed in three places:

1. Patient/group split search favors partitions with better per-class coverage.
2. The training loader uses a class-balanced `WeightedRandomSampler`.
3. Neural losses use effective-number class weights, capped to avoid unstable rare-class
   gradients, and multiply per-row cancer loss by `cancer_confidence` when enabled.

Evaluation emphasizes macro-F1 and balanced accuracy rather than accuracy alone, because
the public datasets are heavily imbalanced and weak labels can otherwise inflate apparent
performance. The primary balanced evaluation subset is patient/group-balanced by default:
the sampler chooses the same number of held-out patients or fallback groups per present
class and caps each selected patient/group to one image unless the configuration is changed.

## Models

The diagnostic network has four evaluated variants:

| Variant | Morphology Branch | CNN Branch | Conditional Flow |
|---------|-------------------|------------|------------------|
| `full` | yes | yes | yes |
| `yolo_cnn` | yes | yes | no |
| `cnn_cinn` | no | yes | yes |
| `yolo_cinn` | yes | no | yes |

The morphology branch is a lightweight convolutional encoder that predicts cell type,
hema stage, and bone-marrow-process labels when morphology supervision is valid. The CNN
branch uses EfficientNet-B0 with ImageNet initialization. The fusion trunk combines branch
features through cross-attention, squeeze-excitation, a logistic head, a soft decision tree,
and a prototype head. The conditional invertible flow models class-conditioned latent
features and enables likelihood-based analysis and inverse sampling.

External neural baselines include ResNet-18, ResNet-50, EfficientNet-B0, and EfficientNet-B3.
Classical baselines include decision tree, random forest, extra trees, histogram gradient
boosting, logistic regression, linear SVM, and optional XGBoost when the local native wheel is
validated. XGBoost is disabled by default in this environment because the installed native
wheel previously segfaulted during real-data fitting.

For the reviewer-requested CINN contribution test, the command
`python run.py paper-c2-ablation --checkpoint <best_model.pth> --out results_c2`
runs one saved full checkpoint in four inference-only modes: Full, YOLO+CNN with CINN
bypassed, CNN+CINN with the morphology embedding zeroed, and YOLO+CINN with the CNN feature
vector zeroed. It exports `ablation_table.csv`, `ablation_summary.png`, and
`ablation_confusion_matrices.png`. If `FLOW_BLEND` is zero, the report explicitly notes that
the discriminative classifier does not consume flow logits, so Full and YOLO+CNN(no CINN)
may match.

## Training Policy

The full comparison command is:

```bash
python run.py full50-suite
```

This command trains all diagnostic variants, CNN baselines, enabled fast ML classifiers, and
throughput benchmarks from one shared normalized split. It uses full train/validation rows,
224-pixel images, pretrained neural backbones, uncapped train/validation batches, uncapped
fast-ML rows, shared class weights, and the same primary evaluation split.

For this specific 50-epoch comparison, early-stop and overfit-stop patience are set beyond
the target epoch count so every neural architecture receives the same epoch budget. Overfitting
metrics are still recorded and plotted. Standard single-model training may still use early
stopping and the overfit guard.

Optimization uses AdamW, OneCycleLR, focal loss with label smoothing, gradient clipping, and
CUDA AMP/channels-last execution when CUDA is available. On CPU-only systems the same training
policy runs without AMP acceleration, but full all-model training is expected to be much slower.

Before launching the full comparison, `python run.py training-preflight` times actual
forward/backward optimizer steps on real training batches and estimates full-epoch duration for
the selected architecture, image size, batch size, workers, and device. The 1-2 minute epoch
target is treated as a hardware/configuration gate, not as an accuracy shortcut: failing
preflight means the machine is unsuitable for final full50 training, not that batches should be
silently capped for paper results.

## Evaluation

The primary evaluation split is `balanced_test`, a patient/group-balanced subset of the
held-out test partition. Reported metrics include accuracy, macro-F1, balanced accuracy, weighted-F1 for
classical models, per-class precision/recall/F1, bootstrap confidence intervals, Wilson
intervals for per-class recall, expected calibration error, temperature scaling, log-loss when
probabilities are available, and throughput.
For paper-facing cancer-label metrics, macro-F1 and balanced accuracy are computed over all
seven configured cancer classes, with absent-class F1/recall contributing zero rather than
being dropped from the average.

The reviewer-blocking seven-class export is produced with
`python run.py paper-c1-seven-class --checkpoint <best_model.pth> --out results_c1`.
It evaluates the selected held-out split, writes one per-class row for every configured
cancer family, saves probability outputs, renders a normalized 7x7 confusion matrix, and
plots per-class F1 for the full pipeline versus inference-only CNN-only and YOLO-only branch
ablations. The report records whether all seven classes have nonzero support.

Each neural model writes:

- convergence curves,
- train/validation overfitting analysis,
- confusion matrices,
- reliability diagrams before and after temperature scaling,
- per-class metric tables,
- probability outputs,
- speed reports.

Applied calibration is exported with
`python run.py paper-c4-calibration --checkpoint <best_model.pth> --out results_c4`.
This command fits a scalar temperature on validation logits, applies it to the selected
held-out eval split, and writes `calibration_summary.csv` plus a before/after reliability
diagram. It reports ECE, maximum calibration error, mean confidence, and the fitted
temperature.

Multi-seed stability is generated from full-pipeline seed training runs, not copied
or capped smoke exports. For each seed, run
`python run.py paper-c3-train-seed --seed <seed> --out results_seed<seed> --epochs 40`
with uncapped train/validation batches and the default bootstrap resample count. After
seed 42 through 46 are complete, `python run.py paper-c3-seeds --out results_c3` reads
each seed folder's probability export, writes `seed_summary.csv`, bootstraps test-row
metrics into `bootstrap_ci.csv`, and renders `seed_stability_bars.png`.

The inverse-model demonstration uses the latent-space route because no CNN decoder is
implemented. `python run.py paper-c5-latent --checkpoint <best_model.pth> --out results_c5`
passes held-out images through the full model, maps trunk features through the conditional
flow to latent codes, and exports t-SNE/UMAP figures plus `latent_separation.csv`.

Robustness to acquisition variation is evaluated with
`python run.py paper-c6-robustness --checkpoint <best_model.pth> --out results_c6`.
The command applies blur, noise, brightness, and contrast perturbations at inference time
without retraining and exports `robustness_summary.csv`, `robustness_bar.png`, and
`robustness_heatmap.png`.

Attribution is exported with
`python run.py paper-c7-gradcam --checkpoint <best_model.pth> --out results_c7`.
It selects representative held-out cells per class, applies Grad-CAM to the final CNN
feature block, and writes `gradcam_grid.png` plus `gradcam_focus_regions.csv`.

The full Category C artifact set is audited with `python run.py paper-category-c-audit`.
This readiness gate checks every required C1-C7 table and figure, confirms all seven
classes have nonzero C1 support, verifies five seed summaries for C3, and rejects
checkpoint-based outputs generated with random initialization.

The suite commands additionally write simple paper-oriented comparison plots:

- `full50_model_metrics.png` or `deep10_model_metrics.png`,
- `full50_diagnosis_metrics.png` or `deep10_diagnosis_metrics.png` when direct-diagnosis
  secondary metrics are available,
- `full50_overfit_speed.png` or `deep10_overfit_speed.png`,
- `full50_throughput.png` or `deep10_throughput.png`.

These plots are intended to show whether high accuracy is accompanied by stable validation
performance, acceptable train-validation gaps, and stable throughput. A claim of strong model
performance should require high macro-F1/balanced accuracy, non-collapsed per-class behavior,
reasonable calibration, and no severe overfitting signal.

## Paper Readiness Gate

Before results are used for the final paper conclusion, the command
`python run.py audit-paper-readiness --results-dir results_full50 --suite full50`
writes `paper_readiness_report.json` and `paper_readiness_report.md`. The audit requires:

- a passing controlled-dataset contract when controlled patient-level conclusions are claimed,
- normalized real data with no duplicate or missing image paths,
- fixed-size condition vectors,
- zero train/validation/test patient and image overlap,
- patient-balanced evaluation with all seven classes represented equally,
- direct-diagnosis support for every class claimed clinically,
- a passing metadata shortcut audit for source/path confounding,
- full suite summaries showing every neural architecture trained for the same epoch budget,
- a passing real-batch training preflight or equivalent full-suite speed evidence for the
  claimed hardware,
- non-perfect but high macro-F1 behavior,
- bounded overfitting and speed drift,
- expected model, diagnosis, overfit/speed, and throughput plots.

If any required gate fails, the corresponding result is treated as pipeline evidence rather
than a final clinical diagnosis conclusion.

The controlled cohort itself is checked separately with
`python run.py validate-controlled-dataset --manifest setup_datasets.json --dataset trusted_hematology_controlled`.
That validator enforces all required cancer classes, patient counts, direct label sources,
single-cell/ROI/WSI image columns, existing image files, subtype coverage, and biomarker
coverage before the cohort can be used as paper-ready evidence.

## Reproducibility

Each run writes `run_config.json` with software versions, device state, seed, command settings,
and configuration values. Normalization writes per-dataset row counts, class counts, source
counts, patient-ID coverage, duplicate-path counts, and missing-path counts. Model artifacts are
stored under command-specific result directories and are excluded from version control.

## Limitations

The current public image data still contain weak diagnosis labels for several classes because
many public hematology image datasets annotate cell morphology rather than confirmed cancer
diagnosis. These weak labels are useful for morphology learning and pipeline validation but are
not sufficient for an airtight clinical diagnosis conclusion. Strong diagnosis claims require
populating the controlled-access metadata-table dataset with legally obtained patient-level
images, confirmed diagnoses, subtype labels, and biomarkers.

The condition vector is normalized and preserved for metadata-rich cohorts, but it is not fed
into the primary cancer classifier to avoid target leakage. It should be used for analysis,
stratification, and auxiliary modeling only when the source fields are true pre-outcome clinical
features rather than labels derived from the target.

Reported results should therefore distinguish between:

- weak-label public morphology experiments,
- direct-diagnosis public experiments,
- controlled-access patient-level biomarker experiments.

Only the last category can support the paper's strongest conclusion about clinically grounded
diagnostic accuracy.
