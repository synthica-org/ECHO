# Dataset normalization

ECHO keeps datasets separated on disk and normalizes them into one canonical
schema before training. The setup flow writes `data/datasets.json` from
`setup_datasets.json`; `data/datasets.example.json` is the portable template for
that same schema.

```bash
python run.py normalize-datasets --manifest data/datasets.json
```

The normalizer writes:

- `data/normalized/<dataset>.normalized.csv` for each source dataset.
- `data/normalized/combined_normalized.csv` for the merged training table.
- `data/normalized/normalization_summary.json` with class, source, and patient-id
  coverage counts plus duplicate/missing-path quality checks.

Each row is converted to the columns consumed by the existing ECHO pipeline:
`image_path`, `cell_type`, `cell_type_idx`, `cancer_label`, `cancer_confidence`,
`hema_stage`, `bmp_label`, `severity`, `prognosis`, `condition_vector`,
`patient_id`, `has_patient_id`, `source`, `dataset_name`, and `label_source`.

When `data/datasets.json` exists, `python run.py train`, `experiment`,
`baselines`, `ablation`, `benchmark`, `inverse`, `explain`, and `robustness`
build dataloaders from the normalized manifest path. If the manifest is absent,
ECHO falls back to its original `data/matek19`, `data/bone_marrow`, and
`data/cancer_corpus/leukemia_classification` paths.

Every dataset entry uses the same blocks: `storage`, `normalization`, `labels`,
`split`, and `training`. Supported `dataset_type` values:

- `matek19`
- `pbc`
- `bone_marrow`
- `cancer_corpus` or `cnmc`
- `generic_image_tree`
- `metadata_table`, `clinical_metadata_table`, or `controlled_hematology_table`

Paths are relative to the manifest file location unless they are absolute.

## Adding the next dataset

When you have the new dataset path or Kaggle slug, register it through
`setup_datasets.py` so `run.py normalize-datasets`, `run.py train`, and
`run.py fast-train` all see the same manifest:

```bash
python setup_datasets.py --skip-defaults \
  --extra-name my_dataset \
  --extra-path data/my_dataset \
  --extra-type generic_image_tree \
  --extra-label-mode cancer_folder
```

For Kaggle:

```bash
python setup_datasets.py \
  --extra-name my_dataset \
  --extra-kaggle-slug owner/dataset-slug \
  --extra-type generic_image_tree \
  --extra-label-mode cancer_folder
```

`generic_image_tree` expects folder or filename tokens such as `healthy`, `aml`,
`cml`, `all`, `cll`, `mds`, or `mpn` by default. Edit the generated
`data/datasets.json` `label_map` if the dataset uses different folder names. Use
`--extra-label-mode cell_folder` for datasets organized by Matek-style cell type
classes instead of diagnosis classes.

For legally obtained controlled-access cohorts with patient-level metadata, register a
metadata table instead of relying on folder labels:

```bash
python setup_datasets.py --skip-defaults \
  --extra-name trusted_hematology_controlled \
  --extra-path data/trusted_hematology_controlled \
  --extra-type controlled_hematology_table \
  --extra-metadata-table metadata.csv \
  --extra-image-column single_cell_image \
  --extra-image-column roi_image \
  --extra-image-column wsi_tile_image \
  --extra-patient-column patient_id \
  --extra-diagnosis-column diagnosis
```

The metadata table can include direct diagnosis/subtype columns, multiple image path columns,
patient IDs, optional cell type, label confidence, and clinical biomarkers. The manifest maps
those biomarker columns into the fixed `condition_vector` without using them as classifier
features.

Before training from the controlled cohort, validate the paper-ready data contract:

```bash
python run.py write-controlled-template \
  --manifest setup_datasets.json \
  --dataset trusted_hematology_controlled

python run.py validate-controlled-dataset \
  --manifest setup_datasets.json \
  --dataset trusted_hematology_controlled
```

The template command writes a header-only CSV and data dictionary. The contract validator checks
all seven cancer classes, patient counts, direct label sources, single-cell/ROI/WSI image
columns, image file existence, subtype coverage, and real biomarker coverage. A failing contract
means the cohort may be useful for ingestion testing, but not for paper conclusions.

## Pipeline normalization and fast ML

`python run.py fast-train` uses the canonical rows, patient-level splits, and a
train-only scikit-learn `Pipeline`:

- image-derived numeric features are cached in `data/normalized/fast_image_features_64.csv`;
- `SimpleImputer` and `StandardScaler` are fitted only on the train split;
- val/eval splits are transformed with the fitted normalizer, never refit;
- metrics include accuracy, macro-F1, weighted-F1, balanced accuracy, bootstrap
  confidence intervals (`FAST_BOOTSTRAP_RESAMPLES=500` by default), ECE/log-loss
  when probabilities are available, and a per-class classification report.

Outputs:

- `results_v5/models/fast_best_model.joblib`
- `results_v5/models/fast_normalizer.joblib`
- `results_v5/metrics/fast_model_comparison.csv`
- `results_v5/metrics/fast_model_metrics.json`
- `results_v5/metrics/fast_normalization_report.json`
- `results_v5/metrics/fast_best_predictions.csv`

The default `--feature-mode image` intentionally excludes `cell_type`,
`condition_vector`, `severity`, `prognosis`, and other target-derived metadata.
Those columns can inflate weak-label accuracy because many labels are deterministic
maps from cell type. The fast CLI only accepts `--feature-mode image`; code-level
guards also reject morphology/source metadata unless
`ALLOW_TARGET_DERIVED_FAST_FEATURES` is deliberately changed.

For an explicit shortcut check, run:

```bash
python run.py shortcut-audit --out results_shortcut_audit
```

The audit fits train-only scikit-learn probes using deliberately forbidden feature sets:
source metadata, image path structure, source plus path, and target-derived morphology
metadata. The first three are treated as leakage/confounding risks if they beat the
configured held-out threshold; the target-derived probe is included to prove why those
columns remain blocked from real classifiers.

Class imbalance is handled at four points: patient/group splits are searched
across multiple random candidates for better class distribution, the primary
`balanced_test` split samples the same number of held-out patients/groups per
present class, training uses a class-balanced sampler, and losses use
effective-number class weights plus per-row `cancer_confidence`.

The split report also writes `diagnosis_test` and `diagnosis_balanced_test`.
Those splits include only rows whose `label_source` is a configured direct
diagnosis/clinical source. `dataset_stats.json` includes a
`clinical_claim_readiness` block showing which classes have enough direct
held-out patients/groups to support diagnosis-level conclusions.
