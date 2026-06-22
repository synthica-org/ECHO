# Dataset normalization

ECHO can keep datasets separated on disk and normalize them into one canonical
schema before training. Copy `data/datasets.example.json` to `data/datasets.json`
and enable only the datasets you have locally.

```bash
python run.py normalize-datasets --manifest data/datasets.json
```

The normalizer writes:

- `data/normalized/<dataset>.normalized.csv` for each source dataset.
- `data/normalized/combined_normalized.csv` for the merged training table.
- `data/normalized/normalization_summary.json` with class, source, and patient-id
  coverage counts.

Each row is converted to the columns consumed by the existing ECHO pipeline:
`image_path`, `cell_type`, `cell_type_idx`, `cancer_label`, `cancer_confidence`,
`hema_stage`, `bmp_label`, `severity`, `prognosis`, `condition_vector`,
`patient_id`, `has_patient_id`, `source`, `dataset_name`, and `label_source`.

When `data/datasets.json` exists, `python run.py train`, `experiment`,
`baselines`, `ablation`, `benchmark`, `inverse`, `explain`, and `robustness`
build dataloaders from the normalized manifest path. If the manifest is absent,
ECHO falls back to its original `data/matek19`, `data/bone_marrow`, and
`data/cancer_corpus/leukemia_classification` paths.

Supported manifest `type` values:

- `matek19`
- `pbc`
- `bone_marrow`
- `cancer_corpus` or `cnmc`

Paths are relative to the manifest file location unless they are absolute.
