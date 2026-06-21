# Manuscript revision checklist

The reviewer concerns split into two kinds: **(A)** things fixed in this codebase,
and **(B)** sentences in the manuscript PDF that you must edit by hand. The PDF is
not in this repository, so this file maps every concern to the specific code
artifact that now supports the correct statement, and to the exact wording change
the paper needs.

Run order to regenerate every artifact referenced below:

```bash
python run.py train        # final_summary.json, per_class_metrics.csv, dataset_stats.json,
                           #   confusion_matrix_test.png, reliability_before/after.png
python run.py baselines    # baseline_comparison.csv
python run.py ablation     # ablation_metrics.csv, ablation_significance.csv
python run.py inverse      # inverse_summary.json, counterfactual_shift.csv, inverse_real_vs_generated.png
python run.py explain      # gradcam_overlays.png (+ shap_summary.png)
python run.py robustness   # robustness_metrics.csv, robustness_curves.png
python run.py benchmark    # benchmarks/architecture_summary.png
# external validation only if you have an independent cohort:
python run.py external --path /data/other_cohort
```

---

## Your five points

### 1. Misleading accuracy / only 3 of 7 classes tested
- **Code:** discriminative heads are image-only (no leakage); evaluation runs on a
  balanced multi-class set and prints `classes present X/7`; `per_class_metrics.csv`
  has an `evaluated` flag and Wilson CIs; `final_summary.json` lists
  `classes_evaluated` and `classes_absent`.
- **Paper edits:**
  - **Abstract / Conclusion:** delete every "100% accuracy" and "1.000 macro-F1"
    statement. Replace with the balanced-set numbers and their 95% bootstrap CIs
    from `final_summary.json`.
  - State explicitly which classes were evaluated and which were absent. Do **not**
    report a "seven-class" result unless all seven appear in `dataset_stats.json`.
  - Reframe the cancer task as "morphology-derived weak-label recognition", not
    diagnosis.

### 2. Patient-level vs cell-level split
- **Code:** `split_by_patient` (GroupShuffleSplit) + `_assert_disjoint`;
  `dataset_stats.json` reports `n_patients`, `patient_id_coverage` per split.
- **Paper edits:** add a sentence specifying patient-disjoint splitting and the
  patient counts. If your filenames lack patient ids (the default for these public
  exports), say so honestly and list it as a limitation - do **not** imply
  patient-level separation you did not enforce.

### 3. Weak baseline
- **Code:** `src/baselines.py` trains ResNet50 / EfficientNet-B0 with the *same*
  focal loss, class weighting, oversampling, optimiser, schedule and epoch budget;
  the model's own CNN head is now supervised. Results in `baseline_comparison.csv`.
- **Paper edits:** replace the 0.005-accuracy "CNN-only" row with the tuned-baseline
  table; state the equal-budget protocol; remove any claim of catastrophic baseline
  failure.

### 4. Unexplained clinical metadata
- **Code:** there is **no** WBC/biomarker/patient-feature data; the only auxiliary
  vector is a synthetic morphology prior documented in `src/labels.py`.
- **Paper edits:** remove all references to "WBC counts", "15 plasma biomarkers",
  and "8 clinical patient features" unless you add a real, cited data source. If you
  keep the morphology prior, describe it as synthetic and cite `src/labels.py`.

### 5. Unproven inverse capability
- **Code:** `ConditionalFlow.inverse/sample/log_prob`; `src/inverse.py` reports the
  invertibility round-trip error (~1e-8), conditional generation, real-vs-generated
  t-SNE, and counterfactual feature shifts.
- **Paper edits:** add an "Inverse reasoning" results subsection using
  `inverse_summary.json`, `inverse_real_vs_generated.png`, and
  `counterfactual_shift.csv`. Justify the CINN over an MLP with the ablation
  significance (`ablation_significance.csv`).

---

## Reviewer comments 1-15

| # | Concern | Code artifact | Manuscript action |
| --- | --- | --- | --- |
| 1 | Label validation / experts / Kappa | `src/labels.py` provenance | State labels are weak and cell-type-derived; do not claim expert/Kappa validation that did not happen. List as limitation. |
| 2 | Why AML/ALL/CML/MDS absent | `dataset_stats.json`, balanced eval | Report presence/absence per split; drop the seven-class claim where unmet. |
| 3 | Exact splits | `dataset_stats.json` | Add a table: images and patients per split, per class. |
| 4 | Patient overlap | `split_by_patient`, `_assert_disjoint` | State patient-disjoint protocol or the limitation. |
| 5 | Severity/prognosis criteria | `BiologicalMapper.get_severity/get_prognosis` | Present the explicit rule tables; label them morphology-derived ordinal proxies, not clinical staging. |
| 6 | CNN-only at 0.5% | `src/baselines.py` | Replace with fair baselines + equal-budget statement. |
| 7 | CINN contribution | `src/ablation.py` | Add the 4-way ablation + McNemar p-values. |
| 8 | BMP clinical meaning | `CELL_TO_BMP` + citations | Describe BMP as author-defined marrow-pattern proxies; cite WHO; flag as unvalidated. |
| 9 | External datasets | `src/external_val.py` | Report external numbers, or state external validation is future work; note weak-label caveat. |
| 10 | Is 100% meaningful (n=73) | `stats.headline_metrics_with_ci`, Wilson CIs | Report CIs; acknowledge tiny malignant support; avoid point claims on 7-66 samples. |
| 11 | 100% acc vs 0.584 confidence | `src/calibration.py` | Explain the removed z-scoring; report ECE before/after temperature scaling. |
| 12 | Evidence of inverse reasoning | `src/inverse.py` | Add the inverse results subsection (see point 5). |
| 13 | Explainability | `src/explain.py` | Add Grad-CAM (and SHAP) figures. |
| 14 | Robustness | `src/robustness.py` | Add degradation curves; report metric drop per perturbation. |
| 15 | Real-world workflow | README "Intended use" / "Limitations" | Add a workflow + feasibility paragraph; state required inputs and that current inputs are images only. |

---

## Scientific-method / structure items

- **Remove misleading performance claims:** abstract, results, and conclusions must
  not assert seven-class or 100% performance. Use `final_summary.json`.
- **Dataset transparency:** include the `dataset_stats.json` table.
- **Statistical rigor:** report the bootstrap CIs (`stats.headline_metrics_with_ci`)
  and the McNemar tests (`ablation_significance.csv`); discuss class imbalance.
- **Reproducibility:** cite `run_config.json` (seeds, versions, commit) and the
  `requirements.txt` pins.
- **Limitations section:** import the README "Limitations" list into the paper.

---

## One-line summary for the rebuttal

> The previous 100% result was caused by feeding a cell-type-derived label back into
> the classifier and by evaluating on a 99.7%-majority split. We removed the
> leakage (image-only discriminative heads), enforced patient-disjoint and balanced
> multi-class evaluation with confidence intervals, added fairly-tuned baselines and
> a component ablation with significance tests, calibrated with temperature scaling,
> and demonstrated the inverse direction experimentally via conditional generation
> and counterfactuals.
