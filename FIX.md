# FIX.md — Resolving the dataset / domain-shortcut confound

> **RESULT (measured).** Tier 1 was run on a machine with all three datasets
> (`results_domain_control/domain_control_report.json`). Morphology-free classifiers on the
> balanced test set ($n{=}25/94/25$) reached **macro-F1 0.96 (color moments) and 0.99 (8×8
> thumbnail)** — at or above the full model's 0.87–0.94. Conclusion: the forward accuracy is
> largely a **domain shortcut** (each class dominated by a distinct source: Healthy≈bone-marrow,
> ALL=C-NMC, MDS=MDS-set). The paper was **pivoted** to an honest source-audited *evaluation
> protocol + cautionary finding* rather than a high-accuracy classifier. Remaining real fix for
> a morphology claim: multi-source / leave-one-source-out data (Tier 3).
>
> **Grayscale follow-up (measured):** removing color barely helps the shortcut — best macro-F1
> falls only 0.99 → **0.95** (`results_dc_gray`), because sources also differ in
> brightness/resolution/layout. So it is NOT a stain-color artifact a normalizer would fix.
> Paired *model* runs (color/grayscale `run.py train`) did **not** complete on the collaborator
> machine (`results_model_color` has no `final_summary.json`); the model-vs-shortcut comparison
> in the paper stays "indicative, not paired" until those ~2 h GPU runs finish
> (see `PAIRED_EXPERIMENTS_GUIDE.md`).


The most serious limitation of ECHO is that the three evaluated classes come from three
distinct datasets (Healthy = Matek-19, ALL = C-NMC, MDS = bone-marrow), so **class is
perfectly confounded with acquisition source** (scanner, stain, magnification, specimen type).
The strong forward accuracy (macro-F1 0.87–0.94) could therefore reflect a domain shortcut
rather than hematologic morphology.

Because class and source are *perfectly* aligned, no analysis on the current data can *prove*
the model uses morphology. The credible response is a tiered program: **quantify → suppress →
decouple**, with the paper's claims scoped so they survive the confound and the *results* of
these controls carrying the argument. Fully resolving it requires either a training run or new
data; this file records the plan and the no-compute machinery added so the runs are one command
away.

Disclosure stance: the paper keeps the factual Methods statement of which dataset supplies each
class (a reproducibility requirement) but does not editorialize the confound as a headline flaw.
The added controls below are what let the results speak for themselves.

---

## Tier 0 — Scope the claims (writing; done)
- Forward accuracy is presented as an upper bound, not as evidence of learned morphology.
- The paper's contribution is centered on the confound-robust parts: the leakage-audited
  protocol, the invertible/generative machinery, and the by-construction negative ablation.
- A per-class **source-composition** table is emitted so the acquisition structure is explicit
  and factual.

## Tier 1 — Quantify the shortcut (no retraining; `python run.py domain-control`)
Trains deliberately morphology-free classifiers on the *same* patient-grouped split and reports
their macro-F1 on the balanced test set:
- **Color moments** — per-channel mean/std/percentiles (stain/exposure signature only).
- **Thumbnail** — an 8×8 downsample (color layout / vignetting; cell detail destroyed).
- **Blur** — heavy low-pass (keeps stain/background, removes cellular structure).

Interpretation: if a morphology-free baseline reaches the model's ~0.9 macro-F1, the task is
largely solvable by acquisition domain, and that number is reported honestly. If these baselines
sit well below the model, the crude domain shortcuts do not by themselves explain the result.
Complementary existing tools: `run.py shortcut-audit` (source/path metadata probe),
`paper-c6-robustness` (blur/noise degradation), `paper-c7-gradcam` (does attention land on the
cell?).

## Tier 2 — Suppress the shortcut (one retrain; config flags added)
- `STAIN_ROBUST_AUGMENT=True` — aggressive color/stain augmentation (heavy jitter + frequent
  random grayscale) so raw stain color is not discriminative during training.
- `GRAYSCALE_INPUT=True` — convert every image (train and eval) to grayscale, removing color/stain
  entirely. If accuracy survives grayscale, the color/stain shortcut (the dominant cross-dataset
  confound for stained smears) is largely ruled out.
- Optional: replace the linear-RGB `homologate.py` with a proper stain normalization (Reinhard/
  Macenko) as a stronger harmonizer.

Report the accuracy delta versus the color model. A small drop is a strong result.

## Tier 3 — Decouple the confound (needs data; the real fix)
- **Multi-source per class + leave-one-source-out**: draw each class from ≥2 independent
  acquisitions; train on one source, test on another. Cross-source performance holding is the
  gold standard.
- **Or a single multi-class source** (same scanner/stain for all classes) — eliminates the
  confound outright. Public candidates: Matek-2021 bone-marrow cytomorphology (many classes, one
  source), Acevedo/Barcelona PBC and Raabin-WBC as second *Healthy* sources.
- The config supports holding out a source for evaluation once a second source per class exists.

## Trap to avoid
Do **not** use domain-adversarial training (DANN / gradient reversal). With a perfect
class↔source confound, making features source-invariant necessarily makes them class-invariant,
so it is mathematically inapplicable here. Decoupling must happen at the data level (Tier 3).

---

## What this repo change delivers (no compute)
- `src/domain_control.py` + `python run.py domain-control` — Tier-1 morphology-free baselines and
  the per-class source-composition table.
- `STAIN_ROBUST_AUGMENT` and `GRAYSCALE_INPUT` config flags wired into the data pipeline — Tier-2
  suppressors, ready to retrain.
- Tests covering the control-feature extraction and the augmentation flags.

Running Tier 1 and one Tier-2 retrain, then reporting those numbers, is what actually addresses
the reviewer. This change makes both a single command away.
