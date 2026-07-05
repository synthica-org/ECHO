# PAIRED_EXPERIMENTS_GUIDE — strengthen the domain-shortcut result (for Adit)

This produces the two experiments that turn the paper's core claim from "indicative" into
"head-to-head":

1. **Paired comparison** — the full model's balanced-test macro-F1 on the *same seeded split*
   the domain-shortcut control uses, so "model 0.87–0.94 vs shortcut 0.96/0.99" is measured on
   identical data rather than compared across runs.
2. **Source-robustness** — retrain with color removed (`--grayscale-input`) and re-measure both
   the model and the shortcut, quantifying how much of the accuracy was *color* domain.

**This needs a GPU** (the training runs) and the datasets already staged. If you ran
`run_domain_control.sh`, the data is already in `data/` — nothing else to download.

---

## Why this works without extra bookkeeping
`run.py train` and `run.py domain-control` both build the split with `build_split_dataframes`
under seed 42, so on the same data they produce the **same `balanced_test`**. Training the model
and running the control on the same machine is therefore automatically paired — no manual split
matching needed.

## The runs

| # | Command | Reports | Tells us |
|---|---------|---------|----------|
| A | `python run.py train --out results_model_color` | model macro-F1 (color) | paired baseline vs the shortcut |
| B | `python run.py domain-control --out results_dc_color --eval-splits balanced_test` | shortcut macro-F1 (color) | the confound magnitude (color) |
| C | `python run.py train --out results_model_gray --grayscale-input` | model macro-F1 (grayscale) | does accuracy survive removing color? |
| D | `python run.py domain-control --out results_dc_gray --eval-splits balanced_test --grayscale` | shortcut macro-F1 (grayscale) | how much of the shortcut is color vs brightness/layout |
| E *(optional)* | `python run.py train --out results_model_stain --stain-robust-augment` | model macro-F1 (stain-aug) | a second color-suppression variant |

Runs **A, C, (E)** are the compute-heavy ones (a full 40-epoch training each — roughly 1–2 h per
run on a modern GPU). **B and D** are minutes.

Or run everything and collect the numbers in one go:
```bash
./run_paired_experiments.sh          # runs A–D (+ E with: WITH_STAIN=1 ./run_paired_experiments.sh)
```

## Where to read each number
- **Model** (A, C, E): `results_model_*/metrics/final_summary.json` → the balanced-test
  `macro_f1` (with 95% CI). It is also printed as `macro-F1 ...` under `Primary eval
  (balanced_test)` at the end of training.
- **Shortcut** (B, D): `results_dc_*/domain_control_report.json` → `best_domain_only_macro_f1`
  (also printed as `domain-only best macro-F1: ...`).

## The table we want back
Fill in the balanced-test macro-F1 (n=25/94/25):

| Setting | Full model | Morphology-free shortcut |
|---|---|---|
| Color (as-is) | A: ____ | B: 0.96–0.99 (≈ your rerun) |
| Grayscale (color removed) | C: ____ | D: ____ |
| Stain-robust aug (optional) | E: ____ | — |

## How to read the outcome
- **A ≈ B** (both ~0.9): confirms the paired claim — the model's accuracy is reproduced by a
  color classifier on the identical split. This is the result the paper needs.
- **C collapses toward chance (~0.33) while D also drops**: the accuracy was largely *color*
  domain — a clean, strong story.
- **C stays high**: some signal survives removing color — but note this is **not** proof of
  morphology, because grayscale still leaves resolution/texture/scanner artifacts that differ by
  source (that's exactly why D is measured, and why the real fix is multi-source data). Report C
  honestly as "color-invariant accuracy," not "morphology accuracy."

## Return the results
Easiest: paste the four/five `macro_f1` numbers (the filled table above). Or zip the metrics:
```bash
zip -qr paired_results.zip results_model_*/metrics results_dc_*/*.json
```
and send `paired_results.zip` (small — metrics only, no images).

## Notes
- Determinism: seed 42 throughout; the split is identical across A–E on the same data.
- `SAMPLE_FRACTION=0.25` (default) subsamples *training* patients only; the `balanced_test` all
  runs share is unaffected, so comparisons remain valid.
- Re-running is safe; use a fresh `--out` per run so nothing is overwritten.
