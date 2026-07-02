# Colab (T4) runbook — full experiment for IEEE BIBM

**Deadline:** Sun **Jul 5, 11:59pm**. **Goal:** results by **Fri night / Sat morning**, write Sat–Sun.

Everything here is **resumable** and writes to **Google Drive**, so a Colab disconnect never
costs you more than the stage that was mid-flight — you re-run one cell and it continues.

---

## TL;DR

Set the Colab runtime to **T4 GPU**, then run these steps as cells (top to bottom). The last
step is the long job; everything is resumable — if Colab disconnects, re-run the setup cells then
the run cell and it skips finished work. Results land in `Drive/MyDrive/bibm_inverse_diagnosis/`.

## Colab cell sequence (build these cells)

This project ships the runner (`run_everything.sh`) and a GPU smoke test; the cells below just wire
Colab (GPU, Drive, code, deps, data) around them. Keep raw datasets on **local disk**, not Drive.

1. **GPU check** — `!nvidia-smi`; `import torch; assert torch.cuda.is_available()`.
2. **Mount Drive** — `from google.colab import drive; drive.mount('/content/drive')`; make
   `DRIVE_ROOT='/content/drive/MyDrive/bibm_inverse_diagnosis'`.
3. **Get code** — `git clone <REPO_URL> /content/IEEEV5InverseAIDiagnoser`; `os.chdir(...)`.
4. **Results→Drive** — symlink `results_full50` and `results_seed42/43/44` into `DRIVE_ROOT`
   (so checkpoints survive disconnects). Do **not** symlink `data/` (Drive FUSE cripples image loading).
5. **Install deps** — `!pip install -q -r requirements.txt kaggle`; re-assert `torch.cuda.is_available()`
   (the `>=` pins keep Colab's CUDA torch; pip won't downgrade it).
6. **Kaggle creds** — copy `kaggle.json` to `/root/.kaggle/kaggle.json`, `chmod 600`.
7. **Download datasets** — `!python setup_datasets.py` (idempotent; pulls matek19, bone_marrow, cnmc,
   mds_bone_marrow via figshare, cll_lymphoma via kaggle).
8. **Pre-flight (fail fast)** — build the df and assert all 4 classes present + write the normalized set:
   ```python
   from src.config import Config
   from run import load_canonical_dataframe
   cfg = Config(); cfg.create_dirs()
   df = load_canonical_dataframe(cfg)           # scopes to 4 classes; writes data/normalized/*.csv
   names = dict(enumerate(cfg.CANCER_CLASSES))
   counts = df['cancer_label'].map(names).value_counts(); print(len(df)); print(counts.to_string())
   missing = [c for c in cfg.CANCER_CLASSES if c not in set(counts.index)]
   assert not missing, f'MISSING {missing} — a dataset failed to download.'
   ```
9. **GPU smoke** — `!python run.py smoke` (~1–2 min; proves the CUDA path, incl. fp32 flow, doesn't NaN).
10. **FULL RUN** — set env then run the suite:
    ```python
    import os
    os.environ.update(EPOCHS='50', IMG='224', BATCH='32', WORKERS='2',
                      EVAL_SPLIT='balanced_test', SEEDS='42 43 44')
    !bash run_everything.sh
    ```
11. **Collect** — read `results_full50/metrics/full50_summary.csv` and list `results_full50/paper/`.

---

## What "everything" runs (in order)

| Stage | Command | What it produces | Rough T4 time |
|------|---------|------------------|---------------|
| full50 | `full50-suite` | 4 variants (full / yolo_cnn / cnn_cinn / yolo_cinn) + 4 CNN baselines + fast-ML + throughput; the `full` **checkpoint** | ~6–9 h |
| C1 | `paper-c1-seven-class` | balanced-test metrics table + confusion/plots (4-class now) | ~10 min |
| C2 | `paper-c2-ablation` | inference-only CINN ablation | ~15 min |
| C4 | `paper-c4-calibration` | temperature scaling, ECE before/after (prior-matched fit) | ~10 min |
| C5 | `paper-c5-latent` | **latent-space separation / inverse experiment** (t-SNE/UMAP + metrics) | ~15–30 min |
| C6 | `paper-c6-robustness` | corruption robustness curves | ~20–40 min |
| C7 | `paper-c7-gradcam` | Grad-CAM attribution grid + focus table | ~10 min |
| C3 | `paper-c3-train-seed` ×N then `paper-c3-seeds` | multi-seed stability CIs — **the long pole** | ~2–2.5 h per seed |
| audit | `paper-category-c-audit` | paper-readiness check across C1–C5 | ~1 min |

**Total:** ~12–18 h wall-clock depending on `SEEDS`. This spans 1–2 Colab sessions; that's expected
and handled by resumability.

---

## Timeline

- **Wed (tonight):** Start cell 9 with `SEEDS='42 43 44'`. Let full50 run overnight.
- **Thu:** Check in. full50 + C1–C7 should be done or nearly. C3 seeds finishing.
  If a session dropped, run cells 1–4 then cell 9 again (resumes).
- **Fri:** Everything complete. Pull `full50_summary.csv` + the C1–C7 artifacts. Sanity-check numbers.
- **Sat–Sun:** Write against real tables/plots.

You have ~4 days of wall clock for a ~12–18 h job across resumable sessions — comfortable margin
**as long as you start tonight** and re-run the cell whenever Colab drops you.

---

## Levers if you get behind (fastest → most drastic)

1. **Trim C3 seeds:** `SEEDS='42'` (skip stability CIs — you can add them later). Saves ~4–5 h.
2. **Drop image size:** `IMG=160` (~0.5× time) or `IMG=128` (~0.33×). State it in Methods.
3. **Skip the slowest ablation variants:** run `full50-suite --variants full yolo_cnn` (headline +
   one ablation) — edit the command in `run_everything.sh`.
4. **Smaller batch if OOM:** `BATCH=16` (T4 is 16 GB; 32 @ 224 usually fits, but drop if you see OOM).

Set these as env vars in cell 9, e.g. `os.environ['SEEDS']='42'`.

---

## The two eval splits (matters for the paper's claims)

- `balanced_test` (default): primary model-comparison split. Use for the headline comparison table.
- `diagnosis_balanced_test`: **diagnosis-sourced labels only** — this is the honest split for any
  clinical-readiness claim. To produce that table, re-run with `EVAL_SPLIT='diagnosis_balanced_test'`
  (C-stage sentinels are keyed per stage, so use a separate `RESULT_ROOT` for the second split, e.g.
  `RESULT_ROOT=$PWD/results_dx_split`).

---

## Recovering from a disconnect (the common case)

1. Reopen the notebook (runtime may be fresh).
2. Run cells 1–2 (GPU + Drive), 3–4 (code + relink results), 5 (deps). Cell 7 auto-skips if `data/`
   is cached on Drive.
3. Re-run cell 9. Console shows `[skip]` for finished stages and `[run]` for the rest.

Sentinels live in `results_full50/.done/`. Per-variant/per-baseline caches live next to their
metrics. Delete a sentinel (or pass `--force-rerun` to `full50-suite`) to recompute a stage.

---

## What changed in the code to make this work

- **Scoped to 4 diagnosis-supported classes** (Healthy / ALL / MDS / CLL); AML/CML/MPN dropped
  centrally at data load.
- **Training-collapse fixes:** consistent probability-space flow blend; flow NLL clamped + log-det
  detached on the classifier path + logged separately; early stopping / overfit guard restored.
- **Calibration** fit on a class-balanced val subsample matched to the eval prior.
- **Resumability + Drive persistence** for the full suite (this runbook).

Sanity: `python run.py smoke` passes end-to-end on both MPS and CUDA.
