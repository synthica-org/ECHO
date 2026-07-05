# MATEK19GUIDE — run the domain-shortcut control with your Matek-19

Thanks for helping. We need one number from a machine that has **Matek-19**: how well a
**morphology-free** classifier (color/thumbnail features only) can predict the three classes
(Healthy / ALL / MDS) on the balanced test set. If that number is close to our model's ~0.9,
it means the classes are separable by *acquisition domain* (scanner/stain/background) rather
than cell morphology — which is exactly what we need to measure and report honestly.

**You do not need a GPU or any trained model.** This trains tiny scikit-learn classifiers on
image color statistics. Total time is ~20–45 min, mostly the C-NMC download.

---

## What you provide vs. what the script fetches

| Class | Source | Who gets it |
|-------|--------|-------------|
| Healthy | **Matek-19** (non-malignant cells) + a little C-NMC | **You** (you already have Matek-19) |
| ALL | C-NMC leukemia corpus | Script downloads from Kaggle (needs your Kaggle token) |
| MDS | bone-marrow MDS set | Script downloads from figshare (open, no login) |

## Prerequisites

1. **The ECHO repo, this version.** It must contain `src/domain_control.py` and the
   `domain-control` command. Quick check from the repo root:
   ```bash
   python3 run.py domain-control --help
   ```
   If that errors, you have an older copy — ask us for the current one.
2. **Python env** with the repo deps:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
   (At minimum: `torch torchvision scikit-learn pandas pillow numpy kaggle`.)
3. **~15 GB free disk** (C-NMC is ~10 GB; we delete its unused half automatically).
4. **A Kaggle API token** (for C-NMC only). Kaggle → your avatar → **Settings** → **API** →
   **Create New Token**. Then either:
   ```bash
   export KAGGLE_API_TOKEN="KGAT_...your token..."      # newer single-token format
   ```
   or place the classic `~/.kaggle/kaggle.json` (`{"username":"...","key":"..."}`) and
   `chmod 600 ~/.kaggle/kaggle.json`.

## The easy way (one command)

Point `MATEK_DIR` at your Matek-19 folder and run the bundled script from the repo root:

```bash
export KAGGLE_API_TOKEN="KGAT_...your token..."
MATEK_DIR="/path/to/your/matek19" ./run_domain_control.sh
```

It will: link Matek-19 into place, download MDS (figshare) and C-NMC (Kaggle), run the control,
print the result, and write a small zip named `domain_control_results_<host>_<date>.zip`.

### What is "the Matek-19 folder"?
`MATEK_DIR` should be the directory that **directly contains the cell-type subfolders** — e.g.
`BAS/ EOS/ LYT/ MYB/ NGS/ ...` (3-letter Matek codes) or their full names
(`Basophil/ Eosinophil/ ...`). A single wrapper folder above them (e.g. `Matek-19 Dataset/`)
is fine too — the loader searches for the cell-type folders automatically. TIFF/PNG/JPG all work.

## The manual way (if you prefer explicit steps)

From the repo root, with your venv active and `KAGGLE_API_TOKEN` exported:

```bash
# 1. Matek-19 (yours) -> data/matek19
mkdir -p data
ln -sfn "/path/to/your/matek19" data/matek19

# 2. MDS (open figshare download)
curl -sSL -o data/mds.zip "https://ndownloader.figshare.com/files/53444426"
mkdir -p data/mds_bone_marrow && unzip -q -o data/mds.zip -d data/mds_bone_marrow && rm data/mds.zip

# 3. C-NMC (Kaggle) -> data/cancer_corpus/leukemia_classification
python3 -m kaggle datasets download -d andrewmvd/leukemia-classification -p data/cancer_corpus/_dl --unzip
mkdir -p data/cancer_corpus/leukemia_classification
mv data/cancer_corpus/_dl/C-NMC_Leukemia/training_data data/cancer_corpus/leukemia_classification/training_data
rm -rf data/cancer_corpus/_dl                      # drops the unlabeled test/validation halves

# 4. run it
python3 run.py domain-control --out results_domain_control \
  --eval-splits balanced_test --feature-sets color_moments thumbnail
```

The console prints `domain-only best macro-F1: X` and writes
`results_domain_control/domain_control_report.json`.

## How to send results back (pick either)

- **Easiest:** open `results_domain_control/domain_control_report.json` and paste its contents
  back to us (it's a few KB of plain JSON). The script also prints it at the end — just copy
  that block.
- **Or:** send the `domain_control_results_*.zip` the script created (or zip the
  `results_domain_control/` folder yourself). It contains the report plus per-split
  `dataset_stats.json`. Nothing in it is large or sensitive (no images, no patient data —
  only aggregate metrics and class/source counts).

That's all we need. We'll read the `best_domain_only_macro_f1` and the per-class/per-source
breakdown from your machine and take it from there.

## What a correct run looks like (sanity check)
You should see something like:
```
Scoped to 3 active cancer classes ['Healthy', 'ALL', 'MDS']: kept N/N rows
  active cancer-class row counts: {'Healthy': ..., 'ALL': ..., 'MDS': ...}
...
Patient-balanced eval set: ... 3/3 classes present.
domain-only best macro-F1: 0.8xx
```
All three classes must be present. If `Healthy` count is only a few thousand and there's no
Matek contribution, double-check `MATEK_DIR` points at the cell-type folders.

## Troubleshooting
- **`domain-control` not found** → you have an older ECHO copy; get the current one from us.
- **`No images found under data/matek19`** → `MATEK_DIR` is one level too high or too low; it
  must reach the cell-type subfolders (`find -L data/matek19 -iname '*.tif*' | head` should list
  images).
- **Kaggle auth error** → export `KAGGLE_API_TOKEN` or place `~/.kaggle/kaggle.json`; then
  re-run (the script resumes and skips anything already downloaded).
- **Disk full during C-NMC** → free ~12 GB; the script keeps only the labeled training folds.
- **Re-running** → safe. Existing `data/matek19`, `data/mds_bone_marrow`, and the C-NMC folder
  are detected and reused; delete a folder to force a re-fetch.

## Optional, only if you want to go further (needs a GPU + time)
To also test the *suppressor* (does accuracy survive when color is removed), retrain with
`GRAYSCALE_INPUT=True` or `STAIN_ROBUST_AUGMENT=True` set in `src/config.py` and rerun the
normal training/eval. That's a full training run, not required for the number above — skip it
unless you have the compute handy.
