#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# ECHO domain-shortcut control — collaborator run script
#
# Runs the dataset-confound quantifier (`python run.py domain-control`) end to end:
# stages the three data sources into the layout the pipeline expects, runs the
# morphology-free baselines, and packages the small result file to send back.
#
# You provide: Matek-19 (you already have it) + a Kaggle API token (for C-NMC).
# The script fetches: MDS (open figshare download, no login) and C-NMC (Kaggle).
#
# No GPU and no trained model are needed — this only trains tiny scikit-learn
# classifiers on color/thumbnail features. See MATEK19GUIDE.md for full details.
# ---------------------------------------------------------------------------
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
DATA="$REPO/data"
OUT="$REPO/results_domain_control"
PY="${PYTHON:-python3}"

log(){ printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die(){ printf '\n\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# --- 0. sanity: updated repo with the domain-control command ----------------
log "Checking the ECHO code has the domain-control command"
$PY run.py domain-control --help >/dev/null 2>&1 \
  || die "This ECHO copy is missing 'domain-control'. Use the repo version that includes src/domain_control.py (ask the sender for the current working tree)."

# --- 1. Matek-19 (you provide it) -------------------------------------------
# Point MATEK_DIR at the folder that directly contains the cell-type subfolders
# (e.g. BAS/ EOS/ LYT/ MYB/ ...  or a single wrapper folder that contains them).
MATEK_DIR="${MATEK_DIR:-${1:-}}"
if [ -z "$MATEK_DIR" ]; then
  die "Set MATEK_DIR to your Matek-19 folder, e.g.:  MATEK_DIR=/path/to/matek19 ./run_domain_control.sh"
fi
[ -d "$MATEK_DIR" ] || die "MATEK_DIR '$MATEK_DIR' is not a directory."
mkdir -p "$DATA"
if [ ! -e "$DATA/matek19" ]; then
  log "Linking Matek-19 -> data/matek19"
  ln -sfn "$MATEK_DIR" "$DATA/matek19"
fi
n_matek=$(find -L "$DATA/matek19" -type f \( -iname '*.tif' -o -iname '*.tiff' -o -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) 2>/dev/null | wc -l | tr -d ' ')
[ "$n_matek" -gt 0 ] || die "No images found under data/matek19. Point MATEK_DIR at the folder containing the cell-type subfolders (BAS/, EOS/, ...)."
echo "  Matek-19 images visible: $n_matek"

# --- 2. MDS (open figshare download, no login) ------------------------------
if [ ! -d "$DATA/mds_bone_marrow" ] || [ "$(find "$DATA/mds_bone_marrow" -iname '*.jpeg' 2>/dev/null | head -1)" = "" ]; then
  log "Downloading MDS set (figshare, ~238 MB, no login)"
  curl -sSL -o "$DATA/mds.zip" "https://ndownloader.figshare.com/files/53444426"
  mkdir -p "$DATA/mds_bone_marrow"
  unzip -q -o "$DATA/mds.zip" -d "$DATA/mds_bone_marrow"
  rm -f "$DATA/mds.zip"
fi
echo "  MDS images: $(find "$DATA/mds_bone_marrow" -iname '*.jpeg' 2>/dev/null | wc -l | tr -d ' ')"

# --- 3. C-NMC (Kaggle; provides ALL + some Healthy) -------------------------
CNMC="$DATA/cancer_corpus/leukemia_classification"
if [ ! -d "$CNMC" ] || [ "$(find "$CNMC" -path '*/all/*' -iname '*.bmp' 2>/dev/null | head -1)" = "" ]; then
  log "Downloading C-NMC from Kaggle (~10 GB)"
  $PY -c "import kaggle" 2>/dev/null || $PY -m pip install --user -q kaggle
  # Auth: KAGGLE_API_TOKEN (new token) OR ~/.kaggle/kaggle.json (classic username+key).
  if [ -z "${KAGGLE_API_TOKEN:-}" ] && [ ! -f "$HOME/.kaggle/kaggle.json" ] && [ ! -f "$HOME/.kaggle/access_token" ]; then
    die "Kaggle credentials not found. Either 'export KAGGLE_API_TOKEN=<your token>' or place ~/.kaggle/kaggle.json (Kaggle -> Settings -> API -> Create New Token), then re-run."
  fi
  mkdir -p "$DATA/cancer_corpus"
  $PY -m kaggle datasets download -d andrewmvd/leukemia-classification -p "$DATA/cancer_corpus/_cnmc_dl" --unzip
  # Keep only the labeled training folds; drop the unlabeled test/validation (~3.7 GB).
  src_root="$(find "$DATA/cancer_corpus/_cnmc_dl" -maxdepth 2 -type d -name training_data | head -1)"
  [ -n "$src_root" ] || die "Could not find C-NMC training_data after download."
  mkdir -p "$CNMC"
  mv "$src_root" "$CNMC/training_data"
  rm -rf "$DATA/cancer_corpus/_cnmc_dl"
fi
echo "  C-NMC labeled: all=$(find "$CNMC" -path '*/all/*' -iname '*.bmp'|wc -l|tr -d ' ') hem=$(find "$CNMC" -path '*/hem/*' -iname '*.bmp'|wc -l|tr -d ' ')"

# --- 4. run the domain-shortcut control -------------------------------------
log "Running domain-control (morphology-free baselines on the balanced test split)"
$PY run.py domain-control --out "$OUT" --eval-splits balanced_test --feature-sets color_moments thumbnail

# --- 5. package results to send back ----------------------------------------
log "Packaging results"
report="$OUT/domain_control_report.json"
[ -f "$report" ] || die "No report produced at $report"
stamp="$(hostname 2>/dev/null | tr -cd 'A-Za-z0-9')_$(date +%Y%m%d_%H%M%S)"
bundle="$REPO/domain_control_results_${stamp}.zip"
( cd "$OUT/.." && zip -qr "$bundle" "$(basename "$OUT")" )
echo ""
echo "=================================================================="
echo "DONE. Send this file back:   $bundle"
echo "Or just copy-paste the JSON below to us:"
echo "------------------------------------------------------------------"
cat "$report"
echo ""
echo "------------------------------------------------------------------"
echo "Key number: best domain-only macro-F1 (see 'best_domain_only_macro_f1')."
echo "If it is near the model's ~0.9, class is largely predictable from acquisition"
echo "domain; if well below, the crude shortcut does not explain the accuracy."
echo "=================================================================="
