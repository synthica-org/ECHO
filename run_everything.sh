#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# End-to-end experiment driver for the 4-class inverse diagnosis paper.
#
# Runs, in order and RESUMABLY (safe to re-run after a Colab disconnect):
#   1. full50-suite  : 4 diagnostic variants + CNN baselines + fast-ML + throughput
#   2. C1..C7        : paper experiments off the trained "full" checkpoint
#   3. C3 seeds      : multi-seed stability (the long pole; trim SEEDS if short on time)
#   4. category-c audit : paper-readiness check across C1..C7
#
# Each stage writes a <stage>.done sentinel; re-running skips finished stages.
# full50-suite is ALSO internally resumable (per-variant / per-baseline caches).
#
# Override anything via env vars, e.g.:
#   EPOCHS=50 IMG=224 BATCH=32 EVAL_SPLIT=balanced_test SEEDS="42 43 44" bash run_everything.sh
# ---------------------------------------------------------------------------
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

PY="${PY:-python}"
EPOCHS="${EPOCHS:-50}"                 # upper bound; early stopping (patience 8) usually stops sooner
IMG="${IMG:-224}"
BATCH="${BATCH:-32}"
WORKERS="${WORKERS:-2}"                # Colab: 2 is safe; -1 auto-detects
EVAL_SPLIT="${EVAL_SPLIT:-balanced_test}"
SEEDS="${SEEDS:-42 43 44}"            # C3 seeds; each is a full training. "42" = fastest, "42 43 44 45 46" = strongest
RESULT_ROOT="${RESULT_ROOT:-$REPO_DIR/results_full50}"
CKPT="$RESULT_ROOT/models/diagnostic/full/best_model.pth"
PAPER_OUT="$RESULT_ROOT/paper"
LOG_DIR="$RESULT_ROOT/logs"
DONE_DIR="$RESULT_ROOT/.done"
mkdir -p "$LOG_DIR" "$DONE_DIR" "$PAPER_OUT"

ts() { date "+%Y-%m-%d %H:%M:%S"; }

# run_stage <name> <cmd...>  -- skips if <name>.done exists; logs; records completion.
run_stage() {
  local name="$1"; shift
  local sentinel="$DONE_DIR/$name.done"
  local log="$LOG_DIR/$name.log"
  if [[ -f "$sentinel" ]]; then
    echo "[$(ts)] [skip] $name (already done)"
    return 0
  fi
  echo "[$(ts)] [run ] $name  ->  $log"
  if "$@" >>"$log" 2>&1; then
    touch "$sentinel"
    echo "[$(ts)] [ok  ] $name"
  else
    echo "[$(ts)] [FAIL] $name  (see $log). Continuing to next stage."
    return 1
  fi
}

echo "=================================================================="
echo " Experiment driver | epochs<=$EPOCHS img=$IMG batch=$BATCH split=$EVAL_SPLIT"
echo " results -> $RESULT_ROOT"
echo "=================================================================="

# ---- 1. Core suite: variants + baselines + fast-ML + throughput -----------
run_stage full50 \
  "$PY" run.py full50-suite \
    --epochs "$EPOCHS" --image-size "$IMG" --batch-size "$BATCH" \
    --workers "$WORKERS" --eval-split "$EVAL_SPLIT"

if [[ ! -f "$CKPT" ]]; then
  echo "[$(ts)] ERROR: trained checkpoint not found at $CKPT"
  echo "  full50 must produce the 'full' variant before C1..C7 can run. Fix and re-run."
  exit 1
fi

# ---- 2. Paper experiments C1..C7 off the full checkpoint ------------------
CBASE=( --checkpoint "$CKPT" --eval-split "$EVAL_SPLIT" --image-size "$IMG" --workers "$WORKERS" )

run_stage c1_metrics   "$PY" run.py paper-c1-seven-class "${CBASE[@]}" --batch-size "$BATCH" --out "$PAPER_OUT/c1"
run_stage c2_ablation  "$PY" run.py paper-c2-ablation    "${CBASE[@]}" --batch-size "$BATCH" --out "$PAPER_OUT/c2"
run_stage c4_calibration "$PY" run.py paper-c4-calibration "${CBASE[@]}" --batch-size "$BATCH" --out "$PAPER_OUT/c4"
run_stage c5_latent    "$PY" run.py paper-c5-latent      "${CBASE[@]}" --batch-size "$BATCH" --out "$PAPER_OUT/c5"
run_stage c6_robustness "$PY" run.py paper-c6-robustness "${CBASE[@]}" --batch-size "$BATCH" --out "$PAPER_OUT/c6"
run_stage c7_gradcam   "$PY" run.py paper-c7-gradcam     "${CBASE[@]}" --batch-size 16       --out "$PAPER_OUT/c7"

# ---- 3. C3 multi-seed stability (the long pole) --------------------------
SEED_DIRS=()
for s in $SEEDS; do
  sd="$REPO_DIR/results_seed$s"
  SEED_DIRS+=( "$sd" )
  run_stage "c3_train_seed$s" \
    "$PY" run.py paper-c3-train-seed --seed "$s" --out "$sd" \
      --epochs "$EPOCHS" --image-size "$IMG" --batch-size "$BATCH" \
      --workers "$WORKERS" --eval-split "$EVAL_SPLIT"
done
run_stage c3_aggregate "$PY" run.py paper-c3-seeds --out "$PAPER_OUT/c3" --seed-results "${SEED_DIRS[@]}"

# ---- 4. Category-C paper-readiness audit ---------------------------------
run_stage c_audit "$PY" run.py paper-category-c-audit \
  --out "$PAPER_OUT/category_c" \
  --c1-dir "$PAPER_OUT/c1" --c2-dir "$PAPER_OUT/c2" --c3-dir "$PAPER_OUT/c3" \
  --c4-dir "$PAPER_OUT/c4" --c5-dir "$PAPER_OUT/c5"

echo "=================================================================="
echo "[$(ts)] DONE. Key outputs:"
echo "  comparison table : $RESULT_ROOT/metrics/full50_summary.csv"
echo "  paper experiments: $PAPER_OUT/{c1..c7,c3,category_c}"
echo "  logs             : $LOG_DIR"
echo "=================================================================="
