#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# ECHO paired / source-robustness experiments (see PAIRED_EXPERIMENTS_GUIDE.md).
#
# Runs, on the SAME seeded split:
#   A model (color)      C model (grayscale)      [E model (stain-aug), if WITH_STAIN=1]
#   B shortcut (color)   D shortcut (grayscale)
# then collects the balanced-test macro-F1 of each into one comparison table.
#
# Needs a GPU and the datasets already staged in data/ (run ./run_domain_control.sh first
# if they are not). The two model trainings are the compute-heavy part (~1-2 h each on a
# modern GPU); the two shortcut runs take minutes.
# ---------------------------------------------------------------------------
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$REPO"
PY="${PYTHON:-python3}"
log(){ printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die(){ printf '\n\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

for d in matek19 cancer_corpus/leukemia_classification mds_bone_marrow; do
  [ -e "data/$d" ] || die "data/$d missing. Run ./run_domain_control.sh first to stage the datasets."
done
$PY run.py domain-control --help >/dev/null 2>&1 || die "This ECHO copy predates the experiment flags; get the current one."

# B, D: shortcut controls (fast)
log "B: domain-shortcut control (color)"
$PY run.py domain-control --out results_dc_color --eval-splits balanced_test
log "D: domain-shortcut control (grayscale)"
$PY run.py domain-control --out results_dc_gray --eval-splits balanced_test --grayscale

# A, C, (E): model trainings (slow)
log "A: full model (color) -- this trains the network, ~1-2 h"
$PY run.py train --out results_model_color
log "C: full model (grayscale) -- ~1-2 h"
$PY run.py train --out results_model_gray --grayscale-input
if [ "${WITH_STAIN:-0}" = "1" ]; then
  log "E: full model (stain-robust augment) -- ~1-2 h"
  $PY run.py train --out results_model_stain --stain-robust-augment
fi

# Collect
log "Collecting balanced-test macro-F1 into a comparison table"
$PY - <<'PY'
import json, os
def model_f1(d):
    p=os.path.join(d,"metrics","final_summary.json")
    if not os.path.exists(p): return None
    s=json.load(open(p))
    for k in ("balanced_test","macro_f1","cancer_macro_f1"):
        v=s.get(k)
        if isinstance(v,dict) and "macro_f1" in v: return v["macro_f1"]
        if isinstance(v,(int,float)): return v
    # fall back: search nested
    def walk(o):
        if isinstance(o,dict):
            for kk,vv in o.items():
                if kk=="macro_f1" and isinstance(vv,(int,float)): return vv
                r=walk(vv)
                if r is not None: return r
        return None
    return walk(s)
def dc_f1(d):
    p=os.path.join(d,"domain_control_report.json")
    return json.load(open(p)).get("best_domain_only_macro_f1") if os.path.exists(p) else None
def fmt(x): return f"{x:.3f}" if isinstance(x,(int,float)) else " n/a "
rows=[("Color",       model_f1("results_model_color"), dc_f1("results_dc_color")),
      ("Grayscale",   model_f1("results_model_gray"),  dc_f1("results_dc_gray"))]
if os.path.isdir("results_model_stain"):
    rows.append(("Stain-aug", model_f1("results_model_stain"), None))
print("\n  Setting     | Full model | Morphology-free shortcut")
print("  ------------|------------|-------------------------")
for name,m,d in rows:
    print(f"  {name:11s} |   {fmt(m)}  |   {fmt(d)}")
json.dump({"paired_results":[{"setting":n,"model_macro_f1":m,"shortcut_macro_f1":d} for n,m,d in rows]},
          open("paired_results_summary.json","w"), indent=2)
print("\n  wrote paired_results_summary.json")
PY

echo ""
echo "Send back paired_results_summary.json (or the table above)."
echo "zip -qr paired_results.zip results_model_*/metrics results_dc_*/*.json paired_results_summary.json"
