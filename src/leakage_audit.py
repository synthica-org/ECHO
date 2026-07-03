"""Leakage audit for the auxiliary tasks (Option 2).

The auxiliary labels are derived from cancer subtype in ``src/labels.py``:
``get_severity(cell_type, cancer_label)`` and ``get_prognosis(cancer_label, severity)``
both take the cancer label as an argument, so severity and prognosis are, by
construction, deterministic functions of subtype -- any "contribution" claim on them
would be circular. BMP and hematopoiesis stage are keyed off the same cell type that
produces the cancer label, so whether they are *also* just subtype relabeled is an
empirical question answered by the conditional entropy H(aux | subtype):

* H(aux | subtype) ~= 0  -> the aux task carries no information beyond subtype; it is
  subtype relabeled and the contribution claim is void (derived_from_subtype = True).
* H(aux | subtype)  > 0  -> the aux task is not a function of subtype and is eligible
  for the contribution claim (derived_from_subtype = False).
"""

from collections import Counter
from math import log2
from typing import Dict, Iterable

import numpy as np


# Auxiliary task -> dataframe column holding its integer label.
AUX_TASK_COLUMNS = {
    "severity": "severity",
    "prognosis": "prognosis",
    "hema_stage": "hema_stage",
    "bmp": "bmp_label",
}

# Tasks that are computed *from* the cancer label in src/labels.py and are therefore
# derived-from-subtype by definition, independent of the measured conditional entropy.
DEFINITIONALLY_DERIVED = {"severity", "prognosis"}

# Conditional entropy (in bits) below this threshold is treated as effectively zero.
ZERO_ENTROPY_EPS = 1e-6


def _entropy_bits(counts: Iterable[int]) -> float:
    counts = [c for c in counts if c > 0]
    total = sum(counts)
    if total == 0:
        return 0.0
    h = 0.0
    for c in counts:
        p = c / total
        h -= p * log2(p)
    return h


def conditional_entropy_bits(aux: np.ndarray, subtype: np.ndarray) -> float:
    """H(aux | subtype) in bits, estimated from empirical joint counts."""
    aux = np.asarray(aux)
    subtype = np.asarray(subtype)
    n = len(aux)
    if n == 0:
        return 0.0
    h = 0.0
    for c in np.unique(subtype):
        mask = subtype == c
        weight = int(mask.sum()) / n
        h += weight * _entropy_bits(Counter(aux[mask].tolist()).values())
    return float(h)


def audit_label_independence(dataframe, subtype_column: str = "cancer_label") -> Dict:
    """Per-auxiliary-task leakage audit.

    For each aux task, reports H(aux | subtype) in bits and a ``derived_from_subtype``
    boolean. Severity and prognosis are flagged derived-from-subtype by construction;
    BMP and hema-stage are flagged only when their conditional entropy is ~0.
    Only tasks with ``derived_from_subtype=False`` are eligible for a contribution
    claim (and still require a passing significance test downstream).
    """
    subtype = np.asarray(dataframe[subtype_column])
    n = int(len(subtype))
    tasks: Dict[str, Dict] = {}
    for task, column in AUX_TASK_COLUMNS.items():
        if column not in getattr(dataframe, "columns", []):
            tasks[task] = {
                "column": column,
                "available": False,
                "derived_from_subtype": task in DEFINITIONALLY_DERIVED,
            }
            continue
        aux = np.asarray(dataframe[column])
        h_cond = conditional_entropy_bits(aux, subtype)
        if task in DEFINITIONALLY_DERIVED:
            derived = True
            reason = "computed from cancer_label in src/labels.py"
        else:
            derived = bool(h_cond <= ZERO_ENTROPY_EPS)
            reason = (
                "H(aux|subtype) ~= 0: subtype relabeled"
                if derived
                else "H(aux|subtype) > 0: carries information beyond subtype"
            )
        tasks[task] = {
            "column": column,
            "available": True,
            "conditional_entropy_bits": round(h_cond, 6),
            "n_aux_classes_observed": int(len(np.unique(aux))),
            "derived_from_subtype": derived,
            "reason": reason,
            "eligible_for_contribution_claim": (not derived),
        }
    return {
        "subtype_column": subtype_column,
        "n_rows": n,
        "zero_entropy_threshold_bits": ZERO_ENTROPY_EPS,
        "entropy_units": "bits",
        "tasks": tasks,
        "eligible_tasks": sorted(
            t for t, info in tasks.items()
            if info.get("eligible_for_contribution_claim")
        ),
    }
