import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation_visuals import (
    class_frequency_counts,
    compute_probability_metrics,
    validate_probability_frame,
)


def test_probability_metrics_multiclass_auroc_and_f1():
    df = pd.DataFrame(
        {
            "prob_A": [0.9, 0.1, 0.1, 0.2],
            "prob_B": [0.05, 0.8, 0.2, 0.6],
            "prob_C": [0.05, 0.1, 0.7, 0.2],
            "true_label": [0, 1, 2, 1],
            "predicted": [0, 1, 2, 1],
        }
    )

    metrics = compute_probability_metrics(df, [0, 1, 2])

    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["auroc_ovr_macro"] == 1.0


def test_frequency_counts_include_missing_classes_as_zero():
    df = pd.DataFrame(
        {
            "true_label": [0, 0, 1],
            "predicted": [0, 1, 1],
        }
    )

    counts = class_frequency_counts(df, ["A", "B", "C"], "model_x", "eval")
    missing = counts[counts["class_name"] == "C"].iloc[0]

    assert int(missing["ground_truth_count"]) == 0
    assert int(missing["predicted_count"]) == 0
    assert set(counts["epoch_scope"]) == {"final_eval_only"}


def test_probability_validation_catches_bad_schema():
    df = pd.DataFrame({"prob_A": [0.4], "true_label": [0]})

    errors, warnings = validate_probability_frame(df)

    assert any("predicted" in error for error in errors)
    assert warnings
