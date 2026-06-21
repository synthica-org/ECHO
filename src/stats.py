"""Confidence intervals and significance tests.

These are the tools the reviewer asked for under "Statistical Rigor": every
headline number should come with an interval, and architecture comparisons should
be backed by a significance test rather than a single point estimate.
"""

from typing import Callable, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score


def wilson_interval(successes: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion (good for small n)."""
    if n == 0:
        return (0.0, 0.0)
    from scipy.stats import norm

    z = norm.ppf(1 - alpha / 2)
    p = successes / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """Percentile bootstrap CI for any (y_true, y_pred) -> scalar metric."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = float(metric_fn(y_true, y_pred))
    if n == 0:
        return {"point": 0.0, "lower": 0.0, "upper": 0.0, "n": 0}
    samples = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, n)
        samples[i] = metric_fn(y_true[idx], y_pred[idx])
    lower = float(np.percentile(samples, 100 * alpha / 2))
    upper = float(np.percentile(samples, 100 * (1 - alpha / 2)))
    return {"point": point, "lower": lower, "upper": upper, "n": int(n)}


def headline_metrics_with_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """Accuracy, macro-F1 and balanced accuracy, each with a bootstrap CI."""
    def acc(a, b):
        return accuracy_score(a, b)

    def macro_f1(a, b):
        return f1_score(a, b, average="macro", zero_division=0)

    def bal_acc(a, b):
        return balanced_accuracy_score(a, b)

    return {
        "accuracy": bootstrap_metric(y_true, y_pred, acc, n_resamples, alpha, seed),
        "macro_f1": bootstrap_metric(y_true, y_pred, macro_f1, n_resamples, alpha, seed),
        "balanced_accuracy": bootstrap_metric(y_true, y_pred, bal_acc, n_resamples, alpha, seed),
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """McNemar's test comparing two classifiers on the same samples.

    Uses the exact binomial test on discordant pairs, which is valid for the small
    discordant counts common in this setting.
    """
    from scipy.stats import binomtest

    y_true = np.asarray(y_true)
    correct_a = np.asarray(pred_a) == y_true
    correct_b = np.asarray(pred_b) == y_true
    b = int(np.sum(correct_a & ~correct_b))   # A right, B wrong
    c = int(np.sum(~correct_a & correct_b))   # A wrong, B right
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0, "note": "no discordant pairs"}
    p = binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue
    return {"b": b, "c": c, "p_value": float(p)}


def format_ci(entry: dict) -> str:
    return f"{entry['point']:.4f} [{entry['lower']:.4f}, {entry['upper']:.4f}]"
