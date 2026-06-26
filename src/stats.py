from typing import Callable, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score


def wilson_interval(successes: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    from scipy.stats import norm

    z = norm.ppf(1 - alpha / 2)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        return {"point": 0.0, "lower": 0.0, "upper": 0.0, "n": 0}
    point = float(metric_fn(y_true, y_pred))
    n_resamples = max(int(n_resamples), 1)
    samples = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, n)
        samples[i] = metric_fn(y_true[idx], y_pred[idx])
    lower = float(np.percentile(samples, 100 * alpha / 2))
    upper = float(np.percentile(samples, 100 * (1 - alpha / 2)))
    return {"point": point, "lower": lower, "upper": upper, "n": int(n)}


def metrics_with_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    labels=None,
) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        label_ids = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    else:
        label_ids = list(labels)

    def acc(a, b):
        return accuracy_score(a, b)

    def macro_f1(a, b):
        return f1_score(a, b, labels=label_ids, average="macro", zero_division=0)

    def bal_acc(a, b):
        return recall_score(a, b, labels=label_ids, average="macro", zero_division=0)

    return {
        "accuracy": bootstrap_metric(y_true, y_pred, acc, n_resamples, alpha, seed),
        "macro_f1": bootstrap_metric(
            y_true, y_pred, macro_f1, n_resamples, alpha, seed
        ),
        "balanced_accuracy": bootstrap_metric(
            y_true, y_pred, bal_acc, n_resamples, alpha, seed
        ),
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    from scipy.stats import binomtest

    y_true = np.asarray(y_true)
    correct_a = np.asarray(pred_a) == y_true
    correct_b = np.asarray(pred_b) == y_true
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0, "note": "no discordant pairs"}
    p = binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue
    return {"b": b, "c": c, "p_value": float(p)}


headline_metrics_with_ci = metrics_with_ci


def format_ci(entry: dict) -> str:
    return f"{entry['point']:.4f} [{entry['lower']:.4f}, {entry['upper']:.4f}]"
