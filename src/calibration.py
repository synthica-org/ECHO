"""Calibration: expected calibration error and temperature scaling.

This directly addresses the "100% accuracy vs 0.584 confidence, ECE 0.42"
discrepancy. The earlier pipeline standardised each ensemble logit to zero mean /
unit variance before the softmax, which flattens the probability vector and
guarantees low confidence regardless of correctness. That step is gone. What
remains is a principled post-hoc fix: fit a single temperature on the validation
logits (Guo et al., "On Calibration of Modern Neural Networks", ICML 2017) and
report ECE before and after.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_ece(probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error with equal-width confidence bins."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = (predicted == labels).astype(float)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidence > bin_edges[i]) & (confidence <= bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / len(labels)) * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def prediction_entropy(probabilities: np.ndarray) -> float:
    from scipy.stats import entropy

    return float(entropy(probabilities, axis=1).mean())


class TemperatureScaler(nn.Module):
    """Single-parameter temperature scaling fitted by minimising val NLL."""

    def __init__(self):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / torch.exp(self.log_temperature)

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 200):
        """Optimise temperature on held-out (validation) logits."""
        logits = logits.detach()
        labels = labels.detach()
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.05, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        return self.temperature


def calibration_report(
    logits: np.ndarray,
    labels: np.ndarray,
    val_logits: np.ndarray = None,
    val_labels: np.ndarray = None,
    n_bins: int = 15,
) -> dict:
    """ECE before and after temperature scaling.

    Temperature is fitted on (val_logits, val_labels) if supplied, otherwise on the
    same set (less ideal but still informative). The fitted temperature is then
    applied to ``logits``.
    """
    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    probs_before = F.softmax(logits_t, dim=1).numpy()
    ece_before = compute_ece(probs_before, labels, n_bins)

    scaler = TemperatureScaler()
    fit_logits = torch.as_tensor(
        val_logits if val_logits is not None else logits, dtype=torch.float32
    )
    fit_labels = torch.as_tensor(
        val_labels if val_labels is not None else labels, dtype=torch.long
    )
    temperature = scaler.fit(fit_logits, fit_labels)

    probs_after = F.softmax(scaler(logits_t), dim=1).detach().numpy()
    ece_after = compute_ece(probs_after, labels, n_bins)

    return {
        "temperature": temperature,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "mean_confidence_before": float(probs_before.max(axis=1).mean()),
        "mean_confidence_after": float(probs_after.max(axis=1).mean()),
        "probs_before": probs_before,
        "probs_after": probs_after,
    }


def plot_reliability(probabilities, labels, save_path, n_bins=15, title_suffix=""):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = (predicted == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    bin_acc, bin_conf = [], []
    for i in range(n_bins):
        mask = (confidence > bins[i]) & (confidence <= bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc.append(correct[mask].mean())
        bin_conf.append(confidence[mask].mean())

    ax1.bar(bin_conf, bin_acc, width=1 / n_bins, alpha=0.7, color="steelblue",
            edgecolor="black", label="model")
    ax1.plot([0, 1], [0, 1], "r--", label="perfect calibration")
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Fraction Correct")
    ax1.set_title(f"Reliability Diagram {title_suffix}")
    ax1.legend()

    ax2.hist(confidence, bins=min(50, max(5, len(np.unique(confidence)))), alpha=0.7, color="steelblue", edgecolor="black")
    ax2.axvline(confidence.mean(), color="red", linestyle="--",
                label=f"avg={confidence.mean():.3f}")
    ax2.set_xlabel("Confidence")
    ax2.set_ylabel("Count")
    ax2.set_title(f"Confidence Distribution {title_suffix}")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def overfitting_score(train_acc, val_acc, train_loss, val_loss) -> float:
    acc_gap = max(0.0, train_acc - val_acc)
    loss_gap = max(0.0, val_loss - train_loss) / max(train_loss, 1e-6)
    return min(1.0, (acc_gap * 2 + loss_gap) / 3)
