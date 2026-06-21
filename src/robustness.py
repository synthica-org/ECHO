"""Robustness stress tests under controlled image degradations.

Reviewers asked how the model behaves under blur, noise, colour variation,
scanner/compression artefacts, and magnification changes. Each perturbation is
applied at increasing severity to the (already normalised) test batch, and the
accuracy / macro-F1 degradation curve is recorded and plotted.

The perturbations operate on the de-normalised image so the severities have an
intuitive physical meaning, then re-normalise before the forward pass.
"""

import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score

from .config import Config
from .data import IMAGENET_MEAN, IMAGENET_STD

_MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


def _to_image(x):
    return (x.cpu() * _STD + _MEAN).clamp(0, 1)


def _to_norm(img):
    return (img - _MEAN) / _STD


def _gaussian_blur(img, severity):
    k = int(2 * round(severity) + 1)
    if k <= 1:
        return img
    coords = torch.arange(k) - k // 2
    g = torch.exp(-(coords ** 2) / (2 * (severity ** 2) + 1e-6))
    g = (g / g.sum()).to(img.dtype)
    kernel = (g[:, None] * g[None, :]).view(1, 1, k, k).repeat(3, 1, 1, 1)
    return F.conv2d(img, kernel, padding=k // 2, groups=3).clamp(0, 1)


def _gaussian_noise(img, severity):
    return (img + torch.randn_like(img) * severity).clamp(0, 1)


def _color_shift(img, severity):
    factor = 1.0 + severity * torch.tensor([1.0, -0.5, 0.5]).view(1, 3, 1, 1)
    return (img * factor).clamp(0, 1)


def _jpeg_like(img, severity):
    # Cheap blocky-compression proxy: downsample then upsample in fixed blocks.
    levels = max(2, int(round(256 / (1 + severity * 40))))
    return (torch.round(img * (levels - 1)) / (levels - 1)).clamp(0, 1)


def _magnification(img, severity):
    h, w = img.shape[-2:]
    scale = 1.0 + severity
    new = max(8, int(h / scale))
    down = F.interpolate(img, size=(new, new), mode="bilinear", align_corners=False)
    return F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False).clamp(0, 1)


PERTURBATIONS = {
    "blur": (_gaussian_blur, [0.0, 1.0, 2.0, 3.0, 4.0]),
    "noise": (_gaussian_noise, [0.0, 0.05, 0.1, 0.2, 0.3]),
    "color": (_color_shift, [0.0, 0.1, 0.2, 0.3, 0.4]),
    "jpeg": (_jpeg_like, [0.0, 0.25, 0.5, 0.75, 1.0]),
    "magnification": (_magnification, [0.0, 0.25, 0.5, 0.75, 1.0]),
}


@torch.no_grad()
def evaluate_under(model, loader, config: Config, fn, severity, max_batches=None):
    device = config.DEVICE
    model.eval()
    preds, labels = [], []
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        images = batch["image"]
        perturbed = _to_norm(fn(_to_image(images), severity)).to(device)
        out = model(perturbed)
        logits = out["cancer_logits"] if isinstance(out, dict) else out
        preds.extend(logits.argmax(1).cpu().numpy())
        labels.extend(batch["cancer"].numpy())
    return accuracy_score(labels, preds), f1_score(labels, preds, average="macro", zero_division=0)


def run_robustness(model, loader, config: Config, max_batches=16):
    config.create_dirs()
    model = model.to(config.DEVICE)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for name, (fn, severities) in PERTURBATIONS.items():
        accs, f1s = [], []
        for sev in severities:
            acc, f1 = evaluate_under(model, loader, config, fn, sev, max_batches)
            accs.append(acc)
            f1s.append(f1)
            rows.append({"perturbation": name, "severity": sev, "accuracy": acc, "macro_f1": f1})
        axes[0].plot(severities, accs, marker="o", label=name)
        axes[1].plot(severities, f1s, marker="o", label=name)
    axes[0].set_title("Accuracy vs severity"); axes[0].set_xlabel("severity"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].set_title("Macro-F1 vs severity"); axes[1].set_xlabel("severity"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.suptitle("Robustness to image degradations", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, "robustness_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(config.METRICS_DIR, "robustness_metrics.csv"), index=False)
    print("Saved robustness_curves.png and robustness_metrics.csv")
    return df
