"""Explainability: Grad-CAM saliency and optional SHAP attribution.

A self-contained Grad-CAM is implemented here (no third-party dependency) so the
pipeline can highlight which parts of a cell drive a prediction. SHAP is wired in
behind a lazy import and degrades gracefully when the package is absent.
"""

import os

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import Config
from .data import IMAGENET_MEAN, IMAGENET_STD


def _denormalise(image_tensor):
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = image_tensor.cpu() * std + mean
    return img.clamp(0, 1).permute(1, 2, 0).numpy()


class GradCAM:
    """Gradient-weighted class activation mapping for a chosen conv layer."""

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, images, class_idx=None):
        self.model.eval()
        out = self.model(images)
        logits = out["cancer_logits"] if isinstance(out, dict) else out
        if class_idx is None:
            class_idx = logits.argmax(dim=1)
        score = logits.gather(1, class_idx.view(-1, 1)).sum()
        self.model.zero_grad()
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1))
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam.cpu().numpy(), class_idx.cpu().numpy()


def _resolve_target_layer(model):
    """Pick the last conv block of whichever CNN branch the model exposes."""
    if hasattr(model, "cnn"):
        return model.cnn.backbone.features[-1]
    if hasattr(model, "features"):
        return model.features[-1]
    raise ValueError("could not locate a conv target layer for Grad-CAM")


def run_gradcam(model, loader, config: Config, n_images=12):
    """Save a grid of Grad-CAM overlays for a handful of test images."""
    config.create_dirs()
    device = config.DEVICE
    model = model.to(device)
    cam = GradCAM(model, _resolve_target_layer(model))

    batch = next(iter(loader))
    images = batch["image"][:n_images].to(device)
    labels = batch["cancer"][:n_images]
    heatmaps, pred_classes = cam(images, class_idx=None)

    cols = 4
    rows = int(np.ceil(n_images / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.array(axes).flatten()
    for i in range(n_images):
        base = _denormalise(images[i])
        hm = heatmaps[i]
        hm_resized = np.array(
            torch.nn.functional.interpolate(
                torch.tensor(hm)[None, None], size=base.shape[:2], mode="bilinear",
                align_corners=False)[0, 0]
        )
        axes[i].imshow(base)
        axes[i].imshow(hm_resized, cmap="jet", alpha=0.45)
        axes[i].set_title(
            f"pred={config.CANCER_CLASSES[pred_classes[i]]}\ntrue={config.CANCER_CLASSES[int(labels[i])]}",
            fontsize=9)
        axes[i].axis("off")
    for j in range(n_images, len(axes)):
        axes[j].axis("off")
    plt.suptitle("Grad-CAM: morphological regions driving the prediction", fontweight="bold")
    plt.tight_layout()
    path = os.path.join(config.PLOTS_DIR, "gradcam_overlays.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")
    return path


def run_shap(model, loader, config: Config, n_background=32, n_explain=8):
    """Optional SHAP attribution; no-op with a message if SHAP is unavailable."""
    try:
        import shap
    except Exception:
        print("[explain] shap not installed; skipping SHAP attribution "
              "(`pip install shap`). Grad-CAM still ran.")
        return None

    device = config.DEVICE
    model = model.to(device).eval()
    batch = next(iter(loader))
    images = batch["image"].to(device)
    background = images[:n_background]

    class _Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x)["cancer_logits"]

    explainer = shap.GradientExplainer(_Wrap(model), background)
    shap_values = explainer.shap_values(images[:n_explain])
    path = os.path.join(config.PLOTS_DIR, "shap_summary.png")
    shap.image_plot(shap_values, images[:n_explain].cpu().numpy(), show=False)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")
    return path
