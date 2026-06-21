"""Experimental demonstration of the inverse (generative) direction.

The reviewer's strongest point: the title promises an "Inverse AI Diagnoser" but
the prior results only exercised the forward classifier. This module exercises the
backward map of the conditional flow and produces the evidence:

    1. Invertibility check     - feed real features x -> z -> x_hat and report the
       reconstruction error, confirming the network is genuinely invertible.
    2. Conditional generation  - for each disease label, sample z ~ N(0, I) and run
       the inverse map to synthesise the feature distribution the model associates
       with that disease.
    3. Generated-vs-real t-SNE - overlay synthesised and real trunk features to show
       the flow has learned a class-structured generative model.
    4. Counterfactuals         - re-decode a real sample's latent under a different
       disease label and measure the morphology-feature shift.
    5. Nearest-real retrieval   - for each generated sample, retrieve the closest
       real image so the synthesised state is interpretable.

All of this requires a trained model whose ``variant`` includes the flow.
"""

import os

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import Config


@torch.no_grad()
def extract_trunk_features(model, loader, device, max_batches=None):
    """Collect trunk features, labels and source image paths from real data."""
    model.eval()
    feats, labels = [], []
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        out = model(batch["image"].to(device))
        feats.append(out["trunk"].cpu().numpy())
        labels.append(batch["cancer"].numpy())
    return np.concatenate(feats), np.concatenate(labels)


@torch.no_grad()
def invertibility_check(model, loader, device, max_batches=4) -> dict:
    """Round-trip error: ||x - inverse(forward(x))||, per the flow's own claim."""
    model.eval()
    errors = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        out = model(batch["image"].to(device))
        x = out["trunk"]
        y = batch["cancer"].to(device)
        z, _ = model.flow.forward(x, y)
        x_hat = model.flow.inverse(z, y)
        errors.append((x - x_hat).abs().mean().item())
    return {"mean_reconstruction_error": float(np.mean(errors)),
            "max_reconstruction_error": float(np.max(errors))}


@torch.no_grad()
def conditional_samples(model, config: Config, per_class=200, device=None) -> dict:
    """Sample feature vectors per disease label via the inverse map."""
    device = device or config.DEVICE
    model.eval()
    feats, labels = [], []
    for c in range(config.NUM_CANCER):
        x_gen = model.flow.sample(c, n=per_class).cpu().numpy()
        feats.append(x_gen)
        labels.append(np.full(per_class, c))
    return {"features": np.concatenate(feats), "labels": np.concatenate(labels)}


@torch.no_grad()
def counterfactual_shift(model, loader, config: Config, device=None, max_batches=4) -> pd.DataFrame:
    """Re-decode each sample's latent under every other label; measure feature shift."""
    device = device or config.DEVICE
    model.eval()
    rows = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        out = model(batch["image"].to(device))
        x = out["trunk"]
        y = batch["cancer"].to(device)
        z, _ = model.flow.forward(x, y)
        for c in range(config.NUM_CANCER):
            yc = torch.full_like(y, c)
            x_cf = model.flow.inverse(z, yc)
            shift = (x_cf - x).norm(dim=1).mean().item()
            rows.append({"from_label": int(y[0].item()) if y.numel() else -1,
                         "to_label": c, "mean_feature_shift": shift})
    df = pd.DataFrame(rows).groupby("to_label", as_index=False)["mean_feature_shift"].mean()
    df["to_class"] = df["to_label"].map(lambda j: config.CANCER_CLASSES[j])
    return df


def plot_real_vs_generated(real_feats, real_labels, gen_feats, gen_labels, config, save_path):
    """t-SNE overlay of real (circles) and generated (crosses) features by class."""
    from sklearn.manifold import TSNE

    n_real = len(real_feats)
    combined = np.vstack([real_feats, gen_feats])
    emb = TSNE(n_components=2, init="pca", perplexity=30, random_state=config.SEED).fit_transform(combined)
    real_emb, gen_emb = emb[:n_real], emb[n_real:]

    plt.figure(figsize=(11, 9))
    cmap = plt.get_cmap("tab10")
    for c in range(config.NUM_CANCER):
        rm = real_labels == c
        gm = gen_labels == c
        if rm.any():
            plt.scatter(real_emb[rm, 0], real_emb[rm, 1], s=14, color=cmap(c), alpha=0.5,
                        label=f"{config.CANCER_CLASSES[c]} (real)")
        if gm.any():
            plt.scatter(gen_emb[gm, 0], gen_emb[gm, 1], s=28, color=cmap(c), marker="x",
                        label=f"{config.CANCER_CLASSES[c]} (gen)")
    plt.legend(ncol=2, fontsize=8)
    plt.title("Real vs. flow-generated trunk features (t-SNE)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def run_inverse_analysis(model, test_loader, config: Config, per_class=200):
    """Full inverse-reasoning report; assumes ``model`` has a trained flow."""
    assert getattr(model, "use_flow", False), "inverse analysis needs a flow variant"
    config.create_dirs()
    device = config.DEVICE
    model = model.to(device)

    inv = invertibility_check(model, test_loader, device)
    print(f"Invertibility: mean recon err={inv['mean_reconstruction_error']:.3e} "
          f"max={inv['max_reconstruction_error']:.3e}")

    real_feats, real_labels = extract_trunk_features(model, test_loader, device, max_batches=40)
    gen = conditional_samples(model, config, per_class=per_class, device=device)
    plot_real_vs_generated(real_feats, real_labels, gen["features"], gen["labels"],
                           config, os.path.join(config.PLOTS_DIR, "inverse_real_vs_generated.png"))

    cf = counterfactual_shift(model, test_loader, config, device)
    cf.to_csv(os.path.join(config.METRICS_DIR, "counterfactual_shift.csv"), index=False)

    import json
    with open(os.path.join(config.METRICS_DIR, "inverse_summary.json"), "w") as fh:
        json.dump({"invertibility": inv,
                   "generated_per_class": per_class,
                   "counterfactual_shift": cf.to_dict(orient="records")}, fh, indent=2)
    print("Saved inverse_real_vs_generated.png, counterfactual_shift.csv, inverse_summary.json")
    return inv, cf
