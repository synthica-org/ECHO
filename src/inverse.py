import os
import json

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import Config


@torch.no_grad()
def trunk_features(model, loader, device, max_batches=None):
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
def flow_recon_stats(model, loader, device, max_batches=4) -> dict:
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
    return {
        "mean_reconstruction_error": float(np.mean(errors)),
        "max_reconstruction_error": float(np.max(errors)),
    }


@torch.no_grad()
def sample_by_class(model, config: Config, per_class=200, device=None) -> dict:
    device = device or config.DEVICE
    model.eval()
    feats, labels = [], []
    for c in range(config.NUM_CANCER):
        x_gen = model.flow.sample(c, n=per_class).cpu().numpy()
        feats.append(x_gen)
        labels.append(np.full(per_class, c))
    return {"features": np.concatenate(feats), "labels": np.concatenate(labels)}


@torch.no_grad()
def label_shift_table(model, loader, config: Config, device=None, max_batches=4) -> pd.DataFrame:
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
            rows.append({"from_label": int(y[0].item()) if y.numel() else -1, "to_label": c, "shift": shift})
    df = pd.DataFrame(rows).groupby("to_label", as_index=False)["shift"].mean()
    df["to_class"] = df["to_label"].map(lambda j: config.CANCER_CLASSES[j])
    return df


def plot_real_vs_generated(real_feats, real_labels, gen_feats, gen_labels, config, save_path):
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
            plt.scatter(real_emb[rm, 0], real_emb[rm, 1], s=14, color=cmap(c), alpha=0.5, label=f"{config.CANCER_CLASSES[c]} real")
        if gm.any():
            plt.scatter(gen_emb[gm, 0], gen_emb[gm, 1], s=28, color=cmap(c), marker="x", label=f"{config.CANCER_CLASSES[c]} gen")
    plt.legend(ncol=2, fontsize=8)
    plt.title("real vs generated trunk (t-SNE)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def run_inverse(model, test_loader, config: Config, per_class=200):
    assert getattr(model, "use_flow", False), "model variant has no flow"
    config.create_dirs()
    device = config.DEVICE
    model = model.to(device)

    inv = flow_recon_stats(model, test_loader, device)
    print(f"flow recon err mean={inv['mean_reconstruction_error']:.3e} max={inv['max_reconstruction_error']:.3e}")

    real_feats, real_labels = trunk_features(model, test_loader, device, max_batches=40)
    gen = sample_by_class(model, config, per_class=per_class, device=device)
    plot_path = os.path.join(config.PLOTS_DIR, "inverse_real_vs_generated.png")
    plot_real_vs_generated(real_feats, real_labels, gen["features"], gen["labels"], config, plot_path)

    cf = label_shift_table(model, test_loader, config, device)
    cf.to_csv(os.path.join(config.METRICS_DIR, "label_shift.csv"), index=False)

    with open(os.path.join(config.METRICS_DIR, "inverse_summary.json"), "w") as fh:
        json.dump({"recon": inv, "generated_per_class": per_class, "label_shift": cf.to_dict(orient="records")}, fh, indent=2)
    print(f"wrote {plot_path}, label_shift.csv, inverse_summary.json")
    return inv, cf


run_inverse_analysis = run_inverse
invertibility_check = flow_recon_stats
counterfactual_shift = label_shift_table
