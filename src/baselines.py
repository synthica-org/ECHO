"""Fairly-tuned single-network baselines.

The earlier "CNN-only" comparator scored 0.5% because its classification head was
never trained. A reviewer is right to reject that. Here each baseline is a
standard, properly-trained image classifier that shares the exact ingredients the
full model gets:

    * the same focal loss with label smoothing,
    * the same inverse-frequency class weighting,
    * the same oversampling train loader (WeightedRandomSampler),
    * the same optimiser, LR schedule, and epoch budget.

Only the architecture changes, so any gap is attributable to architecture, not to
an unfair handicap.
"""

import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as tvm
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

from .config import Config
from .losses import LabelSmoothingFocalLoss
from . import stats as stats_mod


def build_baseline(name: str, config: Config) -> nn.Module:
    """Return a torchvision classifier with a fresh NUM_CANCER head."""
    name = name.lower()
    pre = config.PRETRAINED
    if name == "resnet50":
        model = tvm.resnet50(weights="IMAGENET1K_V2" if pre else None)
        model.fc = nn.Linear(model.fc.in_features, config.NUM_CANCER)
    elif name == "resnet18":
        model = tvm.resnet18(weights="IMAGENET1K_V1" if pre else None)
        model.fc = nn.Linear(model.fc.in_features, config.NUM_CANCER)
    elif name in ("efficientnet_b0", "efficientnet"):
        model = tvm.efficientnet_b0(weights="IMAGENET1K_V1" if pre else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, config.NUM_CANCER)
    elif name == "efficientnet_b3":
        model = tvm.efficientnet_b3(weights="IMAGENET1K_V1" if pre else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, config.NUM_CANCER)
    else:
        raise ValueError(f"unknown baseline architecture: {name}")
    return model


def _train_one(model, loader, val_loader, config, class_weights, tag):
    device = config.DEVICE
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE,
                                  weight_decay=config.WEIGHT_DECAY)
    criterion = LabelSmoothingFocalLoss(
        config.NUM_CANCER, config.LABEL_SMOOTHING, config.FOCAL_GAMMA, class_weights
    ).to(device)
    scheduler = OneCycleLR(optimizer, max_lr=config.LEARNING_RATE * 10,
                           epochs=config.NUM_EPOCHS, steps_per_epoch=max(len(loader), 1),
                           pct_start=0.1, anneal_strategy="cos")
    best_f1, best_state = -1.0, None
    patience = 0
    for epoch in range(config.NUM_EPOCHS):
        model.train()
        start = time.time()
        for batch in tqdm(loader, desc=f"{tag} ep{epoch+1}", leave=False):
            images = batch["image"].to(device)
            targets = batch["cancer"].to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
            optimizer.step()
            scheduler.step()
        val_preds, val_labels = _infer(model, val_loader, device)
        f1 = f1_score(val_labels, val_preds, average="macro", zero_division=0)
        print(f"  {tag} ep{epoch+1}/{config.NUM_EPOCHS} val macroF1={f1:.4f} ({time.time()-start:.1f}s)")
        if f1 > best_f1:
            best_f1, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= config.EARLY_STOP_PATIENCE:
                print(f"  {tag} early stop at epoch {epoch+1}")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def _infer(model, loader, device):
    model.eval()
    preds, labels = [], []
    for batch in loader:
        logits = model(batch["image"].to(device))
        preds.extend(logits.argmax(1).cpu().numpy())
        labels.extend(batch["cancer"].cpu().numpy())
    return np.array(preds), np.array(labels)


def run_baselines(train_loader, val_loader, test_loader, config: Config,
                  class_weights=None, names=("resnet50", "efficientnet_b0")):
    """Train each baseline at equal budget and report metrics with CIs."""
    config.create_dirs()
    rows = []
    print(f"\n{'='*60}\nSTRONG BASELINE COMPARISON\n{'='*60}")
    for name in names:
        print(f"\n--- {name} ---")
        model = build_baseline(name, config)
        model = _train_one(model, train_loader, val_loader, config, class_weights, name)
        preds, labels = _infer(model, test_loader, config.DEVICE)
        ci = stats_mod.headline_metrics_with_ci(labels, preds, config.BOOTSTRAP_RESAMPLES,
                                                config.CI_ALPHA, config.SEED)
        rows.append({
            "model": name,
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
            "balanced_acc": balanced_accuracy_score(labels, preds),
            "accuracy_ci": stats_mod.format_ci(ci["accuracy"]),
            "macro_f1_ci": stats_mod.format_ci(ci["macro_f1"]),
            "eval_split": config.PRIMARY_EVAL_SPLIT,
            "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
        })
        torch.save(model.state_dict(), os.path.join(config.MODEL_DIR, f"baseline_{name}.pth"))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    path = os.path.join(config.METRICS_DIR, "baseline_comparison.csv")
    df.to_csv(path, index=False)
    print(f"\nSaved baseline comparison -> {path}")
    print(df.to_string(index=False))
    return df
