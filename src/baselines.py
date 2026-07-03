import os
import time
import json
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
from .losses import FocalLoss
from . import calibration, stats


def build_baseline(name: str, config: Config) -> nn.Module:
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
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, config.NUM_CANCER
        )
    elif name == "efficientnet_b3":
        model = tvm.efficientnet_b3(weights="IMAGENET1K_V1" if pre else None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, config.NUM_CANCER
        )
    else:
        raise ValueError(f"unknown baseline architecture: {name}")
    return model


def _cnn_weight_stats(model, epoch: int):
    rows = []
    for name, param in model.named_parameters():
        if param.ndim < 2 or not name.endswith("weight"):
            continue
        lower = name.lower()
        if not any(token in lower for token in ("conv", "features", "layer")):
            continue
        values = param.detach().float().cpu()
        rows.append(
            {
                "epoch": int(epoch),
                "layer": name,
                "weight_mean": float(values.mean().item()),
                "weight_std": float(values.std(unbiased=False).item()),
                "n_weights": int(values.numel()),
            }
        )
    return rows


def _write_baseline_training_artifacts(config: Config, name: str, history):
    out_dir = os.path.join(config.METRICS_DIR, "baseline_histories", name)
    os.makedirs(out_dir, exist_ok=True)
    weight_rows = history.pop("cnn_weight_stats", [])
    n = max((len(v) for v in history.values()), default=0)
    rows = []
    for i in range(n):
        row = {"epoch": i + 1, "model": name}
        for key, values in history.items():
            row[key] = values[i] if i < len(values) else None
        rows.append(row)
    hist_csv = os.path.join(out_dir, "training_history.csv")
    hist_json = os.path.join(out_dir, "training_history.json")
    pd.DataFrame(rows).to_csv(hist_csv, index=False)
    with open(hist_json, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, default=float)
    weight_csv = os.path.join(out_dir, "cnn_weight_stats_by_epoch.csv")
    weight_json = os.path.join(out_dir, "cnn_weight_stats_by_epoch.json")
    pd.DataFrame(weight_rows).to_csv(weight_csv, index=False)
    with open(weight_json, "w", encoding="utf-8") as handle:
        json.dump(weight_rows, handle, indent=2, default=float)


def _train_one(model, loader, val_loader, config, class_weights, tag):
    device = config.DEVICE
    device_type = str(device).split(":", 1)[0]
    use_amp = bool(config.USE_AMP and device_type == "cuda")
    channels_last = bool(config.USE_CHANNELS_LAST and device_type == "cuda")
    model = model.to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
    )
    criterion = FocalLoss(
        config.NUM_CANCER, config.LABEL_SMOOTHING, config.FOCAL_GAMMA, class_weights
    ).to(device)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except TypeError:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    train_steps = len(loader)
    if config.MAX_TRAIN_BATCHES_PER_EPOCH is not None:
        train_steps = min(train_steps, int(config.MAX_TRAIN_BATCHES_PER_EPOCH))
    train_steps = max(train_steps, 1)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=config.LEARNING_RATE * 10,
        epochs=config.NUM_EPOCHS,
        steps_per_epoch=train_steps,
        pct_start=0.1,
        anneal_strategy="cos",
    )
    best_f1, best_state = -1.0, None
    patience = 0
    history = defaultdict(list)
    for epoch in range(config.NUM_EPOCHS):
        model.train()
        start = time.time()
        total_loss, steps = 0.0, 0
        train_preds, train_labels = [], []
        for batch_idx, batch in enumerate(tqdm(loader, desc=f"{tag} ep{epoch+1}", leave=False)):
            if (
                config.MAX_TRAIN_BATCHES_PER_EPOCH is not None
                and batch_idx >= config.MAX_TRAIN_BATCHES_PER_EPOCH
            ):
                break
            images = batch["image"].to(
                device,
                non_blocking=bool(config.NON_BLOCKING_DEVICE_TRANSFER),
            )
            if channels_last:
                images = images.contiguous(memory_format=torch.channels_last)
            targets = batch["cancer"].to(
                device,
                non_blocking=bool(config.NON_BLOCKING_DEVICE_TRANSFER),
            )
            optimizer.zero_grad()
            sample_weight = (
                batch["cancer_sample_weight"].to(
                    device,
                    non_blocking=bool(config.NON_BLOCKING_DEVICE_TRANSFER),
                )
                if "cancer_sample_weight" in batch
                else None
            )
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(images)
                    loss = criterion(logits, targets, sample_weight=sample_weight)
            else:
                logits = model(images)
                loss = criterion(logits, targets, sample_weight=sample_weight)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
                optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())
            steps += 1
            train_preds.extend(logits.argmax(1).detach().cpu().numpy())
            train_labels.extend(targets.detach().cpu().numpy())

        val_preds, val_labels, val_loss = _infer(
            model,
            val_loader,
            device,
            max_batches=config.MAX_VAL_BATCHES_PER_EPOCH,
            use_amp=use_amp,
            channels_last=channels_last,
            non_blocking=bool(config.NON_BLOCKING_DEVICE_TRANSFER),
            criterion=criterion,
            return_loss=True,
        )
        train_acc = accuracy_score(train_labels, train_preds) if train_labels else 0.0
        train_loss = total_loss / max(steps, 1)
        val_acc = accuracy_score(val_labels, val_preds) if len(val_labels) else 0.0
        f1 = f1_score(val_labels, val_preds, average="macro", zero_division=0)
        val_bal = balanced_accuracy_score(val_labels, val_preds)
        overfit_score = calibration.overfitting_score(
            train_acc,
            val_acc,
            train_loss,
            val_loss,
        )
        epoch_seconds = time.time() - start
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(f1)
        history["val_balanced_acc"].append(val_bal)
        history["overfit_score"].append(overfit_score)
        history["epoch_seconds"].append(epoch_seconds)
        history["cnn_weight_stats"].extend(_cnn_weight_stats(model, epoch + 1))
        print(
            f"  {tag} ep{epoch+1}/{config.NUM_EPOCHS} "
            f"train acc={train_acc:.4f} val acc={val_acc:.4f} "
            f"val macroF1={f1:.4f} balAcc={val_bal:.4f} ({epoch_seconds:.1f}s)"
        )
        if f1 > best_f1:
            best_f1, best_state = f1, {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            patience = 0
        else:
            patience += 1
            if patience >= config.EARLY_STOP_PATIENCE:
                print(f"  {tag} early stop at epoch {epoch+1}")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    history["train_steps_per_epoch"].append(train_steps)
    return model, history


@torch.no_grad()
def _infer(
    model,
    loader,
    device,
    max_batches=None,
    use_amp=False,
    channels_last=False,
    non_blocking=True,
    criterion=None,
    return_loss=False,
):
    model.eval()
    preds, labels = [], []
    total_loss, steps = 0.0, 0
    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = batch["image"].to(device, non_blocking=bool(non_blocking))
        if channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        targets = batch["cancer"].to(device, non_blocking=bool(non_blocking))
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images)
                if criterion is not None:
                    sample_weight = (
                        batch["cancer_sample_weight"].to(
                            device, non_blocking=bool(non_blocking)
                        )
                        if "cancer_sample_weight" in batch
                        else None
                    )
                    total_loss += float(
                        criterion(logits, targets, sample_weight=sample_weight).item()
                    )
        else:
            logits = model(images)
            if criterion is not None:
                sample_weight = (
                    batch["cancer_sample_weight"].to(
                        device, non_blocking=bool(non_blocking)
                    )
                    if "cancer_sample_weight" in batch
                    else None
                )
                total_loss += float(
                    criterion(logits, targets, sample_weight=sample_weight).item()
                )
        steps += 1
        preds.extend(logits.argmax(1).cpu().numpy())
        labels.extend(targets.cpu().numpy())
    result = (np.array(preds), np.array(labels))
    if return_loss:
        return result + (total_loss / max(steps, 1),)
    return result


def run_baselines(
    train_loader,
    val_loader,
    test_loader,
    config: Config,
    class_weights=None,
    names=("resnet50", "efficientnet_b0"),
    extra_eval_loaders=None,
):
    config.create_dirs()
    extra_eval_loaders = extra_eval_loaders or {}
    rows = []
    print("\nbaselines")
    for name in names:
        print(f"\n{name}")
        model = build_baseline(name, config)
        model, history = _train_one(
            model, train_loader, val_loader, config, class_weights, name
        )
        _write_baseline_training_artifacts(config, name, history)
        preds, labels = _infer(model, test_loader, config.DEVICE)
        ci = stats.metrics_with_ci(
            labels, preds, config.BOOTSTRAP_RESAMPLES, config.CI_ALPHA, config.SEED
        )
        seconds = history.get("epoch_seconds", [])
        row = {
            "model": name,
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
            "balanced_acc": balanced_accuracy_score(labels, preds),
            "accuracy_ci": stats.format_ci(ci["accuracy"]),
            "macro_f1_ci": stats.format_ci(ci["macro_f1"]),
            "eval_split": config.PRIMARY_EVAL_SPLIT,
            "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
            "train_steps_per_epoch": int(
                history["train_steps_per_epoch"][0]
                if history.get("train_steps_per_epoch")
                else len(train_loader)
            ),
            "epochs_completed": len(seconds),
            "last_train_acc": history["train_acc"][-1]
            if history.get("train_acc")
            else None,
            "last_val_acc": history["val_acc"][-1] if history.get("val_acc") else None,
            "last_val_macro_f1": history["val_macro_f1"][-1]
            if history.get("val_macro_f1")
            else None,
            "last_val_balanced_acc": history["val_balanced_acc"][-1]
            if history.get("val_balanced_acc")
            else None,
            "last_overfit_score": history["overfit_score"][-1]
            if history.get("overfit_score")
            else None,
            "mean_epoch_seconds": float(np.mean(seconds)) if seconds else None,
            "speed_drift_ratio": float(seconds[-1] / max(seconds[0], 1e-6))
            if seconds
            else None,
        }
        for split_name, loader in extra_eval_loaders.items():
            extra_preds, extra_labels = _infer(model, loader, config.DEVICE)
            prefix = split_name
            row[f"{prefix}_n_eval"] = int(len(extra_labels))
            row[f"{prefix}_n_classes"] = (
                int(len(set(extra_labels.tolist()))) if len(extra_labels) else 0
            )
            row[f"{prefix}_accuracy"] = (
                accuracy_score(extra_labels, extra_preds) if len(extra_labels) else None
            )
            row[f"{prefix}_macro_f1"] = (
                f1_score(extra_labels, extra_preds, average="macro", zero_division=0)
                if len(extra_labels)
                else None
            )
            row[f"{prefix}_balanced_acc"] = (
                balanced_accuracy_score(extra_labels, extra_preds)
                if len(extra_labels)
                else None
            )
        rows.append(row)
        torch.save(
            model.state_dict(), os.path.join(config.MODEL_DIR, f"baseline_{name}.pth")
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    path = os.path.join(config.METRICS_DIR, "baseline_comparison.csv")
    df.to_csv(path, index=False)
    print(f"wrote {path}")
    print(df.to_string(index=False))
    return df
