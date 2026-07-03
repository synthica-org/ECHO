import os
import time
import json
from contextlib import nullcontext
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from .config import Config
from .losses import FocalLoss
from .embedded_ml import EmbeddedClassicalEnsemble, collect_branch_embeddings
from . import calibration
from . import stats


class Trainer:
    # (task_name, model_output_logits_key, batch_label_key) for every evaluated head.
    # BMP / hema-stage read the trunk-level flow-conditioned heads so all five tasks are
    # available for every variant (Option 2 per-task evaluation).
    _EVAL_TASK_SPEC = [
        ("cancer", "cancer_logits", "cancer"),
        ("severity", "severity_logits", "severity"),
        ("prognosis", "prognosis_logits", "prognosis"),
        ("hema_stage", "hema_logits", "hema_stage"),
        ("bmp", "bmp_logits", "bmp"),
    ]

    def __init__(self, model, config: Config, cancer_class_weights=None):
        self.config = config
        self.device = config.DEVICE
        self.device_type = str(self.device).split(":", 1)[0]
        self.use_amp = bool(config.USE_AMP and self.device_type == "cuda")
        self.channels_last = bool(
            config.USE_CHANNELS_LAST and self.device_type == "cuda"
        )

        self.base_model = model.to(config.DEVICE)
        self.model = self.base_model
        if self.channels_last:
            self.base_model = self.base_model.to(memory_format=torch.channels_last)
            self.model = self.base_model
        if config.USE_TORCH_COMPILE and hasattr(torch, "compile"):
            try:
                self.model = torch.compile(self.base_model)
                print("torch.compile enabled")
            except Exception as exc:
                print(f"warning: torch.compile disabled ({exc})")

        self.optimizer = torch.optim.AdamW(
            self.base_model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
        )
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        except TypeError:
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        g = config.FOCAL_GAMMA
        s = config.LABEL_SMOOTHING
        self.cancer_loss = FocalLoss(
            config.NUM_CANCER, s, g, cancer_class_weights
        ).to(config.DEVICE)
        self.cnn_cancer_loss = FocalLoss(
            config.NUM_CANCER, s, g, cancer_class_weights
        ).to(config.DEVICE)
        self.severity_loss = FocalLoss(config.NUM_SEVERITY, s, g)
        self.prognosis_loss = FocalLoss(config.NUM_PROGNOSIS, s, g)
        self.hema_loss = FocalLoss(config.NUM_HEMA, s, g)
        self.bmp_loss = FocalLoss(config.NUM_BMP, s, g)
        self.cell_type_loss = FocalLoss(config.NUM_CELL_TYPES, s, g)

        self.history = defaultdict(list)
        self.cnn_weight_history = []
        self.best_val_score = -float("inf")
        self.patience_counter = 0
        self.overfit_counter = 0

    def _autocast(self):
        if not self.use_amp:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.float16)

    def _to_device(self, tensor):
        return tensor.to(
            self.device,
            non_blocking=bool(self.config.NON_BLOCKING_DEVICE_TRANSFER),
        )

    def _prepare_images(self, images):
        images = self._to_device(images)
        if self.channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        return images

    def _supervised_loss(self, outputs, targets, include_flow=True):
        cfg = self.config
        cancer_weight = targets.get("cancer_weight")
        aux_weight = targets.get("auxiliary_weight")
        # Track the classification/supervised component separately from the flow NLL
        # so convergence curves are interpretable (the two are on different scales).
        flow_term_value = 0.0
        loss = (
            self.cancer_loss(
                outputs["cancer_logits"],
                targets["cancer"],
                sample_weight=cancer_weight,
            )
            * cfg.CANCER_WEIGHT
        )
        loss += (
            self.severity_loss(
                outputs["severity_logits"],
                targets["severity"],
                sample_weight=aux_weight,
            )
            * cfg.SEVERITY_WEIGHT
        )
        loss += (
            self.prognosis_loss(
                outputs["prognosis_logits"],
                targets["prognosis"],
                sample_weight=aux_weight,
            )
            * cfg.PROGNOSIS_WEIGHT
        )
        # BMP and hematopoiesis-stage are supervised on the trunk-level flow-conditioned
        # heads (Option 2). These exist for every variant, so -- unlike the morphology
        # branch's cell-type head below -- they are trained even for cnn_cinn, which has
        # no morphology branch.
        loss += (
            self.hema_loss(
                outputs["hema_logits"],
                targets["hema"],
                sample_weight=aux_weight,
            )
            * cfg.HEMA_WEIGHT
        )
        loss += (
            self.bmp_loss(
                outputs["bmp_logits"],
                targets["bmp"],
                sample_weight=aux_weight,
            )
            * cfg.BMP_WEIGHT
        )
        if "cnn_cancer" in outputs:
            loss += (
                self.cnn_cancer_loss(
                    outputs["cnn_cancer"],
                    targets["cancer"],
                    sample_weight=cancer_weight,
                )
                * cfg.CNN_CANCER_WEIGHT
            )
        if "yolo_cell_type" in outputs:
            # Morphology-branch cell-type supervision (representation learning for the
            # YOLO branch). The BMP/hema-stage supervision now lives on the trunk-level
            # flow-conditioned heads above, so it is not duplicated here.
            loss += (
                self.cell_type_loss(
                    outputs["yolo_cell_type"],
                    targets["cell_type"],
                    sample_weight=aux_weight,
                )
                * cfg.CELL_TYPE_WEIGHT
            )
        if "fusion_ensemble" in outputs:
            loss += (
                self.cancer_loss(
                    outputs["fusion_ensemble"],
                    targets["cancer"],
                    sample_weight=cancer_weight,
                )
                * cfg.FUSION_LOSS_WEIGHT
            )
        cls_loss_value = float(loss.detach().item())
        if include_flow and "flow_log_prob" in outputs:
            # Clamp the per-sample NLL before reducing: the flow log-density is
            # unbounded (coupling log-det), so an unclamped term can swamp the
            # classification loss and push the total negative -- the optimiser then
            # trains the flow's volume term instead of the diagnosis.
            clamp = float(getattr(cfg, "FLOW_NLL_CLAMP", 50.0))
            flow_nll = torch.clamp(-outputs["flow_log_prob"], min=-clamp, max=clamp)
            if cancer_weight is not None:
                flow_nll = flow_nll * cancer_weight
                flow_nll = flow_nll.sum() / cancer_weight.sum().clamp_min(1.0)
            else:
                flow_nll = flow_nll.mean()
            flow_term = flow_nll * cfg.FLOW_NLL_WEIGHT
            loss = loss + flow_term
            flow_term_value = float(flow_term.detach().item())
        self._last_loss_components = {
            "classification": cls_loss_value,
            "flow_nll": flow_term_value,
        }
        return loss

    def train_epoch(self, loader, scheduler=None, include_flow=True):
        self.model.train()
        total_loss, all_preds, all_labels = 0.0, [], []
        cls_loss_sum, flow_loss_sum = 0.0, 0.0
        steps = 0
        max_batches = self.config.MAX_TRAIN_BATCHES_PER_EPOCH
        for batch_idx, batch in enumerate(tqdm(loader, desc="Train", leave=False)):
            if max_batches is not None and batch_idx >= max_batches:
                break
            images = self._prepare_images(batch["image"])
            targets = {
                k: self._to_device(batch[k])
                for k in [
                    "cancer",
                    "hema_stage",
                    "bmp",
                    "severity",
                    "prognosis",
                    "cell_type",
                ]
            }
            targets["hema"] = targets.pop("hema_stage")
            targets["cancer_weight"] = batch.get(
                "cancer_sample_weight",
                torch.ones_like(targets["cancer"], dtype=torch.float32),
            ).to(self.device, non_blocking=bool(self.config.NON_BLOCKING_DEVICE_TRANSFER))
            targets["auxiliary_weight"] = batch.get(
                "auxiliary_sample_weight",
                torch.ones_like(targets["cancer"], dtype=torch.float32),
            ).to(self.device, non_blocking=bool(self.config.NON_BLOCKING_DEVICE_TRANSFER))

            self.optimizer.zero_grad(set_to_none=True)
            flow_labels = targets["cancer"] if include_flow else None
            condition = batch.get("condition")
            if condition is not None:
                condition = self._to_device(condition)
            with self._autocast():
                outputs = self.model(
                    images, cancer_labels=flow_labels, condition=condition
                )
                loss = self._supervised_loss(outputs, targets, include_flow=include_flow)
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.GRAD_CLIP_NORM
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.GRAD_CLIP_NORM
                )
                self.optimizer.step()
            if scheduler is not None:
                scheduler.step()

            total_loss += loss.item()
            components = getattr(self, "_last_loss_components", None)
            if components is not None:
                cls_loss_sum += components["classification"]
                flow_loss_sum += components["flow_nll"]
            steps += 1
            all_preds.extend(outputs["cancer_logits"].argmax(1).detach().cpu().numpy())
            all_labels.extend(targets["cancer"].cpu().numpy())

        denom = max(steps, 1)
        avg_loss = total_loss / denom
        self._last_epoch_cls_loss = cls_loss_sum / denom
        self._last_epoch_flow_loss = flow_loss_sum / denom
        acc = accuracy_score(all_labels, all_preds) if all_labels else 0.0
        f1 = (
            f1_score(all_labels, all_preds, average="weighted", zero_division=0)
            if all_labels
            else 0.0
        )
        return avg_loss, acc, f1

    def evaluate(self, loader, prefix="Val"):
        self.model.eval()
        total_loss = 0.0
        store = defaultdict(list)
        steps = 0
        max_batches = self.config.MAX_VAL_BATCHES_PER_EPOCH
        with torch.inference_mode():
            for batch_idx, batch in enumerate(tqdm(loader, desc=prefix, leave=False)):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                images = self._prepare_images(batch["image"])
                condition = batch.get("condition")
                if condition is not None:
                    condition = self._to_device(condition)
                with self._autocast():
                    outputs = self.model(images, condition=condition)
                steps += 1
                # All five heads are evaluated for every variant. BMP and hema-stage use
                # the trunk-level flow-conditioned heads (bmp_logits/hema_logits), which
                # exist for every variant including cnn_cinn. For each head we store the
                # predicted label, true label, and the full probability vector so the
                # per-task metrics and per-head probability files can be built later.
                for task, out_key, label_key in self._EVAL_TASK_SPEC:
                    logits = outputs[out_key]
                    probs = F.softmax(logits.float(), dim=1)
                    store[f"{task}_preds"].extend(logits.argmax(1).cpu().numpy())
                    store[f"{task}_labels"].extend(batch[label_key].cpu().numpy())
                    store[f"{task}_probs"].extend(probs.cpu().numpy())
                store["cancer_logits"].extend(outputs["cancer_logits"].cpu().numpy())
                total_loss += self.cancer_loss(
                    outputs["cancer_logits"],
                    self._to_device(batch["cancer"]),
                    sample_weight=self._to_device(batch["cancer_sample_weight"])
                    if "cancer_sample_weight" in batch
                    else None,
                ).item()

        metrics = {"loss": total_loss / max(steps, 1)}
        tasks = [task for task, _, _ in self._EVAL_TASK_SPEC]
        task_num_classes = {
            "cancer": self.config.NUM_CANCER,
            "severity": self.config.NUM_SEVERITY,
            "prognosis": self.config.NUM_PROGNOSIS,
            "hema_stage": self.config.NUM_HEMA,
            "bmp": self.config.NUM_BMP,
        }
        for task in tasks:
            preds = np.array(store[f"{task}_preds"])
            labels = np.array(store[f"{task}_labels"])
            if labels.size == 0:
                metrics[f"{task}_acc"] = 0.0
                metrics[f"{task}_f1"] = 0.0
                metrics[f"{task}_macro_f1"] = 0.0
                metrics[f"{task}_balanced_acc"] = 0.0
                continue
            label_ids = list(range(task_num_classes[task]))
            metrics[f"{task}_acc"] = accuracy_score(labels, preds)
            metrics[f"{task}_f1"] = f1_score(
                labels, preds, labels=label_ids, average="weighted", zero_division=0
            )
            metrics[f"{task}_macro_f1"] = f1_score(
                labels, preds, labels=label_ids, average="macro", zero_division=0
            )
            metrics[f"{task}_balanced_acc"] = recall_score(
                labels, preds, labels=label_ids, average="macro", zero_division=0
            )
        if store["cancer_probs"]:
            probs = np.array(store["cancer_probs"])
            labels = np.array(store["cancer_labels"])
            metrics["ece"] = calibration.compute_ece(probs, labels)
            metrics["mean_entropy"] = calibration.prediction_entropy(probs)
        return metrics, store

    def train(self, train_loader, val_loader):
        cfg = self.config
        variant = getattr(self.base_model, "variant", "?")
        print(
            f"training on {self.device} (variant={variant}, amp={self.use_amp}, "
            f"channels_last={self.channels_last})"
        )
        total, trainable = self.base_model.count_parameters()
        print(f"params: {total:,} total, {trainable:,} trainable")
        train_steps = len(train_loader)
        if cfg.MAX_TRAIN_BATCHES_PER_EPOCH is not None:
            train_steps = min(train_steps, int(cfg.MAX_TRAIN_BATCHES_PER_EPOCH))
        train_steps = max(train_steps, 1)

        scheduler = OneCycleLR(
            self.optimizer,
            max_lr=cfg.LEARNING_RATE * 10,
            epochs=cfg.NUM_EPOCHS,
            steps_per_epoch=train_steps,
            pct_start=0.1,
            anneal_strategy="cos",
        )

        for epoch in range(cfg.NUM_EPOCHS):
            start = time.time()
            include_flow = epoch >= cfg.NN_WARMUP_EPOCHS
            train_loss, train_acc, train_f1 = self.train_epoch(
                train_loader, scheduler, include_flow
            )
            val_metrics, _ = self.evaluate(val_loader, "Val")

            lr = self.optimizer.param_groups[0]["lr"]
            self.history["train_loss"].append(train_loss)
            self.history["train_cls_loss"].append(
                getattr(self, "_last_epoch_cls_loss", train_loss)
            )
            self.history["train_flow_loss"].append(
                getattr(self, "_last_epoch_flow_loss", 0.0)
            )
            self.history["train_acc"].append(train_acc)
            self.history["train_f1"].append(train_f1)
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_acc"].append(val_metrics["cancer_acc"])
            self.history["val_f1"].append(val_metrics["cancer_f1"])
            self.history["val_macro_f1"].append(val_metrics["cancer_macro_f1"])
            self.history["val_balanced_acc"].append(val_metrics["cancer_balanced_acc"])
            self.history["lr"].append(lr)
            epoch_seconds = time.time() - start
            self.history["epoch_seconds"].append(epoch_seconds)
            if "ece" in val_metrics:
                self.history["val_ece"].append(val_metrics["ece"])
            if "mean_entropy" in val_metrics:
                self.history["val_entropy"].append(val_metrics["mean_entropy"])
            overfit_score = calibration.overfitting_score(
                train_acc,
                val_metrics["cancer_acc"],
                train_loss,
                val_metrics["loss"],
            )
            self.history["overfit_score"].append(overfit_score)
            self._record_cnn_weight_stats(epoch + 1)

            print(
                f"Ep {epoch+1:3d}/{cfg.NUM_EPOCHS}{'' if include_flow else ' [warmup]'} "
                f"| train loss={train_loss:.4f} "
                f"(cls={getattr(self, '_last_epoch_cls_loss', train_loss):.4f}, "
                f"flow={getattr(self, '_last_epoch_flow_loss', 0.0):+.4f}) "
                f"acc={train_acc:.4f} "
                f"| val loss={val_metrics['loss']:.4f} acc={val_metrics['cancer_acc']:.4f} "
                f"macroF1={val_metrics['cancer_macro_f1']:.4f} "
                f"balAcc={val_metrics['cancer_balanced_acc']:.4f} "
                f"| ECE={val_metrics.get('ece', 0):.4f} | LR={lr:.2e} | {epoch_seconds:.1f}s"
            )

            val_score = val_metrics["cancer_macro_f1"]
            track_best = (
                (epoch >= cfg.NN_WARMUP_EPOCHS)
                if getattr(self.base_model, "use_flow", False)
                else True
            )
            if track_best and val_score > self.best_val_score + cfg.EARLY_STOP_MIN_DELTA:
                self.best_val_score = val_score
                self.patience_counter = 0
                torch.save(
                    self.base_model.state_dict(),
                    os.path.join(cfg.MODEL_DIR, "best_model.pth"),
                )
                print(f"  saved best (val f1={val_score:.4f})")
            elif track_best:
                self.patience_counter += 1
                if self.patience_counter >= cfg.EARLY_STOP_PATIENCE:
                    print(f"early stop epoch {epoch+1}")
                    break

            gap = train_acc - val_metrics["cancer_acc"]
            if gap > cfg.OVERFIT_GAP_LIMIT and overfit_score > 0.3:
                self.overfit_counter += 1
            else:
                self.overfit_counter = 0
            if self.overfit_counter >= cfg.OVERFIT_PATIENCE:
                print(
                    f"early stop epoch {epoch+1}: overfit guard "
                    f"(gap={gap:.3f}, score={overfit_score:.3f})"
                )
                break

            if len(self.history["epoch_seconds"]) >= 2:
                baseline = max(self.history["epoch_seconds"][0], 1e-6)
                ratio = self.history["epoch_seconds"][-1] / baseline
                if ratio > cfg.SPEED_STABILITY_WARN_RATIO:
                    print(
                        f"warning: epoch speed drift ratio={ratio:.2f} "
                        f"(baseline={baseline:.1f}s, current={epoch_seconds:.1f}s)"
                    )

        best_path = os.path.join(cfg.MODEL_DIR, "best_model.pth")
        if os.path.exists(best_path):
            self.base_model.load_state_dict(torch.load(best_path, map_location=self.device))
        self._save_speed_report(train_steps)
        self._save_training_history()
        self._save_cnn_weight_history()
        self.fit_embedded_ensemble(train_loader)
        return self.best_val_score

    def fit_embedded_ensemble(self, train_loader, max_batches=None):
        """Fit RF/DT/GBM/LR on branch embeddings after deep training; save alongside checkpoint."""
        cfg = self.config
        if max_batches is None:
            cap = int(getattr(cfg, "EMBEDDED_FIT_MAX_BATCHES", 200))
            train_cap = cfg.MAX_TRAIN_BATCHES_PER_EPOCH
            max_batches = min(cap, int(train_cap)) if train_cap else cap
        try:
            embeddings, labels = collect_branch_embeddings(
                self.base_model, train_loader, self.device, max_batches=max_batches
            )
            if not embeddings or not len(labels):
                print("  embedded ensemble: no embeddings collected, skipping")
                return None
            ensemble = EmbeddedClassicalEnsemble(
                cfg.NUM_CANCER,
                seed=cfg.SEED,
                use_xgboost=bool(getattr(cfg, "ENABLE_XGBOOST", False)),
            ).fit(embeddings, labels)
            self.embedded_ensemble = ensemble
            if ensemble.is_fitted():
                path = os.path.join(cfg.MODEL_DIR, "embedded_ensemble.pkl")
                ensemble.save(path)
                fitted = {v: list(ensemble.models[v].keys()) for v in ensemble.models}
                print(f"  fitted embedded classical models on branch embeddings: {fitted}")
                print(f"  saved embedded ensemble to {path}")
            return ensemble
        except Exception as exc:
            print(f"  embedded ensemble fit skipped ({exc})")
            return None

    def train_epoch_mil(self, loader, scheduler=None):
        self.model.train()
        total_loss, all_preds, all_labels, steps = 0.0, [], [], 0
        for batch in tqdm(loader, desc="MIL-Train", leave=False):
            images = self._prepare_images(batch["images"])
            cancer = self._to_device(batch["cancer"])
            condition = self._to_device(batch["condition"])
            self.optimizer.zero_grad(set_to_none=True)
            with self._autocast():
                out = self.base_model.forward_patient(
                    images, batch["bag_ids"], condition=condition
                )
                loss = self.cancer_loss(out["cancer_logits"], cancer)
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.GRAD_CLIP_NORM
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.GRAD_CLIP_NORM
                )
                self.optimizer.step()
            if scheduler is not None:
                scheduler.step()
            total_loss += loss.item()
            steps += 1
            all_preds.extend(out["cancer_logits"].argmax(1).detach().cpu().numpy())
            all_labels.extend(cancer.cpu().numpy())
        acc = accuracy_score(all_labels, all_preds) if all_labels else 0.0
        f1 = (
            f1_score(all_labels, all_preds, average="macro", zero_division=0)
            if all_labels
            else 0.0
        )
        return total_loss / max(steps, 1), acc, f1

    def evaluate_mil(self, loader, prefix="MIL-Val"):
        self.model.eval()
        preds, labels = [], []
        with torch.inference_mode():
            for batch in tqdm(loader, desc=prefix, leave=False):
                images = self._prepare_images(batch["images"])
                condition = self._to_device(batch["condition"])
                with self._autocast():
                    out = self.base_model.forward_patient(
                        images, batch["bag_ids"], condition=condition
                    )
                preds.extend(out["cancer_logits"].argmax(1).cpu().numpy())
                labels.extend(batch["cancer"].cpu().numpy())
        return {
            "patient_acc": accuracy_score(labels, preds) if labels else 0.0,
            "patient_macro_f1": (
                f1_score(labels, preds, average="macro", zero_division=0)
                if labels
                else 0.0
            ),
            "patient_balanced_acc": (
                balanced_accuracy_score(labels, preds) if labels else 0.0
            ),
            "n_patients": len(labels),
        }

    def train_mil(self, train_loader, val_loader):
        """Patient-level MIL training loop."""
        cfg = self.config
        pool = getattr(cfg, "MIL_POOL_MODE", "attention")
        print(f"patient-level MIL training on {self.device} (pool={pool})")
        best = -float("inf")
        self.patience_counter = 0
        for epoch in range(cfg.NUM_EPOCHS):
            train_loss, train_acc, _ = self.train_epoch_mil(train_loader)
            val = self.evaluate_mil(val_loader)
            print(
                f"MIL Ep {epoch+1}/{cfg.NUM_EPOCHS} | train loss={train_loss:.4f} "
                f"acc={train_acc:.4f} | val patientAcc={val['patient_acc']:.4f} "
                f"macroF1={val['patient_macro_f1']:.4f} (n={val['n_patients']})"
            )
            score = val["patient_macro_f1"]
            if score > best + cfg.EARLY_STOP_MIN_DELTA:
                best = score
                self.patience_counter = 0
                torch.save(
                    self.base_model.state_dict(),
                    os.path.join(cfg.MODEL_DIR, "best_model_mil.pth"),
                )
            else:
                self.patience_counter += 1
                if self.patience_counter >= cfg.EARLY_STOP_PATIENCE:
                    print(f"MIL early stop epoch {epoch+1}")
                    break
        return best

    def save_training_diagnostics(self):
        if self.history.get("train_loss"):
            self._plot_convergence()
        if self.history.get("overfit_score"):
            self._plot_overfitting()

    def _save_speed_report(self, train_steps: int):
        cfg = self.config
        seconds = [float(x) for x in self.history.get("epoch_seconds", [])]
        if not seconds:
            return
        payload = {
            "device": str(self.device),
            "amp": self.use_amp,
            "channels_last": self.channels_last,
            "train_steps_per_epoch": int(train_steps),
            "max_train_batches_per_epoch": cfg.MAX_TRAIN_BATCHES_PER_EPOCH,
            "max_val_batches_per_epoch": cfg.MAX_VAL_BATCHES_PER_EPOCH,
            "epoch_seconds": seconds,
            "mean_epoch_seconds": float(np.mean(seconds)),
            "median_epoch_seconds": float(np.median(seconds)),
            "speed_drift_ratio_last_vs_first": float(seconds[-1] / max(seconds[0], 1e-6)),
        }
        os.makedirs(cfg.METRICS_DIR, exist_ok=True)
        path = os.path.join(cfg.METRICS_DIR, "training_speed.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"wrote speed report to {path}")

    def _record_cnn_weight_stats(self, epoch: int):
        for name, param in self.base_model.named_parameters():
            if param.ndim < 2 or not name.endswith("weight"):
                continue
            lower = name.lower()
            is_cnn = (
                "cnn." in lower
                or "backbone" in lower
                or "conv" in lower
                or lower.startswith("morph.features")
            )
            if not is_cnn:
                continue
            values = param.detach().float().cpu()
            self.cnn_weight_history.append(
                {
                    "epoch": int(epoch),
                    "layer": name,
                    "weight_mean": float(values.mean().item()),
                    "weight_std": float(values.std(unbiased=False).item()),
                    "n_weights": int(values.numel()),
                }
            )

    def _save_training_history(self):
        if not self.history:
            return
        cfg = self.config
        n = max((len(v) for v in self.history.values()), default=0)
        rows = []
        for i in range(n):
            row = {"epoch": i + 1, "model": getattr(self.base_model, "variant", "model")}
            for key, values in self.history.items():
                row[key] = values[i] if i < len(values) else None
            rows.append(row)
        os.makedirs(cfg.METRICS_DIR, exist_ok=True)
        df = pd.DataFrame(rows)
        csv_path = os.path.join(cfg.METRICS_DIR, "training_history.csv")
        json_path = os.path.join(cfg.METRICS_DIR, "training_history.json")
        df.to_csv(csv_path, index=False)
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2, default=float)
        print(f"wrote training history to {csv_path}")

    def _save_cnn_weight_history(self):
        cfg = self.config
        os.makedirs(cfg.METRICS_DIR, exist_ok=True)
        csv_path = os.path.join(cfg.METRICS_DIR, "cnn_weight_stats_by_epoch.csv")
        json_path = os.path.join(cfg.METRICS_DIR, "cnn_weight_stats_by_epoch.json")
        df = pd.DataFrame(self.cnn_weight_history)
        df.to_csv(csv_path, index=False)
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(df.to_dict(orient="records"), handle, indent=2, default=float)
        print(f"wrote CNN weight stats to {csv_path}")

    def finalize(self, val_loader, test_loader):
        cfg = self.config
        print("\ntest eval")
        best_path = os.path.join(cfg.MODEL_DIR, "best_model.pth")
        if not os.path.exists(best_path):
            torch.save(self.base_model.state_dict(), best_path)
        self.base_model.load_state_dict(torch.load(best_path, map_location=self.device))

        val_metrics, val_store = self.evaluate(val_loader, "Val-final")
        metrics, store = self.evaluate(test_loader, "Test")

        y_true = np.array(store["cancer_labels"])
        y_pred = np.array(store["cancer_preds"])

        ci = stats.metrics_with_ci(
            y_true,
            y_pred,
            cfg.BOOTSTRAP_RESAMPLES,
            cfg.CI_ALPHA,
            cfg.SEED,
            labels=list(range(cfg.NUM_CANCER)),
        )
        print("\ntest metrics (95% bootstrap CI):")
        print(f"  accuracy {stats.format_ci(ci['accuracy'])}")
        print(f"  macro-F1 {stats.format_ci(ci['macro_f1'])}")
        print(f"  balanced acc {stats.format_ci(ci['balanced_accuracy'])}")
        present = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
        print(f"  classes seen: {len(present)}/{cfg.NUM_CANCER} {[cfg.CANCER_CLASSES[i] for i in present]}")

        cal = calibration.calibration_report(
            np.array(store["cancer_logits"]),
            y_true,
            np.array(val_store["cancer_logits"]),
            np.array(val_store["cancer_labels"]),
        )
        print(f"  temperature {cal['temperature']:.3f}")
        print(f"  ECE {cal['ece_before']:.4f} -> {cal['ece_after']:.4f}")
        print(f"  mean conf {cal['mean_confidence_before']:.4f} -> {cal['mean_confidence_after']:.4f}")

        self._plot_confusion(y_true, y_pred)
        self._plot_convergence()
        self._plot_overfitting()
        calibration.plot_reliability(
            cal["probs_before"],
            y_true,
            os.path.join(cfg.PLOTS_DIR, "reliability_before.png"),
            title_suffix="(before)",
        )
        calibration.plot_reliability(
            cal["probs_after"],
            y_true,
            os.path.join(cfg.PLOTS_DIR, "reliability_after.png"),
            title_suffix="(after T-scaling)",
        )
        self._save_outputs(store, ci, cal)
        return metrics, store, ci, cal

    def _save_outputs(self, store, ci, cal):
        cfg = self.config
        probs = np.array(store["cancer_probs"])
        labels = np.array(store["cancer_labels"])
        preds = probs.argmax(axis=1)

        df = pd.DataFrame(probs, columns=[f"prob_{c}" for c in cfg.CANCER_CLASSES])
        df["true_label"] = labels
        df["predicted"] = preds
        df["correct"] = (labels == preds).astype(int)
        df["confidence"] = probs.max(axis=1)
        df.to_csv(os.path.join(cfg.METRICS_DIR, "probability_outputs.csv"), index=False)

        # Per-head probability files for all five tasks: predicted + true label + the
        # full probability vector. These are the inputs to the later per-task metrics,
        # the full-vs-yolo_cnn significance test, and the grouped-bar plot.
        self._save_per_task_probability_outputs(store)

        report = classification_report(
            labels,
            preds,
            labels=list(range(cfg.NUM_CANCER)),
            target_names=cfg.CANCER_CLASSES,
            output_dict=True,
            zero_division=0,
        )
        label_counts = Counter(labels.tolist())
        rows = []
        for i, name in enumerate(cfg.CANCER_CLASSES):
            r = report.get(name, {})
            n = int(label_counts.get(i, 0))
            correct = int(((labels == i) & (preds == i)).sum())
            lo, hi = (
                stats.wilson_interval(correct, n, cfg.CI_ALPHA) if n else (0.0, 0.0)
            )
            rows.append(
                {
                    "class": name,
                    "support": n,
                    "precision": round(r.get("precision", 0.0), 4),
                    "recall": round(r.get("recall", 0.0), 4),
                    "f1": round(r.get("f1-score", 0.0), 4),
                    "recall_ci_low": round(lo, 4),
                    "recall_ci_high": round(hi, 4),
                    "evaluated": n > 0,
                }
            )
        pd.DataFrame(rows).to_csv(
            os.path.join(cfg.METRICS_DIR, "per_class_metrics.csv"), index=False
        )

        summary = {
            "metrics_ci": ci,
            "calibration": {
                k: v for k, v in cal.items() if not isinstance(v, np.ndarray)
            },
            "classes_evaluated": [
                cfg.CANCER_CLASSES[i] for i in sorted(set(labels.tolist()))
            ],
            "classes_absent": [
                cfg.CANCER_CLASSES[i]
                for i in range(cfg.NUM_CANCER)
                if i not in set(labels.tolist())
            ],
        }
        import json

        with open(os.path.join(cfg.METRICS_DIR, "final_summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2, default=float)
        print(f"wrote metrics to {cfg.METRICS_DIR}")

        if len(set(preds.tolist())) < 2 or float(df["confidence"].std()) < 1e-3:
            print("warning: model collapsed to one class or flat confidence")

    def _save_per_task_probability_outputs(self, store):
        cfg = self.config
        task_classes = {
            "cancer": cfg.CANCER_CLASSES,
            "severity": cfg.SEVERITY,
            "prognosis": cfg.PROGNOSIS,
            "hema_stage": cfg.HEMA_STAGES,
            "bmp": cfg.BMP_CLASSES,
        }
        os.makedirs(cfg.METRICS_DIR, exist_ok=True)
        for task, _, _ in self._EVAL_TASK_SPEC:
            probs_list = store.get(f"{task}_probs")
            labels_list = store.get(f"{task}_labels")
            if not probs_list or not labels_list:
                continue
            probs = np.array(probs_list)
            labels = np.array(labels_list)
            preds = probs.argmax(axis=1)
            class_names = task_classes[task]
            df = pd.DataFrame(probs, columns=[f"prob_{c}" for c in class_names])
            df["true_label"] = labels
            df["predicted"] = preds
            df["correct"] = (labels == preds).astype(int)
            df["confidence"] = probs.max(axis=1)
            path = os.path.join(cfg.METRICS_DIR, f"probability_outputs_{task}.csv")
            df.to_csv(path, index=False)

    def _plot_confusion(self, y_true, y_pred):
        cfg = self.config
        cm = confusion_matrix(y_true, y_pred, labels=list(range(cfg.NUM_CANCER)))
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
        fig, axes = plt.subplots(1, 2, figsize=(22, 9))
        for ax, data, fmt, title in zip(
            axes,
            [cm, cm_norm],
            ["d", ".2f"],
            ["confusion (counts)", "confusion (row norm)"],
        ):
            sns.heatmap(
                data,
                annot=True,
                fmt=fmt,
                cmap="Blues",
                xticklabels=cfg.CANCER_CLASSES,
                yticklabels=cfg.CANCER_CLASSES,
                linewidths=0.5,
                ax=ax,
                cbar_kws={"shrink": 0.8},
            )
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            ax.set_title(title)
            ax.tick_params(axis="x", rotation=45)
        plt.tight_layout()
        plt.savefig(
            os.path.join(cfg.PLOTS_DIR, "confusion_matrix_test.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

    def _plot_convergence(self):
        cfg = self.config
        epochs = range(1, len(self.history["train_loss"]) + 1)
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        for ax, tk, vk, title in [
            (axes[0, 0], "train_loss", "val_loss", "Loss"),
            (axes[0, 1], "train_acc", "val_acc", "Accuracy"),
            (axes[1, 1], "train_f1", "val_f1", "F1"),
        ]:
            ax.plot(epochs, self.history[tk], label="Train", linewidth=2)
            ax.plot(epochs, self.history[vk], label="Val", linewidth=2)
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.legend()
            ax.grid(True, alpha=0.3)
        axes[1, 0].plot(epochs, self.history["lr"], color="green", linewidth=2)
        axes[1, 0].set_title("Learning Rate")
        axes[1, 0].set_yscale("log")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].grid(True, alpha=0.3)
        plt.suptitle("training curves")
        plt.tight_layout()
        plt.savefig(
            os.path.join(cfg.PLOTS_DIR, "convergence_curves.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

    def _plot_overfitting(self):
        cfg = self.config
        n = len(self.history["overfit_score"])
        epochs = np.arange(1, n + 1)
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        axes[0].plot(
            epochs, self.history["overfit_score"], color="crimson", linewidth=2
        )
        axes[0].axhline(0.3, color="orange", linestyle="--", label="warning")
        axes[0].axhline(0.5, color="red", linestyle="--", label="critical")
        axes[0].set_title("Overfitting Score")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        gap = [
            max(0, t - v)
            for t, v in zip(self.history["train_acc"], self.history["val_acc"])
        ]
        axes[1].bar(epochs, gap, color="steelblue", alpha=0.75)
        axes[1].axhline(0.1, color="orange", linestyle="--", label="10% gap")
        axes[1].set_title("Train-Val Accuracy Gap")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3, axis="y")
        plt.suptitle("train/val gap")
        plt.tight_layout()
        plt.savefig(
            os.path.join(cfg.PLOTS_DIR, "overfitting_analysis.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()
