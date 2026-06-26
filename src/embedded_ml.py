import os
import pickle
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

try:
    import xgboost as xgb
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

BRANCH_VIEWS = ("morph", "cnn", "trunk")


class SoftTreeHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, depth: int = 3):
        super().__init__()
        self.depth = depth
        self.n_internal = 2 ** depth - 1
        self.n_leaves = 2 ** depth
        self.deciders = nn.Linear(in_dim, self.n_internal)
        self.leaf_scores = nn.Parameter(torch.randn(self.n_leaves, num_classes) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        go_right = torch.sigmoid(self.deciders(x))
        go_left = 1.0 - go_right
        path = torch.ones(x.size(0), 1, device=x.device)
        node = 0
        for level in range(self.depth):
            width = 2 ** level
            dec = torch.stack(
                [go_left[:, node:node + width], go_right[:, node:node + width]], dim=2
            )
            path = (path.unsqueeze(2) * dec).reshape(x.size(0), width * 2)
            node += width
        return path @ self.leaf_scores


class BranchClassicalHeads(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.logistic = nn.Linear(in_dim, num_classes)
        self.soft_tree = SoftTreeHead(in_dim, num_classes)

    def forward(self, feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"logistic": self.logistic(feat), "soft_tree": self.soft_tree(feat)}


def _build_sklearn_models(num_classes: int, seed: int, use_xgboost: bool = False) -> Dict[str, object]:
    # On macOS, xgboost and PyTorch both ship libomp and the double-load hard-crashes
    # the process; use HistGradientBoosting by default and opt in via ENABLE_XGBOOST.
    models = {
        "decision_tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=5, class_weight="balanced", random_state=seed
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
        ),
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    }
    if use_xgboost and _HAS_XGB:
        models["xgboost"] = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, objective="multi:softprob", num_class=num_classes,
            tree_method="hist", random_state=seed, n_jobs=1,
        )
    else:
        models["gradient_boosting"] = HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.1, random_state=seed
        )
    return models


class EmbeddedClassicalEnsemble:
    def __init__(self, num_classes: int, seed: int = 42,
                 views: Optional[List[str]] = None, use_xgboost: bool = False):
        self.num_classes = int(num_classes)
        self.seed = int(seed)
        self.views = list(views) if views else list(BRANCH_VIEWS)
        self.use_xgboost = bool(use_xgboost)
        self.models: Dict[str, Dict[str, object]] = {}
        self.classes_: Optional[np.ndarray] = None

    def fit(self, embeddings: Dict[str, np.ndarray], labels: np.ndarray) -> "EmbeddedClassicalEnsemble":
        labels = np.asarray(labels).astype(int)
        self.classes_ = np.unique(labels)
        if len(self.classes_) < 2:
            self.models = {}
            return self
        for view in self.views:
            feats = embeddings.get(view)
            if feats is None or not len(feats):
                continue
            self.models[view] = {}
            for name, model in _build_sklearn_models(self.num_classes, self.seed, self.use_xgboost).items():
                try:
                    model.fit(feats, labels)
                    self.models[view][name] = model
                except Exception as exc:
                    print(f"  embedded {name} on {view} failed: {exc}")
        return self

    def _expand(self, model, proba: np.ndarray) -> np.ndarray:
        full = np.zeros((proba.shape[0], self.num_classes), dtype=np.float64)
        for col, cls in enumerate(getattr(model, "classes_", range(proba.shape[1]))):
            if 0 <= int(cls) < self.num_classes:
                full[:, int(cls)] = proba[:, col]
        return full

    def predict_proba(self, embeddings: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
        if not self.models:
            return None
        stacked = []
        for view, view_models in self.models.items():
            feats = embeddings.get(view)
            if feats is None or not len(feats):
                continue
            for model in view_models.values():
                try:
                    stacked.append(self._expand(model, model.predict_proba(feats)))
                except Exception:
                    continue
        return np.mean(stacked, axis=0) if stacked else None

    def is_fitted(self) -> bool:
        return bool(self.models)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({
                "num_classes": self.num_classes, "seed": self.seed,
                "views": self.views, "use_xgboost": self.use_xgboost,
                "models": self.models, "classes_": self.classes_,
            }, fh)

    @classmethod
    def load(cls, path: str) -> "EmbeddedClassicalEnsemble":
        with open(path, "rb") as fh:
            blob = pickle.load(fh)
        obj = cls(blob["num_classes"], blob["seed"], blob["views"], blob.get("use_xgboost", False))
        obj.models = blob["models"]
        obj.classes_ = blob["classes_"]
        return obj


@torch.no_grad()
def collect_branch_embeddings(model, loader, device, max_batches: Optional[int] = None):
    model.eval()
    buffers: Dict[str, List[np.ndarray]] = {v: [] for v in BRANCH_VIEWS}
    labels: List[np.ndarray] = []
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        out = model(batch["image"].to(device), return_embeddings=True)
        emb = out.get("branch_embeddings", {})
        for view in BRANCH_VIEWS:
            if view in emb and emb[view] is not None:
                buffers[view].append(emb[view].detach().cpu().numpy())
        labels.append(batch["cancer"].cpu().numpy())
    embeddings = {v: np.concatenate(c, axis=0) for v, c in buffers.items() if c}
    y = np.concatenate(labels, axis=0) if labels else np.array([])
    return embeddings, y
