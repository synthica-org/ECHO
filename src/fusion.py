"""Cross-attention, SE block, soft tree, and prototype head between YOLO and CNN."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcite1d(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x)
        return x * w


class CrossBranchAttention(nn.Module):
    def __init__(self, yolo_dim, cnn_dim, hidden=128):
        super().__init__()
        self.q_yolo = nn.Linear(yolo_dim, hidden)
        self.k_cnn = nn.Linear(cnn_dim, hidden)
        self.v_cnn = nn.Linear(cnn_dim, cnn_dim)
        self.q_cnn = nn.Linear(cnn_dim, hidden)
        self.k_yolo = nn.Linear(yolo_dim, hidden)
        self.v_yolo = nn.Linear(yolo_dim, yolo_dim)
        self.yolo_delta = nn.Linear(cnn_dim, yolo_dim)
        self.cnn_delta = nn.Linear(yolo_dim, cnn_dim)
        self.scale = hidden ** -0.5

    def forward(self, yolo_feat, cnn_feat):
        attn_y = torch.softmax(
            self.q_yolo(yolo_feat) @ self.k_cnn(cnn_feat).transpose(-2, -1) * self.scale, dim=-1
        )
        yolo_refined = yolo_feat + self.yolo_delta(attn_y @ self.v_cnn(cnn_feat))
        attn_c = torch.softmax(
            self.q_cnn(cnn_feat) @ self.k_yolo(yolo_feat).transpose(-2, -1) * self.scale, dim=-1
        )
        cnn_refined = cnn_feat + self.cnn_delta(attn_c @ self.v_yolo(yolo_feat))
        return yolo_refined, cnn_refined


class SoftDecisionTree(nn.Module):
    """Differentiable decision tree (4 internal nodes, 8 leaves)."""

    def __init__(self, in_dim, num_classes, n_splits=4, n_leaves=8):
        super().__init__()
        self.splits = nn.Parameter(torch.randn(n_splits, in_dim) * 0.02)
        self.thresholds = nn.Parameter(torch.zeros(n_splits))
        self.leaves = nn.Parameter(torch.randn(n_leaves, num_classes) * 0.02)
        self.temperature = 1.0

    def forward(self, x):
        decisions = torch.sigmoid(
            (x @ self.splits.T - self.thresholds) / self.temperature
        )
        weights = []
        for i in range(self.leaves.size(0)):
            w = torch.ones(x.size(0), device=x.device)
            for j in range(min(3, decisions.size(1))):
                w = w * (decisions[:, j] if (i >> j) & 1 else 1 - decisions[:, j])
            weights.append(w)
        leaf_w = F.softmax(torch.stack(weights, dim=1), dim=1)
        return leaf_w @ self.leaves


class PrototypeHead(nn.Module):
    """Nearest-class-centroid (SVM-style) logits from L2 distance to learned prototypes."""

    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, in_dim) * 0.05)
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        # Manual L2 distances — torch.cdist backward is missing on MPS.
        diff = x.unsqueeze(1) - self.centers.unsqueeze(0)
        dist = diff.pow(2).sum(dim=-1).sqrt()
        return -dist * self.scale.abs()


class FusionStack(nn.Module):
    """Fuse branch features, run embedded classical heads, return trunk + auxiliary logits."""

    def __init__(self, yolo_dim, cnn_dim, trunk_dim, num_classes, config):
        super().__init__()
        self.use_yolo = yolo_dim > 0
        self.use_cnn = cnn_dim > 0
        if self.use_yolo and self.use_cnn:
            self.cross_attn = CrossBranchAttention(yolo_dim, cnn_dim)
        in_dim = (yolo_dim if self.use_yolo else 0) + (cnn_dim if self.use_cnn else 0)

        self.project = nn.Sequential(
            nn.Linear(in_dim, trunk_dim),
            nn.BatchNorm1d(trunk_dim),
            nn.SiLU(),
            nn.Dropout(config.HEAD_DROPOUT),
        )
        self.se = SqueezeExcite1d(trunk_dim)
        self.trunk_bn = nn.BatchNorm1d(trunk_dim)

        self.logistic = nn.Linear(trunk_dim, num_classes)
        self.tree = SoftDecisionTree(trunk_dim, num_classes)
        self.prototype = PrototypeHead(trunk_dim, num_classes)
        self.blend = nn.Parameter(torch.tensor([0.5, 0.25, 0.25]))

    def forward(self, yolo_feat=None, cnn_feat=None):
        parts = []
        if self.use_yolo and self.use_cnn:
            yolo_feat, cnn_feat = self.cross_attn(yolo_feat, cnn_feat)
        if self.use_yolo:
            parts.append(yolo_feat)
        if self.use_cnn:
            parts.append(cnn_feat)
        x = torch.cat(parts, dim=1)
        trunk = self.trunk_bn(self.se(self.project(x)))

        nn_logits = self.logistic(trunk)
        tree_logits = self.tree(trunk)
        proto_logits = self.prototype(trunk)

        w = F.softmax(self.blend, dim=0)
        ensemble = w[0] * nn_logits + w[1] * tree_logits + w[2] * proto_logits
        return trunk, {
            "nn_logits": nn_logits,
            "tree_logits": tree_logits,
            "proto_logits": proto_logits,
            "ensemble_logits": ensemble,
        }
