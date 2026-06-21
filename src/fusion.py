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
        return x * self.fc(x)


class BranchAttn(nn.Module):
    def __init__(self, morph_dim, cnn_dim, hidden=128):
        super().__init__()
        self.q_m = nn.Linear(morph_dim, hidden)
        self.k_c = nn.Linear(cnn_dim, hidden)
        self.v_c = nn.Linear(cnn_dim, cnn_dim)
        self.q_c = nn.Linear(cnn_dim, hidden)
        self.k_m = nn.Linear(morph_dim, hidden)
        self.v_m = nn.Linear(morph_dim, morph_dim)
        self.m_delta = nn.Linear(cnn_dim, morph_dim)
        self.c_delta = nn.Linear(morph_dim, cnn_dim)
        self.scale = hidden**-0.5

    def forward(self, morph_feat, cnn_feat):
        attn_m = torch.softmax(
            self.q_m(morph_feat) @ self.k_c(cnn_feat).transpose(-2, -1) * self.scale,
            dim=-1,
        )
        morph = morph_feat + self.m_delta(attn_m @ self.v_c(cnn_feat))
        attn_c = torch.softmax(
            self.q_c(cnn_feat) @ self.k_m(morph_feat).transpose(-2, -1) * self.scale,
            dim=-1,
        )
        cnn = cnn_feat + self.c_delta(attn_c @ self.v_m(morph_feat))
        return morph, cnn


class SoftDecisionTree(nn.Module):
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
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, in_dim) * 0.05)
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        diff = x.unsqueeze(1) - self.centers.unsqueeze(0)
        dist = diff.pow(2).sum(dim=-1).sqrt()
        return -dist * self.scale.abs()


class FusionStack(nn.Module):
    def __init__(self, morph_dim, cnn_dim, trunk_dim, num_classes, config):
        super().__init__()
        self.use_morph = morph_dim > 0
        self.use_cnn = cnn_dim > 0
        if self.use_morph and self.use_cnn:
            self.cross_attn = BranchAttn(morph_dim, cnn_dim)
        in_dim = (morph_dim if self.use_morph else 0) + (cnn_dim if self.use_cnn else 0)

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

    def forward(self, morph_feat=None, cnn_feat=None):
        parts = []
        if self.use_morph and self.use_cnn:
            morph_feat, cnn_feat = self.cross_attn(morph_feat, cnn_feat)
        if self.use_morph:
            parts.append(morph_feat)
        if self.use_cnn:
            parts.append(cnn_feat)
        trunk = self.trunk_bn(self.se(self.project(torch.cat(parts, dim=1))))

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
