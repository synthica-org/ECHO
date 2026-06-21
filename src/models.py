import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from .config import Config
from .fusion import FusionStack

VARIANTS = ("full", "yolo_cnn", "cnn_cinn", "yolo_cinn")


class MorphBranch(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.dropout = nn.Dropout(config.MORPH_DROPOUT)
        self.cell_type_head = nn.Linear(256, config.NUM_CELL_TYPES)
        self.hema_head = nn.Linear(256, config.NUM_HEMA)
        self.bmp_head = nn.Linear(256, config.NUM_BMP)
        self.feature_projection = nn.Sequential(
            nn.Linear(256, config.MORPH_DIM),
            nn.BatchNorm1d(config.MORPH_DIM),
            nn.SiLU(),
        )

    def forward(self, x):
        h = self.dropout(self.features(x).flatten(1))
        return {
            "cell_type_logits": self.cell_type_head(h),
            "hema_logits": self.hema_head(h),
            "bmp_logits": self.bmp_head(h),
            "features": self.feature_projection(h),
        }


class CnnBackbone(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        weights = "IMAGENET1K_V1" if config.PRETRAINED else None
        self.backbone = tvm.efficientnet_b0(weights=weights)
        if config.PRETRAINED:
            for p in list(self.backbone.parameters())[:-20]:
                p.requires_grad = False
        in_f = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.projection = nn.Sequential(
            nn.Linear(in_f, config.CNN_FEATURE_DIM),
            nn.BatchNorm1d(config.CNN_FEATURE_DIM),
            nn.SiLU(),
            nn.Dropout(config.CNN_DROPOUT),
        )
        self.cancer_head = nn.Linear(config.CNN_FEATURE_DIM, config.NUM_CANCER)

    def forward(self, x):
        feat = self.projection(self.backbone(x))
        return feat, self.cancer_head(feat)


class AffineCoupling(nn.Module):
    def __init__(self, dim, cond_dim, hidden, dropout):
        super().__init__()
        self.split = dim // 2
        self.upper = dim - self.split
        in_dim = self.split + cond_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 2 * self.upper),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _st(self, x1, cond):
        h = self.net(torch.cat([x1, cond], dim=1))
        s, t = h.chunk(2, dim=1)
        return torch.tanh(s), t

    def forward(self, x, cond):
        x1, x2 = x[:, : self.split], x[:, self.split :]
        s, t = self._st(x1, cond)
        return torch.cat([x1, x2 * torch.exp(s) + t], dim=1), s.sum(1)

    def inverse(self, y, cond):
        y1, y2 = y[:, : self.split], y[:, self.split :]
        s, t = self._st(y1, cond)
        return torch.cat([y1, (y2 - t) * torch.exp(-s)], dim=1)


class ConditionalFlow(nn.Module):
    def __init__(self, config: Config, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.dim = dim
        self.num_classes = config.NUM_CANCER
        self.label_embed = nn.Embedding(config.NUM_CANCER, config.LABEL_EMBED_DIM)
        self.cond_net = nn.Sequential(
            nn.Linear(config.LABEL_EMBED_DIM, config.LABEL_EMBED_DIM), nn.SiLU()
        )
        self.couplings = nn.ModuleList(
            [
                AffineCoupling(
                    dim,
                    config.LABEL_EMBED_DIM,
                    config.FLOW_HIDDEN,
                    config.FLOW_DROPOUT,
                )
                for _ in range(config.FLOW_LAYERS)
            ]
        )
        self.register_buffer(
            "log_prior", torch.full((config.NUM_CANCER,), -math.log(config.NUM_CANCER))
        )

    def _cond(self, y):
        return self.cond_net(self.label_embed(y))

    def forward(self, x, y):
        c = self._cond(y)
        z, logdet = x, torch.zeros(x.size(0), device=x.device)
        for i, layer in enumerate(self.couplings):
            z, ld = layer(z, c)
            logdet = logdet + ld
            if i < len(self.couplings) - 1:
                z = torch.flip(z, [1])
        return z, logdet

    def inverse(self, z, y):
        c = self._cond(y)
        x = z
        for i in reversed(range(len(self.couplings))):
            if i < len(self.couplings) - 1:
                x = torch.flip(x, [1])
            x = self.couplings[i].inverse(x, c)
        return x

    def log_prob(self, x, y):
        z, logdet = self.forward(x, y)
        base = -0.5 * (z**2).sum(1) - 0.5 * self.dim * math.log(2 * math.pi)
        return base + logdet

    def classify(self, x):
        return torch.stack(
            [
                self.log_prob(
                    x, torch.full((x.size(0),), c, dtype=torch.long, device=x.device)
                )
                + self.log_prior[c]
                for c in range(self.num_classes)
            ],
            dim=1,
        )

    @torch.no_grad()
    def sample(self, y, n=None):
        if isinstance(y, int):
            y = torch.full((n,), y, dtype=torch.long, device=self.log_prior.device)
        return self.inverse(torch.randn(y.size(0), self.dim, device=y.device), y)


class DiagnosticModel(nn.Module):
    def __init__(self, config: Config, variant: str = "full"):
        super().__init__()
        assert variant in VARIANTS
        self.config = config
        self.variant = variant
        self.use_morph = variant in ("full", "yolo_cnn", "yolo_cinn")
        self.use_cnn = variant in ("full", "yolo_cnn", "cnn_cinn")
        self.use_flow = variant in ("full", "cnn_cinn", "yolo_cinn")

        morph_dim = config.MORPH_DIM if self.use_morph else 0
        cnn_dim = config.CNN_FEATURE_DIM if self.use_cnn else 0
        if self.use_morph:
            self.morph = MorphBranch(config)
        if self.use_cnn:
            self.cnn = CnnBackbone(config)

        self.fusion = FusionStack(
            morph_dim, cnn_dim, config.TRUNK_DIM, config.NUM_CANCER, config
        )
        self.severity_head = self._mlp(config.TRUNK_DIM, config.NUM_SEVERITY, config)
        self.prognosis_head = self._mlp(config.TRUNK_DIM, config.NUM_PROGNOSIS, config)
        if self.use_flow:
            self.flow = ConditionalFlow(config, config.TRUNK_DIM)

    @staticmethod
    def _mlp(in_dim, n_cls, config):
        layers, d = [], in_dim
        for h in config.HEAD_HIDDEN:
            layers += [
                nn.Linear(d, h),
                nn.BatchNorm1d(h),
                nn.SiLU(),
                nn.Dropout(config.HEAD_DROPOUT),
            ]
            d = h
        layers.append(nn.Linear(d, n_cls))
        return nn.Sequential(*layers)

    def forward(self, images, cancer_labels=None) -> Dict:
        out: Dict[str, torch.Tensor] = {}
        morph_feat = cnn_feat = None
        if self.use_morph:
            mo = self.morph(images)
            morph_feat = mo["features"]
            out["morph_cell_type"] = mo["cell_type_logits"]
            out["morph_hema"] = mo["hema_logits"]
            out["morph_bmp"] = mo["bmp_logits"]
            out["yolo_cell_type"] = mo["cell_type_logits"]
            out["yolo_hema"] = mo["hema_logits"]
            out["yolo_bmp"] = mo["bmp_logits"]
        if self.use_cnn:
            cnn_feat, cnn_cancer = self.cnn(images)
            out["cnn_cancer"] = cnn_cancer

        trunk, fusion_out = self.fusion(morph_feat, cnn_feat)
        out["trunk"] = trunk
        out["fusion_ensemble"] = fusion_out["ensemble_logits"]

        disc = self.fusion.logistic(trunk)
        out["disc_cancer_logits"] = disc
        out["cancer_logits"] = disc
        if self.config.FUSION_BLEND > 0:
            out["cancer_logits"] = (
                1 - self.config.FUSION_BLEND
            ) * disc + self.config.FUSION_BLEND * fusion_out["ensemble_logits"]

        out["severity_logits"] = self.severity_head(trunk)
        out["prognosis_logits"] = self.prognosis_head(trunk)

        if self.use_flow:
            flow_logits = self.flow.classify(trunk)
            out["flow_cancer_logits"] = flow_logits
            if cancer_labels is not None:
                out["flow_log_prob"] = self.flow.log_prob(trunk, cancer_labels)
            if self.config.FLOW_BLEND > 0:
                b = self.config.FLOW_BLEND
                out["cancer_logits"] = (1 - b) * F.log_softmax(
                    out["cancer_logits"], 1
                ) + b * F.log_softmax(flow_logits, 1)

        out["cancer_probs"] = F.softmax(out["cancer_logits"], dim=1)
        out["severity_probs"] = F.softmax(out["severity_logits"], dim=1)
        out["prognosis_probs"] = F.softmax(out["prognosis_logits"], dim=1)
        return out

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable
