import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from .config import Config
from .fusion import FusionStack
from .embedded_ml import BranchClassicalHeads
from .mil import PatientAggregator
from .labels import MORPHOLOGY_PRIOR_DIM

VARIANTS = ("full", "yolo_cnn", "cnn_cinn", "yolo_cinn")


class MorphBranch(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.SiLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.SiLU(inplace=True),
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
        self.net = nn.Sequential(
            nn.Linear(self.split + cond_dim, hidden),
            nn.LayerNorm(hidden), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 2 * self.upper),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _st(self, x1, cond):
        h = self.net(torch.cat([x1, cond], dim=1))
        s, t = h.chunk(2, dim=1)
        return torch.tanh(s), t

    def forward(self, x, cond):
        x1, x2 = x[:, :self.split], x[:, self.split:]
        s, t = self._st(x1, cond)
        return torch.cat([x1, x2 * torch.exp(s) + t], dim=1), s.sum(1)

    def inverse(self, y, cond):
        y1, y2 = y[:, :self.split], y[:, self.split:]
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
        self.couplings = nn.ModuleList([
            AffineCoupling(dim, config.LABEL_EMBED_DIM, config.FLOW_HIDDEN, config.FLOW_DROPOUT)
            for _ in range(config.FLOW_LAYERS)
        ])
        self.register_buffer(
            "log_prior", torch.full((config.NUM_CANCER,), -math.log(config.NUM_CANCER))
        )

    @staticmethod
    def _fp32():
        # The invertible flow must run in fp32: under CUDA fp16 autocast the volume term
        # exp(s) and the density term (z**2).sum() over TRUNK_DIM dims overflow fp16 and
        # NaN the loss mid-epoch. This disables autocast for the flow only (no-op on
        # CPU/MPS, where autocast is already off). Inputs are cast to float on entry.
        return torch.autocast(device_type="cuda", enabled=False)

    def _cond(self, y):
        return self.cond_net(self.label_embed(y))

    def forward(self, x, y):
        with self._fp32():
            c = self._cond(y).float()
            z, logdet = x.float(), torch.zeros(x.size(0), device=x.device)
            for i, layer in enumerate(self.couplings):
                z, ld = layer(z, c)
                logdet = logdet + ld
                if i < len(self.couplings) - 1:
                    z = torch.flip(z, [1])
            return z, logdet

    def inverse(self, z, y):
        with self._fp32():
            c = self._cond(y).float()
            x = z.float()
            for i in reversed(range(len(self.couplings))):
                if i < len(self.couplings) - 1:
                    x = torch.flip(x, [1])
                x = self.couplings[i].inverse(x, c)
            return x

    def log_prob(self, x, y, detach_logdet: bool = False):
        with self._fp32():
            z, logdet = self.forward(x, y)
            if detach_logdet:
                # Used on the discriminative/classifier path so the classification loss
                # cannot minimise itself by inflating the flow's (unbounded) volume term.
                logdet = logdet.detach()
            base = -0.5 * (z ** 2).sum(1) - 0.5 * self.dim * math.log(2 * math.pi)
            return base + logdet

    def classify(self, x, detach_logdet: bool = True):
        # Score all C class hypotheses in one batched pass.  The coupling layers
        # are per-sample (LayerNorm, Linear, flip) so tiling x across C labels and
        # reshaping back is identical arithmetic to the old class-by-class loop.
        with self._fp32():
            x = x.float()
            b, c = x.size(0), self.num_classes
            x_rep = x.repeat(c, 1)
            y_rep = torch.arange(c, device=x.device).repeat_interleave(b)
            logp = self.log_prob(x_rep, y_rep, detach_logdet=detach_logdet).view(c, b).t()
            return logp + self.log_prior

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

        if self.use_morph:
            self.morph = MorphBranch(config)
        if self.use_cnn:
            self.cnn = CnnBackbone(config)

        morph_dim = config.MORPH_DIM if self.use_morph else 0
        cnn_dim = config.CNN_FEATURE_DIM if self.use_cnn else 0
        self.fusion = FusionStack(morph_dim, cnn_dim, config.TRUNK_DIM, config.NUM_CANCER, config)
        self.condition_proj = nn.Sequential(nn.Linear(MORPHOLOGY_PRIOR_DIM, config.TRUNK_DIM), nn.SiLU())

        if self.use_morph:
            self.morph_heads = BranchClassicalHeads(config.MORPH_DIM, config.NUM_CANCER)
        if self.use_cnn:
            self.cnn_heads = BranchClassicalHeads(config.CNN_FEATURE_DIM, config.NUM_CANCER)
        self.trunk_heads = BranchClassicalHeads(config.TRUNK_DIM, config.NUM_CANCER)

        self.patient_pool = PatientAggregator(
            config.TRUNK_DIM, mode=getattr(config, "MIL_POOL_MODE", "attention")
        )
        # Option 2: the CINN class-conditional flow density feeds ONLY the auxiliary
        # heads (BMP, hematopoiesis stage, severity, prognosis) -- never cancer subtype.
        # Every aux head is widened by NUM_CANCER so its input is concat([trunk,
        # flow_density]); flow_density is a real detached density for flow variants and
        # a zero vector for yolo_cnn, so the head dimensions match across all variants.
        aux_in_dim = config.TRUNK_DIM + config.NUM_CANCER
        self.severity_head = self._mlp(aux_in_dim, config.NUM_SEVERITY, config)
        self.prognosis_head = self._mlp(aux_in_dim, config.NUM_PROGNOSIS, config)
        # Trunk-level BMP / hema-stage heads are the authoritative (reported/evaluated)
        # predictions for those tasks and exist for every variant, including cnn_cinn
        # which has no morphology branch. The morphology branch keeps its own
        # cell-type head as representation supervision (see MorphBranch).
        self.bmp_head = self._mlp(aux_in_dim, config.NUM_BMP, config)
        self.hema_head = self._mlp(aux_in_dim, config.NUM_HEMA, config)
        if self.use_flow:
            self.flow = ConditionalFlow(config, config.TRUNK_DIM)

    @staticmethod
    def _mlp(in_dim, n_cls, config):
        layers, d = [], in_dim
        for h in config.HEAD_HIDDEN:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(config.HEAD_DROPOUT)]
            d = h
        layers.append(nn.Linear(d, n_cls))
        return nn.Sequential(*layers)

    def forward(
        self,
        images,
        cancer_labels=None,
        ablation_mode=None,
        condition=None,
        return_embeddings=False,
        compute_branch_heads=None,
    ) -> Dict:
        out: Dict[str, torch.Tensor] = {}
        ablation_mode = (ablation_mode or "full").lower().strip()
        valid_ablation_modes = {
            "full", "full_pipeline", "yolo_cnn_no_cinn",
            "cnn_cinn_no_yolo", "yolo_cinn_no_cnn", "cnn_only", "yolo_only",
        }
        if ablation_mode not in valid_ablation_modes:
            raise ValueError(f"unknown ablation_mode='{ablation_mode}'. Expected one of {sorted(valid_ablation_modes)}")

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

        if ablation_mode in ("cnn_cinn_no_yolo", "cnn_only") and morph_feat is not None:
            morph_feat = torch.zeros_like(morph_feat)
        if ablation_mode in ("yolo_cinn_no_cnn", "yolo_only") and cnn_feat is not None:
            cnn_feat = torch.zeros_like(cnn_feat)

        trunk, fusion_out = self.fusion(morph_feat, cnn_feat)
        if condition is not None:
            trunk = trunk + self.condition_proj(condition)
        out["trunk"] = trunk
        out["fusion_ensemble"] = fusion_out["ensemble_logits"]

        # Branch classical heads are not wired into the loss; skip them unless explicitly
        # requested to avoid unnecessary FLOPs on every training step.
        if compute_branch_heads is None:
            compute_branch_heads = getattr(self.config, "COMPUTE_BRANCH_HEADS", False)
        if compute_branch_heads:
            if self.use_morph and morph_feat is not None:
                mh = self.morph_heads(morph_feat)
                out["morph_logistic"] = mh["logistic"]
                out["morph_soft_tree"] = mh["soft_tree"]
            if self.use_cnn and cnn_feat is not None:
                ch = self.cnn_heads(cnn_feat)
                out["cnn_logistic"] = ch["logistic"]
                out["cnn_soft_tree"] = ch["soft_tree"]
            th = self.trunk_heads(trunk)
            out["trunk_logistic"] = th["logistic"]
            out["trunk_soft_tree"] = th["soft_tree"]

        if return_embeddings:
            out["branch_embeddings"] = {"morph": morph_feat, "cnn": cnn_feat, "trunk": trunk}

        # Discriminative cancer logits: trunk head optionally blended with the fusion
        # ensemble. Both are raw logits, so this stays consistently in logit space.
        # LEAKAGE GUARD (Option 2): the cancer-subtype logits are a pure function of the
        # trunk (and the discriminative fusion ensemble). No flow density and no
        # auxiliary-head tensor enters here, directly or indirectly. FLOW_BLEND stays
        # 0.0 so the flow never touches the subtype prediction.
        disc = self.fusion.logistic(trunk)
        out["disc_cancer_logits"] = disc
        cancer_logits = disc
        if self.config.FUSION_BLEND > 0:
            cancer_logits = (
                (1 - self.config.FUSION_BLEND) * disc
                + self.config.FUSION_BLEND * fusion_out["ensemble_logits"]
            )
        assert self.config.FLOW_BLEND == 0.0, (
            "FLOW_BLEND must stay 0.0: the class-conditional flow must never be blended "
            "into the cancer-subtype classifier (target-leakage / training-collapse guard)."
        )
        out["cancer_logits"] = cancer_logits

        # Class-conditional flow density, computed BEFORE the auxiliary heads so it can
        # condition them. The flow is trained solely by its own NLL term; the density
        # handed to the aux heads is DETACHED, so no auxiliary gradient flows into the
        # flow, and the flow stays detached from the trunk (flow_trunk = trunk.detach()).
        flow_enabled = self.use_flow and ablation_mode not in {"yolo_cnn_no_cinn", "cnn_only", "yolo_only"}
        if flow_enabled:
            flow_trunk = trunk.detach()
            if cancer_labels is not None:
                out["flow_log_prob"] = self.flow.log_prob(flow_trunk, cancer_labels)
            flow_logits = self.flow.classify(flow_trunk)
            out["flow_cancer_logits"] = flow_logits
            # The flow runs in fp32; cast the (detached) density back to the trunk dtype
            # so the concat below is valid under fp16 autocast.
            flow_density = flow_logits.detach().to(trunk.dtype)
        else:
            # yolo_cnn (and flow-disabled ablations) get a zero density so the aux-head
            # input dimensions match the flow variants exactly. It is never given a real
            # density.
            flow_density = torch.zeros(
                trunk.size(0), self.config.NUM_CANCER,
                dtype=trunk.dtype, device=trunk.device,
            )
        out["flow_density"] = flow_density

        # Auxiliary heads consume concat([trunk, detached flow_density]).
        aux_in = torch.cat([trunk, flow_density], dim=1)
        out["severity_logits"] = self.severity_head(aux_in)
        out["prognosis_logits"] = self.prognosis_head(aux_in)
        out["bmp_logits"] = self.bmp_head(aux_in)
        out["hema_logits"] = self.hema_head(aux_in)

        out["cancer_probs"] = F.softmax(out["cancer_logits"], dim=1)
        out["severity_probs"] = F.softmax(out["severity_logits"], dim=1)
        out["prognosis_probs"] = F.softmax(out["prognosis_logits"], dim=1)
        out["bmp_probs"] = F.softmax(out["bmp_logits"], dim=1)
        out["hema_probs"] = F.softmax(out["hema_logits"], dim=1)
        return out

    def forward_patient(self, images, bag_ids, condition=None, ablation_mode=None) -> Dict:
        """Patient-level forward: pool trunk embeddings per bag then classify."""
        inst = self.forward(images, ablation_mode=ablation_mode, return_embeddings=True)
        patient_trunk, patient_ids, attention = self.patient_pool(
            inst["branch_embeddings"]["trunk"], bag_ids
        )
        if condition is not None:
            patient_trunk = patient_trunk + self.condition_proj(condition)
        logits = self.fusion.logistic(patient_trunk)
        return {
            "cancer_logits": logits,
            "cancer_probs": F.softmax(logits, dim=1),
            "patient_trunk": patient_trunk,
            "patient_ids": patient_ids,
            "attention": attention,
        }

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable
