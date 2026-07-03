import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.data import build_balanced_eval, scope_to_active_cancer_classes
from src.models import DiagnosticModel
from src.train import Trainer


def _config():
    cfg = Config()
    cfg.DEVICE = "cpu"
    cfg.PRETRAINED = False
    cfg.USE_AMP = True
    cfg.USE_CHANNELS_LAST = True
    return cfg


def test_active_cancer_scope_is_three_class_contiguous():
    cfg = _config()
    df = pd.DataFrame(
        {
            "cancer_label": [0, 1, 3, 4, 5, 6],
            "patient_id": [f"p{i}" for i in range(6)],
            "has_patient_id": [True] * 6,
        }
    )

    scoped = scope_to_active_cancer_classes(df, cfg)

    assert cfg.CANCER_CLASSES == ["Healthy", "ALL", "MDS"]
    assert cfg.NUM_CANCER == 3
    assert scoped["cancer_label"].tolist() == [0, 1, 2]


def test_patient_balanced_eval_falls_back_before_tiny_support():
    cfg = _config()
    cfg.BALANCED_EVAL_UNIT = "patient"
    cfg.BALANCED_EVAL_MAX_IMAGES_PER_PATIENT = 1
    cfg.MIN_EVAL_PER_CLASS = 25
    rows = []
    for cls in range(cfg.NUM_CANCER):
        for patient in range(3):
            for image in range(10):
                rows.append(
                    {
                        "image_path": f"/tmp/c{cls}_p{patient}_{image}.png",
                        "cell_type": "LYT",
                        "source": "unit",
                        "patient_id": f"c{cls}:p{patient}",
                        "has_patient_id": True,
                        "cancer_label": cls,
                    }
                )
    test_df = pd.DataFrame(rows)

    balanced = build_balanced_eval(test_df, cfg, seed=123)
    counts = balanced["cancer_label"].value_counts().sort_index().tolist()

    assert counts == [25, 25, 25]
    assert balanced.attrs["balanced_eval_warnings"]


def test_flow_nll_does_not_backprop_into_shared_trunk():
    cfg = _config()
    cfg.IMAGE_SIZE = 32
    cfg.BATCH_SIZE = 4
    cfg.CNN_FEATURE_DIM = 16
    cfg.MORPH_DIM = 16
    cfg.TRUNK_DIM = 16
    cfg.HEAD_HIDDEN = [16]
    cfg.FLOW_LAYERS = 2
    cfg.FLOW_HIDDEN = 16
    cfg.LABEL_EMBED_DIM = 8
    cfg.FLOW_BLEND = 0.0
    cfg.COMPUTE_FLOW_CLASSIFIER = False
    model = DiagnosticModel(cfg, variant="yolo_cinn")
    model.train()

    images = torch.randn(4, 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)
    labels = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    out = model(images, cancer_labels=labels)
    (-out["flow_log_prob"].mean()).backward()

    flow_grad = sum(
        p.grad.detach().abs().sum().item()
        for p in model.flow.parameters()
        if p.grad is not None
    )
    upstream_grad = sum(
        p.grad.detach().abs().sum().item()
        for name, p in model.named_parameters()
        if p.grad is not None
        and not name.startswith("flow.")
        and p.requires_grad
    )

    assert flow_grad > 0.0
    assert upstream_grad == 0.0


def test_trainer_disables_cuda_only_modes_on_non_cuda_device():
    cfg = _config()
    cfg.DEVICE = "cpu"
    cfg.USE_AMP = True
    cfg.USE_CHANNELS_LAST = True
    cfg.IMAGE_SIZE = 32
    cfg.PRETRAINED = False
    model = DiagnosticModel(cfg, variant="yolo_cinn")

    trainer = Trainer(model, cfg)

    assert trainer.use_amp is False
    assert trainer.channels_last is False
