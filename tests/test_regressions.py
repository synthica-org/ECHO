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


def _tiny_flow_config():
    cfg = _config()
    cfg.IMAGE_SIZE = 32
    cfg.CNN_FEATURE_DIM = 16
    cfg.MORPH_DIM = 16
    cfg.TRUNK_DIM = 16
    cfg.HEAD_HIDDEN = [16]
    cfg.FLOW_LAYERS = 2
    cfg.FLOW_HIDDEN = 16
    cfg.LABEL_EMBED_DIM = 8
    cfg.FLOW_BLEND = 0.0
    return cfg


def test_latent_codes_depend_on_conditioning_label():
    # The C5 silhouette is measured on z = flow.forward(trunk, y_true). The coupling layers
    # zero-initialize to the identity, so an untrained flow ignores the label (z == trunk);
    # once trained the couplings become non-identity and route the label through _cond(y)
    # into every layer. We simulate the trained state by giving the couplings non-zero
    # output weights, then show the same trunk conditioned on the true vs a shuffled label
    # yields different codes -- the mechanism behind the label-conditional silhouette
    # (FEEDBACK.md M2). The honest, label-free control is silhouette(trunk).
    cfg = _tiny_flow_config()
    model = DiagnosticModel(cfg, variant="cnn_cinn")
    model.eval()
    torch.manual_seed(0)
    with torch.no_grad():
        for coupling in model.flow.couplings:
            coupling.net[-1].weight.normal_(0.0, 0.5)
            coupling.net[-1].bias.normal_(0.0, 0.5)
    images = torch.randn(6, 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)
    y = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
    y_shuffled = torch.tensor([2, 0, 1, 1, 2, 0], dtype=torch.long)
    with torch.no_grad():
        trunk = model(images)["trunk"]
        z_true, _ = model.flow.forward(trunk, y)
        z_shuffled, _ = model.flow.forward(trunk, y_shuffled)
    assert not torch.allclose(z_true, z_shuffled, atol=1e-4)


def test_cancer_logits_invariant_to_flow_presence():
    # FEEDBACK.md M1: with FLOW_BLEND asserted to 0, the CINN cannot change the subtype
    # decision, so the four-way ablation's forward numbers are a by-construction property.
    # The forward cancer logits must be identical whether the flow is enabled or bypassed.
    cfg = _tiny_flow_config()
    model = DiagnosticModel(cfg, variant="full")
    model.eval()
    images = torch.randn(4, 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)
    with torch.no_grad():
        full = model(images, ablation_mode="full")["cancer_logits"]
        no_flow = model(images, ablation_mode="yolo_cnn_no_cinn")["cancer_logits"]
    assert torch.allclose(full, no_flow, atol=1e-6)


def test_leakage_audit_flags_subtype_derived_labels():
    # FEEDBACK.md: severity/prognosis are deterministic functions of subtype and must be
    # flagged derived-from-subtype; a column that varies within subtype must not be.
    from src.leakage_audit import audit_label_independence

    idx = list(range(60))
    df = pd.DataFrame(
        {
            "cancer_label": [i % 3 for i in idx],
            "severity": [i % 3 for i in idx],       # deterministic function of subtype
            "prognosis": [i % 3 for i in idx],      # deterministic function of subtype
            "hema_stage": [(i * 7) % 5 for i in idx],  # varies within each subtype
            "bmp_label": [(i * 3) % 4 for i in idx],
        }
    )
    audit = audit_label_independence(df)
    assert audit["tasks"]["severity"]["derived_from_subtype"] is True
    assert audit["tasks"]["prognosis"]["derived_from_subtype"] is True
    assert audit["tasks"]["hema_stage"]["derived_from_subtype"] is False


def test_grayscale_input_flag_drops_color():
    # Domain-confound suppressor: with GRAYSCALE_INPUT the loader must strip color on every
    # split so the model cannot separate classes by stain color (FIX.md Tier 2).
    import numpy as np
    from PIL import Image
    from src.data import CellDataset

    scratch = os.path.join(os.path.dirname(__file__), "_tmp_cell.png")
    Image.new("RGB", (40, 40), (200, 40, 40)).save(scratch)  # strongly colored
    try:
        row = pd.DataFrame({"image_path": [scratch], "source": ["unit"]}).iloc[0]

        cfg_on = _config()
        cfg_on.IMAGE_SIZE = 32
        cfg_on.GRAYSCALE_INPUT = True
        gray = np.asarray(CellDataset(pd.DataFrame([row]), cfg_on, augment=False)._prefix_image(row)).astype(int)
        assert (gray[..., 0] == gray[..., 1]).all() and (gray[..., 1] == gray[..., 2]).all()

        cfg_off = _config()
        cfg_off.IMAGE_SIZE = 32
        cfg_off.GRAYSCALE_INPUT = False
        color = np.asarray(CellDataset(pd.DataFrame([row]), cfg_off, augment=False)._prefix_image(row)).astype(int)
        assert not ((color[..., 0] == color[..., 1]).all() and (color[..., 1] == color[..., 2]).all())
    finally:
        if os.path.exists(scratch):
            os.remove(scratch)


def test_domain_control_detects_and_rejects_shortcut():
    # The morphology-free control must flag a shortcut when class is tied to a color offset and
    # must NOT flag one when features carry no class signal (FIX.md Tier 1).
    from src.domain_control import demo

    demo()
