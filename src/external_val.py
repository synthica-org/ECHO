import os
import json

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
)

from .config import Config
from .data import DatasetLoader, CellDataset, find_image_root
from .models import DiagnosticModel
from . import stats


def load_model(checkpoint_path: str, config: Config, variant="full") -> DiagnosticModel:
    model = DiagnosticModel(config, variant=variant)
    state = torch.load(checkpoint_path, map_location=config.DEVICE)
    model.load_state_dict(state, strict=False)
    return model.to(config.DEVICE)


@torch.no_grad()
def evaluate_external(
    checkpoint_path: str,
    external_dir: str,
    config: Config,
    variant="full",
    batch_size=None,
) -> dict:
    config.create_dirs()
    batch_size = batch_size or config.BATCH_SIZE
    model = load_model(checkpoint_path, config, variant).eval()

    loader_builder = DatasetLoader(config)
    root = find_image_root(external_dir)
    df = loader_builder.load_matek_dataset(root)
    if not len(df):
        raise RuntimeError(
            f"no images found under {external_dir} (expected cell-type subfolders)"
        )

    dataset = CellDataset(df, config, augment=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    preds, labels = [], []
    for batch in loader:
        out = model(batch["image"].to(config.DEVICE))
        preds.extend(out["cancer_logits"].argmax(1).cpu().numpy())
        labels.extend(batch["cancer"].numpy())
    preds, labels = np.array(preds), np.array(labels)

    ci = stats.metrics_with_ci(
        labels, preds, config.BOOTSTRAP_RESAMPLES, config.CI_ALPHA, config.SEED
    )
    present = sorted(set(labels.tolist()))
    report = {
        "external_dir": external_dir,
        "n_images": int(len(df)),
        "labels_are_weak_cell_type_derived": True,
        "classes_present": [config.CANCER_CLASSES[i] for i in present],
        "accuracy_ci": ci["accuracy"],
        "macro_f1_ci": ci["macro_f1"],
        "balanced_accuracy_ci": ci["balanced_accuracy"],
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "classification_report": classification_report(
            labels,
            preds,
            labels=list(range(config.NUM_CANCER)),
            target_names=config.CANCER_CLASSES,
            output_dict=True,
            zero_division=0,
        ),
    }
    path = os.path.join(config.METRICS_DIR, "external_validation.json")
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2, default=float)
    print(f"external eval on {external_dir}:")
    print(f"  accuracy  {stats.format_ci(ci['accuracy'])}")
    print(f"  macro-F1  {stats.format_ci(ci['macro_f1'])}")
    print(f"  (labels are cell-type-derived, not confirmed diagnoses)")
    print(f"  wrote {path}")
    return report
