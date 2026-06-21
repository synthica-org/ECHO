"""Component ablation: YOLO+CNN, CNN+CINN, YOLO+CINN, and the full model.

Answers "how much does the CINN actually add?". Each variant is trained from
scratch at the same budget, evaluated on the identical (un-shuffled) test loader
so predictions line up sample-for-sample, and the full model is compared against
every other variant with McNemar's test plus bootstrap CIs on the metric gap.
"""

import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

from .config import Config
from .models import CompleteDiagnosticModelV5, VARIANTS
from .train import TrainerV5
from . import stats as stats_mod


def run_ablation(train_loader, val_loader, test_loader, config: Config,
                 class_weights=None, variants=VARIANTS):
    config.create_dirs()
    preds_by_variant = {}
    rows = []
    labels_ref = None

    for variant in variants:
        print(f"\n{'='*60}\nABLATION VARIANT: {variant}\n{'='*60}")
        # Each variant writes to its own checkpoint so they do not clobber.
        model = CompleteDiagnosticModelV5(config, variant=variant)
        ckpt = os.path.join(config.MODEL_DIR, f"ablation_{variant}.pth")
        trainer = TrainerV5(model, config, cancer_class_weights=class_weights)
        trainer.train(train_loader, val_loader)
        torch.save(model.state_dict(), ckpt)

        _, store = trainer.evaluate(test_loader, f"Test-{variant}")
        preds = np.array(store["cancer_preds"])
        labels = np.array(store["cancer_labels"])
        labels_ref = labels if labels_ref is None else labels_ref
        preds_by_variant[variant] = preds

        ci = stats_mod.headline_metrics_with_ci(labels, preds, config.BOOTSTRAP_RESAMPLES,
                                                config.CI_ALPHA, config.SEED)
        rows.append({
            "variant": variant,
            "uses_flow": model.use_flow,
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
            "balanced_acc": balanced_accuracy_score(labels, preds),
            "macro_f1_ci": stats_mod.format_ci(ci["macro_f1"]),
        })
        del model, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(config.METRICS_DIR, "ablation_metrics.csv"), index=False)

    # Significance of the full model vs each ablated variant.
    sig_rows = []
    if "full" in preds_by_variant:
        full_preds = preds_by_variant["full"]
        for variant, preds in preds_by_variant.items():
            if variant == "full":
                continue
            mc = stats_mod.mcnemar_test(labels_ref, full_preds, preds)
            sig_rows.append({
                "comparison": f"full_vs_{variant}",
                "mcnemar_p": round(mc["p_value"], 6),
                "full_better_count": mc["b"],
                "variant_better_count": mc["c"],
                "significant_at_0.05": mc["p_value"] < 0.05,
            })
    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(os.path.join(config.METRICS_DIR, "ablation_significance.csv"), index=False)

    print("\nAblation metrics:\n", df.to_string(index=False))
    if len(sig_df):
        print("\nSignificance (full vs ablated):\n", sig_df.to_string(index=False))
    return df, sig_df
