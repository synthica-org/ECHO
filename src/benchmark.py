"""Compute-cost benchmark: parameters, FLOPs, latency, throughput.

This benchmark is deliberately about *cost*, not accuracy: predictive quality is
reported (with CIs and fair training) by src/baselines.py and src/ablation.py. The
earlier benchmark conflated the two and reported a 0.5% "accuracy" for an
untrained head, which was misleading. Here we time forward passes for the strong
baselines and the full pipeline on identical staged batches.
"""

import os
import gc
import time

import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from .config import Config
from .models import CompleteDiagnosticModelV5
from .baselines import build_baseline


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.synchronize()


class ArchitectureBenchmark:
    def __init__(self, config: Config):
        self.config = config

    def _stage(self, loader):
        batches = []
        for i, batch in enumerate(loader):
            if i >= self.config.BENCHMARK_MAX_BATCHES:
                break
            batches.append(batch["image"].to(self.config.DEVICE))
        return batches

    def _time_model(self, forward_fn, batches, sample):
        with torch.no_grad():
            for images in batches[: self.config.BENCHMARK_WARMUP_BATCHES]:
                forward_fn(images)
        n_samples = sum(b.size(0) for b in batches)
        times = []
        with torch.no_grad():
            for _ in range(self.config.BENCHMARK_REPEATS):
                _sync()
                start = time.perf_counter()
                for images in batches:
                    forward_fn(images)
                _sync()
                times.append(time.perf_counter() - start)
        times = np.array(times)
        return {
            "throughput_mean": float((n_samples / times).mean()),
            "throughput_std": float((n_samples / times).std()),
            "latency_ms_mean": float((times / n_samples * 1e3).mean()),
            "latency_ms_std": float((times / n_samples * 1e3).std()),
            "gflops": _flops_g_safe(forward_fn, sample),
        }

    def run_all(self, test_loader, baseline_names=("efficientnet_b0", "resnet50")):
        cfg = self.config
        cfg.create_dirs()
        batches = self._stage(test_loader)
        if not batches:
            print("[benchmark] no batches staged; skipping.")
            return []
        sample = batches[0]
        print(f"\n{'='*60}\nCOMPUTE BENCHMARK ({len(batches)} batches on {cfg.DEVICE})\n{'='*60}")

        results = []
        for name in baseline_names:
            model = build_baseline(name, cfg).to(cfg.DEVICE).eval()
            stats = self._time_model(lambda x, m=model: m(x), batches, sample)
            stats["name"] = name
            stats["params"] = sum(p.numel() for p in model.parameters())
            results.append(stats)
            del model
            gc.collect()

        full = CompleteDiagnosticModelV5(cfg, variant="full").to(cfg.DEVICE).eval()
        stats = self._time_model(lambda x: full(x)["cancer_logits"], batches, sample)
        stats["name"] = "Full Pipeline (YOLO+CNN+CINN)"
        stats["params"] = sum(p.numel() for p in full.parameters())
        results.append(stats)
        del full
        gc.collect()

        print(f"\n{'Model':<34}{'Params(M)':>11}{'GFLOPs':>9}{'Lat ms/img':>14}{'Samples/s':>14}")
        print("-" * 82)
        for r in results:
            g = f"{r['gflops']:.2f}" if r["gflops"] else "n/a"
            print(f"{r['name']:<34}{r['params']/1e6:>11.2f}{g:>9}"
                  f"{r['latency_ms_mean']:>10.3f}±{r['latency_ms_std']:<3.2f}"
                  f"{r['throughput_mean']:>10.1f}")
        self._plot(results)
        return results

    def _plot(self, results):
        names = [r["name"] for r in results]
        palette = sns.color_palette("viridis", len(names))
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        for ax, key, title in [
            (axes[0], "params", "Parameters"),
            (axes[1], "latency_ms_mean", "Latency (ms/img)"),
            (axes[2], "throughput_mean", "Throughput (samples/s)")]:
            vals = [(r[key] / 1e6 if key == "params" else r[key]) for r in results]
            bars = ax.barh(names, vals, color=palette, alpha=0.85, edgecolor="white")
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
            ax.set_title(title, fontweight="bold")
            ax.grid(True, alpha=0.2, axis="x")
        plt.suptitle("Compute-cost comparison (accuracy reported separately)",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.BENCHMARK_DIR, "architecture_summary.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved architecture_summary.png")


def _flops_g_safe(forward_fn, sample):
    """FLOPs for the actual callable; wraps it as a Module for thop."""
    try:
        from thop import profile
    except Exception:
        return None

    class _W(nn.Module):
        def __init__(self, fn):
            super().__init__()
            self.fn = fn

        def forward(self, x):
            return self.fn(x)

    try:
        macs, _ = profile(_W(forward_fn), inputs=(sample[:1],), verbose=False)
        return 2 * macs / 1e9
    except Exception:
        return None
