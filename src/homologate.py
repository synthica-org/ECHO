"""Per-source colour normalisation so Matek, bone marrow and C-NMC land in one space.

Each scanner/stain has its own RGB statistics. We estimate mean/std per source on the
train split, then linearly map every source onto a pooled reference before ImageNet norm.
"""

import json
import os
from collections import defaultdict

import numpy as np
from PIL import Image
from tqdm import tqdm

from .data import IMAGE_EXTS


class SourceHomologator:
    def __init__(self, max_pixels_per_source=500_000):
        self.max_pixels = max_pixels_per_source
        self.stats = {}       # source -> {mean: [3], std: [3]}
        self.ref_mean = None
        self.ref_std = None

    def fit(self, df):
        by_source = defaultdict(list)
        for _, row in df.iterrows():
            by_source[row["source"]].append(row["image_path"])

        for source, paths in by_source.items():
            pixels = []
            budget = self.max_pixels
            for path in tqdm(paths, desc=f"stats {source}", leave=False):
                if budget <= 0:
                    break
                try:
                    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
                except Exception:
                    continue
                flat = arr.reshape(-1, 3)
                take = min(len(flat), budget)
                if take < len(flat):
                    idx = np.random.default_rng(42).choice(len(flat), take, replace=False)
                    flat = flat[idx]
                pixels.append(flat)
                budget -= len(flat)
            if not pixels:
                self.stats[source] = {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}
                continue
            all_px = np.concatenate(pixels, axis=0)
            self.stats[source] = {
                "mean": all_px.mean(axis=0).tolist(),
                "std": np.maximum(all_px.std(axis=0), 1e-3).tolist(),
            }

        means = np.array([self.stats[s]["mean"] for s in self.stats])
        stds = np.array([self.stats[s]["std"] for s in self.stats])
        self.ref_mean = means.mean(axis=0)
        self.ref_std = stds.mean(axis=0)
        return self

    def transform_rgb(self, img_rgb, source):
        """img_rgb: float32 HxWx3 in [0,1]. Returns homologated array."""
        if source not in self.stats:
            return img_rgb
        s = self.stats[source]
        src_mean = np.array(s["mean"], dtype=np.float32)
        src_std = np.array(s["std"], dtype=np.float32)
        ref_mean = self.ref_mean.astype(np.float32)
        ref_std = self.ref_std.astype(np.float32)
        out = (img_rgb - src_mean) / src_std
        out = out * ref_std + ref_mean
        return np.clip(out, 0.0, 1.0)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(
                {"stats": self.stats, "ref_mean": self.ref_mean.tolist(), "ref_std": self.ref_std.tolist()},
                fh, indent=2,
            )

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            blob = json.load(fh)
        obj = cls()
        obj.stats = blob["stats"]
        obj.ref_mean = np.array(blob["ref_mean"])
        obj.ref_std = np.array(blob["ref_std"])
        return obj
