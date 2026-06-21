"""Offline smoke test.

Runs the whole pipeline on synthetic tensors so that continuous integration can
verify the code paths (forward, invertible backward, training step, calibration,
ablation variants, baselines, Grad-CAM, robustness, inverse analysis) without any
dataset download or GPU. Real experiments live behind `python run.py train`.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config, configure_matplotlib_cache, set_global_seed

configure_matplotlib_cache()

from run import cmd_smoke


def test_pipeline_smoke():
    config = Config()
    set_global_seed(config.SEED, config.DETERMINISTIC)
    config.create_dirs()
    cmd_smoke(config)


if __name__ == "__main__":
    test_pipeline_smoke()
