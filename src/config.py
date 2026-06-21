"""Experiment config, seeds, and paths."""

import os
import json
import random
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np


def configure_matplotlib_cache():
    """Point Matplotlib at a writable cache dir.

    Some shared/CI machines have a read-only ``$HOME/.matplotlib``; importing
    pyplot there prints warnings and rebuilds the font cache on every run.
    """
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(Config.BASE_DIR, ".mpl_cache")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir


def set_global_seed(seed: int, deterministic: bool = True):
    """Seed Python, NumPy and Torch and (optionally) force deterministic kernels.

    Determinism trades a little speed for exact reproducibility, which matters
    far more for a results table that other people have to trust.
    """
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # cuBLAS workspace config is required for deterministic matmuls on CUDA.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Config.BASE_DIR,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def dump_run_config(extra: dict = None) -> str:
    """Write seeds, library versions, device and git commit to disk.

    This is the single artefact a reviewer needs to answer "what produced this
    number"; it is regenerated at the start of every experiment.
    """
    import torch
    import torchvision

    Config.create_dirs()
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "device": Config.DEVICE,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "seed": Config.SEED,
        "deterministic": Config.DETERMINISTIC,
        "config": Config.as_dict(),
    }
    if extra:
        payload.update(extra)
    path = os.path.join(Config.RESULTS_DIR, "run_config.json")
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2, default=str)
    return path


class Config:
    # --- reproducibility -------------------------------------------------
    SEED = 42
    DETERMINISTIC = True

    # --- image / input ---------------------------------------------------
    IMAGE_SIZE = 224
    IN_CHANNELS = 3

    # --- Matek-19 cell-type label space (the only labels the data ships) -
    MATEK_CLASSES = [
        "BAS", "EBO", "EOS", "KSC", "LYA", "LYT", "MMZ", "MOB",
        "MON", "MYB", "MYO", "NGB", "NGS", "PMB", "PMO",
    ]
    MATEK_FULL_NAMES = {
        "BAS": "Basophil",
        "EBO": "Erythroblast",
        "EOS": "Eosinophil",
        "KSC": "Smudge Cell",
        "LYA": "Atypical Lymphocyte",
        "LYT": "Typical Lymphocyte",
        "MMZ": "Metamyelocyte",
        "MOB": "Monoblast",
        "MON": "Monocyte",
        "MYB": "Myeloblast",
        "MYO": "Myelocyte",
        "NGB": "Band Neutrophil",
        "NGS": "Segmented Neutrophil",
        "PMB": "Promyelocyte (bilobed)",
        "PMO": "Promyelocyte",
    }
    NUM_CELL_TYPES = 15

    # --- derived (weakly-supervised) label spaces ------------------------
    # These are NOT patient diagnoses; see src/labels.py for provenance.
    CANCER_CLASSES = ["Healthy", "AML", "CML", "ALL", "CLL", "MDS", "MPN"]
    NUM_CANCER = 7
    HEMA_STAGES = [
        "HSC", "Blast", "Promyelocyte", "Myelocyte",
        "Metamyelocyte", "Band", "Mature",
    ]
    NUM_HEMA = 7
    SEVERITY = ["None", "Low", "Moderate", "High", "Critical"]
    NUM_SEVERITY = 5
    PROGNOSIS = ["Favorable", "Intermediate", "Unfavorable", "Very_Poor"]
    NUM_PROGNOSIS = 4
    BMP_CLASSES = [
        "Normal", "Myeloid_Hyperplasia", "Lymphoid_Hyperplasia",
        "Erythroid_Hyperplasia", "Dysplastic", "Blastic",
    ]
    NUM_BMP = 6

    # --- optimisation budget (shared by the model and every baseline) ----
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 5e-4
    NUM_EPOCHS = 40
    WARMUP_EPOCHS = 5
    LABEL_SMOOTHING = 0.1
    FOCAL_GAMMA = 2.0
    USE_MIXUP = False  # disabled by default: mixed labels are inconsistent with the flow NLL
    MIXUP_ALPHA = 0.2
    EARLY_STOP_PATIENCE = 8
    GRAD_CLIP_NORM = 2.0

    # Load ImageNet weights for the backbones. Disabled for the offline smoke
    # test so that no download is required to validate the code paths.
    PRETRAINED = True

    # --- feature dimensions ----------------------------------------------
    CNN_FEATURE_DIM = 512
    YOLO_FEATURE_DIM = 256
    TRUNK_DIM = 256          # shared discriminative/flow feature width (must be even)
    CNN_DROPOUT = 0.4
    YOLO_DROPOUT = 0.3
    HEAD_HIDDEN = [256, 128]
    HEAD_DROPOUT = 0.5

    # --- conditional flow (CINN) -----------------------------------------
    LABEL_EMBED_DIM = 64
    CINN_NUM_COUPLING = 8
    CINN_COUPLING_HIDDEN = 256
    CINN_DROPOUT = 0.3
    FLOW_NLL_WEIGHT = 0.05   # weight of the generative term in the joint loss
    FLOW_BLEND = 0.0
    FUSION_BLEND = 0.25   # blend logistic head with tree+prototype ensemble
    FUSION_LOSS_WEIGHT = 0.35

    # --- homologation ----------------------------------------------------
    HOMOLOGATE_SOURCES = True
    HOMOLOG_STATS = "homolog_stats.json"   # under METRICS_DIR

    # --- structured diagnosis corpus (C-NMC etc.) ------------------------
    USE_CANCER_CORPUS = True
    CNMC_PATIENT_REGEX = r"UID_(?P<pid>[A-Za-z0-9]+)_\d+_\d+_(all|hem)"

    # --- task loss weights -----------------------------------------------
    CANCER_WEIGHT = 1.5
    CNN_CANCER_WEIGHT = 0.5  # now an explicit, supervised term (was missing before)
    HEMA_WEIGHT = 0.8
    SEVERITY_WEIGHT = 0.7
    PROGNOSIS_WEIGHT = 0.6
    BMP_WEIGHT = 0.5
    CELL_TYPE_WEIGHT = 0.5

    # --- imbalance handling ----------------------------------------------
    USE_WEIGHTED_SAMPLER = True
    USE_CLASS_WEIGHTED_LOSS = True
    CLASS_WEIGHT_CAP = 50.0
    NN_WARMUP_EPOCHS = 3

    # --- evaluation ------------------------------------------------------
    BOOTSTRAP_RESAMPLES = 2000
    CI_ALPHA = 0.05          # 95% confidence intervals
    # Primary holdout for headline metrics (same for main model, baselines, ablation).
    PRIMARY_EVAL_SPLIT = "balanced_test"

    # --- subsampled experiments (None = use full train/val) ---------------
    SAMPLE_FRACTION = None   # e.g. 0.25 keeps 25% of train/val patients; test untouched

    # --- splitting -------------------------------------------------------
    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    # Regex applied to the image filename to recover a patient/donor id.
    # The public Matek-19 / bone-marrow exports do not ship a stable id, so this
    # is None by default and data.py reports the resulting limitation loudly.
    PATIENT_ID_REGEX = None

    # --- benchmark -------------------------------------------------------
    BENCHMARK_WARMUP_BATCHES = 3
    BENCHMARK_REPEATS = 5
    BENCHMARK_MAX_BATCHES = 32

    DEVICE = None  # resolved in _resolve_device()

    BASE_DIR = os.path.dirname(os.path.abspath(__file__)).rsplit(os.sep + "src", 1)[0]
    RESULTS_DIR = os.path.join(BASE_DIR, "results_v5")
    MODEL_DIR = os.path.join(RESULTS_DIR, "models")
    PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
    METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
    BENCHMARK_DIR = os.path.join(RESULTS_DIR, "benchmarks")
    DATA_DIR = os.path.join(BASE_DIR, "data")
    MATEK_PATH = os.path.join(DATA_DIR, "matek19")
    BONE_MARROW_PATH = os.path.join(DATA_DIR, "bone_marrow")
    CANCER_CORPUS_PATH = os.path.join(DATA_DIR, "cancer_corpus", "leukemia_classification")

    @staticmethod
    def _resolve_device():
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @staticmethod
    def create_dirs():
        for d in [
            Config.RESULTS_DIR,
            Config.MODEL_DIR,
            Config.PLOTS_DIR,
            Config.METRICS_DIR,
            Config.BENCHMARK_DIR,
        ]:
            os.makedirs(d, exist_ok=True)

    @classmethod
    def as_dict(cls) -> dict:
        out = {}
        for key in dir(cls):
            if key.isupper():
                value = getattr(cls, key)
                if isinstance(value, (int, float, str, bool, list, dict, type(None))):
                    out[key] = value
        return out


Config.DEVICE = Config._resolve_device()
