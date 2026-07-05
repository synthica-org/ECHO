
import os
import json
import random
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np


def configure_matplotlib_cache():
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(Config.BASE_DIR, ".mpl_cache")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir


def configure_torch_cache():
    if "TORCH_HOME" not in os.environ:
        cache_dir = os.path.join(Config.BASE_DIR, ".torch_cache")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["TORCH_HOME"] = cache_dir


def set_global_seed(seed: int, deterministic: bool = True):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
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
    SEED = 42
    DETERMINISTIC = True

    IMAGE_SIZE = 224
    IN_CHANNELS = 3

    # Domain-shortcut suppressors (dataset-confound controls; see FIX.md).
    # STAIN_ROBUST_AUGMENT: aggressive color/stain augmentation on the train split so raw
    #   stain color is not discriminative. GRAYSCALE_INPUT: drop color entirely on every split
    #   (train and eval). Both default off to preserve the reported pipeline; enable to retrain a
    #   color/stain-invariant model and check whether forward accuracy survives.
    STAIN_ROBUST_AUGMENT = False
    GRAYSCALE_INPUT = False

    MATEK_CLASSES = [
        "BAS",
        "EBO",
        "EOS",
        "KSC",
        "LYA",
        "LYT",
        "MMZ",
        "MOB",
        "MON",
        "MYB",
        "MYO",
        "NGB",
        "NGS",
        "PMB",
        "PMO",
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

    # Full label-generation space. All label parsing/mapping (folder tokens,
    # diagnosis strings, cell-type->cancer heuristics, manifest label maps) runs
    # in these 7 raw indices so the existing hardcoded maps stay correct.
    RAW_CANCER_CLASSES = ["Healthy", "AML", "CML", "ALL", "CLL", "MDS", "MPN"]
    NUM_RAW_CANCER = 7
    # Active clinical classes the model is scoped to: the subset with genuine
    # diagnosis-sourced ground truth. AML/CML/CLL/MPN are dropped (weak or too
    # patient-sparse for stable held-out evaluation).
    # support). Each entry is an index into RAW_CANCER_CLASSES; rows are filtered to
    # these and reindexed to a contiguous 0..NUM_CANCER-1 space at data load time
    # (see data.scope_to_active_cancer_classes). Order below defines the new indices:
    #   Healthy=0, ALL=1, MDS=2
    ACTIVE_CANCER_RAW_INDICES = [0, 3, 5]
    # NB: a list *display* (not a comprehension) so it can reference the class-level
    # RAW_CANCER_CLASSES; comprehensions run in their own scope and cannot.
    CANCER_CLASSES = [
        RAW_CANCER_CLASSES[0],  # Healthy
        RAW_CANCER_CLASSES[3],  # ALL
        RAW_CANCER_CLASSES[5],  # MDS
    ]
    NUM_CANCER = len(CANCER_CLASSES)
    HEMA_STAGES = [
        "HSC",
        "Blast",
        "Promyelocyte",
        "Myelocyte",
        "Metamyelocyte",
        "Band",
        "Mature",
    ]
    NUM_HEMA = 7
    SEVERITY = ["None", "Low", "Moderate", "High", "Critical"]
    NUM_SEVERITY = 5
    PROGNOSIS = ["Favorable", "Intermediate", "Unfavorable", "Very_Poor"]
    NUM_PROGNOSIS = 4
    BMP_CLASSES = [
        "Normal",
        "Myeloid_Hyperplasia",
        "Lymphoid_Hyperplasia",
        "Erythroid_Hyperplasia",
        "Dysplastic",
        "Blastic",
    ]
    NUM_BMP = 6

    BATCH_SIZE = 32
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 5e-4
    NUM_EPOCHS = 40
    MAX_TRAIN_BATCHES_PER_EPOCH = None
    MAX_VAL_BATCHES_PER_EPOCH = None
    WARMUP_EPOCHS = 5
    LABEL_SMOOTHING = 0.1
    FOCAL_GAMMA = 2.0
    USE_MIXUP = (
        False 
    )
    MIXUP_ALPHA = 0.2
    EARLY_STOP_PATIENCE = 8
    EARLY_STOP_MIN_DELTA = 1e-4
    OVERFIT_GAP_LIMIT = 0.20
    OVERFIT_PATIENCE = 3
    GRAD_CLIP_NORM = 2.0

    AUTO_PERFORMANCE_TUNING = True
    USE_AMP = True
    USE_CHANNELS_LAST = True
    USE_TORCH_COMPILE = False
    DATALOADER_WORKERS = -1
    PREFETCH_FACTOR = 2
    PERSISTENT_WORKERS = True
    PIN_MEMORY = True
    NON_BLOCKING_DEVICE_TRANSFER = True
    SPEED_STABILITY_WARN_RATIO = 1.20

    PRETRAINED = True

    CNN_FEATURE_DIM = 512
    MORPH_DIM = 256
    TRUNK_DIM = 256
    CNN_DROPOUT = 0.4
    MORPH_DROPOUT = 0.3
    HEAD_HIDDEN = [256, 128]
    HEAD_DROPOUT = 0.5

    LABEL_EMBED_DIM = 64
    FLOW_LAYERS = 8
    FLOW_HIDDEN = 256
    FLOW_DROPOUT = 0.3
    FLOW_NLL_WEIGHT = 0.05
    # Per-sample clamp on the flow negative-log-likelihood. The log-density term is
    # unbounded (via the coupling log-det), so without a clamp it can dominate the
    # classification objective and drive the total loss arbitrarily negative.
    FLOW_NLL_CLAMP = 50.0
    # The flow is an inverse-inference/density head. It must not be blended into
    # the discriminative cancer classifier; doing so diluted the classifier with a
    # weaker generative score and collapsed the full/CINN variants.
    FLOW_BLEND = 0.0
    COMPUTE_FLOW_CLASSIFIER = False
    FUSION_BLEND = 0.25 
    FUSION_LOSS_WEIGHT = 0.35

    HOMOLOGATE_SOURCES = True
    HOMOLOG_STATS = "homolog_stats.json"
    USE_CANCER_CORPUS = True
    CNMC_PATIENT_REGEX = r"UID_(?P<pid>[A-Za-z0-9]+)_\d+_\d+_(all|hem)"
    CANCER_WEIGHT = 1.5
    CNN_CANCER_WEIGHT = 0.5 
    HEMA_WEIGHT = 0.8
    SEVERITY_WEIGHT = 0.7
    PROGNOSIS_WEIGHT = 0.6
    BMP_WEIGHT = 0.5
    CELL_TYPE_WEIGHT = 0.5
    USE_LABEL_CONFIDENCE_WEIGHTS = True
    MIN_LABEL_CONFIDENCE_WEIGHT = 0.20
    AUXILIARY_LOSS_REQUIRES_MORPHOLOGY_LABELS = True
    USE_WEIGHTED_SAMPLER = True
    USE_CLASS_WEIGHTED_LOSS = True
    CLASS_WEIGHT_METHOD = "effective_number"
    CLASS_WEIGHT_BETA = 0.999
    CLASS_WEIGHT_CAP = 50.0
    NN_WARMUP_EPOCHS = 3
    # how many train batches of branch embeddings to fit the embedded classical
    # models on; the deep features are dense so a few hundred batches is plenty and
    # keeps the second-stage fit from crawling over the whole corpus.
    EMBEDDED_FIT_MAX_BATCHES = 200
    # The differentiable per-branch classical heads (logistic + soft tree) are not
    # wired into the training loss, so computing them on every forward only burns
    # FLOPs.  Leave this off and the default train/eval path skips them with no change
    # to the loss, gradients, or any reported metric; flip it on only if you actually
    # fold those head logits into the objective.
    COMPUTE_BRANCH_HEADS = False

    # Patient-level multiple-instance learning. When on, a "batch" is a handful of
    # patients, each a bag of cell/field instances, and the loss is on the pooled
    # patient prediction rather than on individual cells.
    USE_MIL = False
    MIL_POOL_MODE = "attention"  # attention | mean | max
    MIL_MAX_INSTANCES_PER_BAG = 32
    MIL_BAGS_PER_BATCH = 4
    BOOTSTRAP_RESAMPLES = 2000
    CI_ALPHA = 0.05 
    PRIMARY_EVAL_SPLIT = "balanced_test"
    BALANCED_EVAL_UNIT = "patient"
    BALANCED_EVAL_MAX_IMAGES_PER_PATIENT = 20
    MIN_EVAL_PER_CLASS = 25
    # Upper bound on patients/groups drawn per class for the patient-balanced eval.
    # The effective per-class count is min(this, smallest present class). Scoping to
    # 3 diagnosis-supported classes raises that floor; this cap keeps larger classes
    # from dominating while still allowing a materially bigger balanced-test n.
    BALANCED_EVAL_MAX_PATIENTS_PER_CLASS = 60
    DIRECT_DIAGNOSIS_LABEL_SOURCES = [
        "diagnosis",
        "clinical",
        "clinical_diagnosis",
        "pathology",
        "molecular",
        "controlled_clinical_diagnosis",
    ]
    MIN_DIRECT_DIAGNOSIS_PATIENTS_PER_CLASS = 5

    # Same-day Option 2 run: subsample patients to 25% for a faster end-to-end pass.
    # Set back to None for a full-fidelity run.
    SAMPLE_FRACTION = 0.25

    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    SPLIT_SEARCH_TRIES = 64
    PATIENT_ID_REGEX = None

    FAST_FEATURE_MODE = "image"
    FAST_FEATURE_IMAGE_SIZE = 64
    FAST_MAX_TRAIN_SAMPLES = 20000
    FAST_MAX_EVAL_SAMPLES = 10000
    FAST_BOOTSTRAP_RESAMPLES = 500
    FAST_USE_SOURCE_FEATURES = False
    ALLOW_TARGET_DERIVED_FAST_FEATURES = False
    LEAKAGE_GUARD_STRICT = True
    ENABLE_XGBOOST = False
    FAST_MODEL_NAMES = [
        "decision_tree",
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
        "logistic_regression",
        "linear_svm",
        "xgboost",
    ]

    BENCHMARK_WARMUP_BATCHES = 3
    BENCHMARK_REPEATS = 5
    BENCHMARK_MAX_BATCHES = 32

    DEVICE = None 

    BASE_DIR = os.path.dirname(os.path.abspath(__file__)).rsplit(os.sep + "src", 1)[0]
    RESULTS_DIR = os.path.join(BASE_DIR, "results_v5")
    MODEL_DIR = os.path.join(RESULTS_DIR, "models")
    PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
    METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
    BENCHMARK_DIR = os.path.join(RESULTS_DIR, "benchmarks")
    DATA_DIR = os.path.join(BASE_DIR, "data")
    DATASET_MANIFEST = os.path.join(DATA_DIR, "datasets.json")
    NORMALIZED_DATA_DIR = os.path.join(DATA_DIR, "normalized")
    MATEK_PATH = os.path.join(DATA_DIR, "matek19")
    PBC_PATH = os.path.join(DATA_DIR, "pbc")
    BONE_MARROW_PATH = os.path.join(DATA_DIR, "bone_marrow")
    CANCER_CORPUS_PATH = os.path.join(
        DATA_DIR, "cancer_corpus", "leukemia_classification"
    )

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
configure_torch_cache()
