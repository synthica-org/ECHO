"""Conditional diagnostic model for peripheral-blood and bone-marrow smears.

The pipeline stacks three complementary views of a single-cell image:

  * a lightweight YOLO-style convolutional classifier for cell type, lineage
    stage and bone-marrow pattern (cheap, runs on every image);
  * an EfficientNet-B0 feature extractor, mostly frozen, fine-tuned for the
    cancer endpoint;
  * a conditional invertible network (cINN) whose coupling layers are
    conditioned on hand-engineered morphological priors plus the YOLO
    embedding. Its final hematologic-malignancy call ensembles four heads --
    a neural net, a logistic forecaster, a soft decision tree and prototype
    (SVM-style) distances -- and it also predicts severity and prognosis.

Auxiliary labels (lineage stage, severity, prognosis, marrow pattern) are not
annotated directly; they are derived from the cell type through the
literature-based mappings in ``BiologicalMapper``, which lets every head train
from cell-type-labelled data (Matek-19, PBC, a bone-marrow set).
"""

import os
import sys
import math
import time
import gc
import warnings
from collections import Counter, defaultdict
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.optim.lr_scheduler import OneCycleLR
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    confusion_matrix,
    balanced_accuracy_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from scipy.stats import entropy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-darkgrid")


class Config:
    IMAGE_SIZE = 224
    IN_CHANNELS = 3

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

    CANCER_CLASSES = ["Healthy", "AML", "CML", "ALL", "CLL", "MDS", "MPN"]
    NUM_CANCER = 7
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
    WARMUP_EPOCHS = 5
    LABEL_SMOOTHING = 0.1
    MIXUP_ALPHA = 0.2
    EARLY_STOP_PATIENCE = 8
    K_FOLDS = 5

    CNN_FEATURE_DIM = 512
    CNN_DROPOUT = 0.4
    YOLO_FEATURE_DIM = 256
    YOLO_DROPOUT = 0.3
    CINN_CONDITION_DIM = 128
    CINN_NUM_COUPLING = 8
    CINN_COUPLING_HIDDEN = 256
    CINN_DROPOUT = 0.4
    HEAD_HIDDEN = [512, 256, 128]
    HEAD_DROPOUT = 0.5

    CANCER_WEIGHT = 1.5  # cancer is the clinical endpoint, so it dominates the loss
    HEMA_WEIGHT = 0.8
    SEVERITY_WEIGHT = 0.7
    PROGNOSIS_WEIGHT = 0.6
    BMP_WEIGHT = 0.5
    CELL_TYPE_WEIGHT = 0.5
    MARGIN_WEIGHT = 0.1  # pushes the cINN class prototypes apart
    INVERTIBILITY_WEIGHT = 0.01  # keeps the coupling layers near volume-preserving

    # The data is dominated by healthy/mature cells, so imbalance is fought on
    # two fronts: a resampling sampler and an inverse-frequency loss.
    USE_WEIGHTED_SAMPLER = True
    USE_CLASS_WEIGHTED_LOSS = True
    CLASS_WEIGHT_CAP = 50.0
    NN_WARMUP_EPOCHS = 3  # warm up the NN head alone before blending the ensemble

    BENCHMARK_WARMUP_BATCHES = 3
    BENCHMARK_REPEATS = 5
    BENCHMARK_MAX_BATCHES = 32

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    RESULTS_DIR = os.path.join(BASE_DIR, "results_v5")
    MODEL_DIR = os.path.join(BASE_DIR, "results_v5", "models")
    PLOTS_DIR = os.path.join(BASE_DIR, "results_v5", "plots")
    METRICS_DIR = os.path.join(BASE_DIR, "results_v5", "metrics")
    BENCHMARK_DIR = os.path.join(BASE_DIR, "results_v5", "benchmarks")
    DATA_DIR = os.path.join(BASE_DIR, "data")
    MATEK_PATH = os.path.join(BASE_DIR, "data", "matek19", "matek19")
    BONE_MARROW_PATH = os.path.join(BASE_DIR, "data", "bone_marrow")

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


class BiologicalMapper:
    """Hand-curated priors that turn a cell type into the auxiliary labels.

    These tables are fixed domain knowledge (hematopoietic maturation order,
    typical malignant associations, marrow patterns), not learned parameters --
    they bootstrap weak labels for tasks we have no direct annotation for.
    """

    CELL_TO_HEMA = {
        "MYB": 1,
        "MOB": 1,
        "PMO": 2,
        "PMB": 2,
        "MYO": 3,
        "MMZ": 4,
        "NGB": 5,
        "NGS": 6,
        "EOS": 6,
        "BAS": 6,
        "MON": 6,
        "LYT": 6,
        "LYA": 6,
        "EBO": 1,
        "KSC": 6,
    }

    CELL_TO_CANCER = {
        "MYB": (1, 0.85),
        "MOB": (1, 0.80),
        "PMO": (2, 0.60),
        "PMB": (2, 0.55),
        "MYO": (2, 0.40),
        "MMZ": (2, 0.35),
        "LYA": (4, 0.65),
        "KSC": (4, 0.70),
        "EBO": (5, 0.50),
        "NGB": (0, 0.90),
        "NGS": (0, 0.95),
        "EOS": (0, 0.85),
        "BAS": (6, 0.40),
        "MON": (0, 0.80),
        "LYT": (0, 0.90),
    }

    CELL_TO_BMP = {
        "MYB": 5,
        "MOB": 5,
        "PMO": 1,
        "PMB": 1,
        "MYO": 1,
        "MMZ": 1,
        "NGB": 0,
        "NGS": 0,
        "EOS": 0,
        "BAS": 0,
        "MON": 0,
        "LYT": 0,
        "LYA": 2,
        "EBO": 3,
        "KSC": 4,
    }

    @staticmethod
    def get_severity(cell_type: str, cancer_label: int) -> int:
        if cancer_label == 0:
            return 0
        if cell_type in {"MYB", "MOB", "EBO"}:
            return 3 if cancer_label in [1, 5] else 2
        if cell_type in {"PMO", "PMB", "MYO"}:
            return 2
        return 1

    @staticmethod
    def get_prognosis(cancer_label: int, severity: int) -> int:
        if cancer_label == 0:
            return 0
        if cancer_label == 1 and severity >= 3:
            return 3
        if cancer_label == 1:
            return 2
        if cancer_label == 2:
            return 1
        if cancer_label in [3, 4]:
            return 0 if severity <= 2 else 3
        return 1

    @staticmethod
    def get_condition_vector(cell_type: str) -> np.ndarray:
        # 25-d conditioning signal: a 15-d cell-type one-hot followed by 10
        # hand-engineered morphology priors (maturity, lineage, granularity,
        # nuclear:cytoplasm ratio, chromatin) the cINN couples on.
        vector = np.zeros(25, dtype=np.float32)
        cell_index = (
            Config.MATEK_CLASSES.index(cell_type)
            if cell_type in Config.MATEK_CLASSES
            else 0
        )
        vector[cell_index] = 1.0

        hema = BiologicalMapper.CELL_TO_HEMA.get(cell_type, 6)
        vector[15] = hema / 6.0
        vector[16] = 1.0 if cell_type in {"MYB", "MOB", "EBO"} else 0.0

        maturity_map = {
            "MYB": 0,
            "MOB": 0,
            "EBO": 0.1,
            "PMO": 0.2,
            "PMB": 0.2,
            "MYO": 0.4,
            "MMZ": 0.6,
            "NGB": 0.8,
            "NGS": 1.0,
            "EOS": 1.0,
            "BAS": 1.0,
            "MON": 0.9,
            "LYT": 1.0,
            "LYA": 0.7,
            "KSC": 0.5,
        }
        vector[17] = maturity_map.get(cell_type, 0.5)

        myeloid = {
            "MYB",
            "PMO",
            "PMB",
            "MYO",
            "MMZ",
            "NGB",
            "NGS",
            "EOS",
            "BAS",
            "MOB",
            "MON",
        }
        lymphoid = {"LYT", "LYA", "KSC"}
        erythroid = {"EBO"}
        vector[18] = 1.0 if cell_type in myeloid else 0.0
        vector[19] = 1.0 if cell_type in lymphoid else 0.0
        vector[20] = 1.0 if cell_type in erythroid else 0.0

        gran_map = {
            "NGS": 0.8,
            "EOS": 0.9,
            "BAS": 0.7,
            "NGB": 0.6,
            "MYO": 0.4,
            "PMO": 0.3,
            "MMZ": 0.5,
            "MYB": 0.1,
            "MOB": 0.1,
            "MON": 0.3,
            "LYT": 0.1,
            "LYA": 0.2,
            "EBO": 0.1,
            "KSC": 0.0,
            "PMB": 0.3,
        }
        vector[21] = gran_map.get(cell_type, 0.3)

        nuc_map = {
            "MYB": 0.9,
            "MOB": 0.85,
            "EBO": 0.8,
            "PMO": 0.7,
            "PMB": 0.7,
            "MYO": 0.6,
            "MMZ": 0.5,
            "NGB": 0.4,
            "NGS": 0.35,
            "EOS": 0.4,
            "BAS": 0.4,
            "MON": 0.5,
            "LYT": 0.7,
            "LYA": 0.75,
            "KSC": 0.3,
        }
        vector[22] = nuc_map.get(cell_type, 0.5)
        vector[23] = 1.0 - vector[22]

        chrom_map = {
            "MYB": 0.3,
            "MOB": 0.3,
            "LYT": 0.8,
            "LYA": 0.6,
            "NGS": 0.7,
            "NGB": 0.6,
            "PMO": 0.4,
            "MYO": 0.5,
            "MMZ": 0.55,
            "EOS": 0.65,
            "BAS": 0.6,
            "MON": 0.5,
            "EBO": 0.35,
            "KSC": 0.2,
            "PMB": 0.4,
        }
        vector[24] = chrom_map.get(cell_type, 0.5)
        return vector


CONDITION_DIM = 25


class LargeScaleDatasetLoader:
    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(self, config: Config):
        self.config = config
        self.mapper = BiologicalMapper()

    def _make_record(self, image_path: str, cell_type: str, source: str) -> dict:
        cancer_label, cancer_conf = self.mapper.CELL_TO_CANCER.get(cell_type, (0, 0.5))
        severity = self.mapper.get_severity(cell_type, cancer_label)
        return {
            "image_path": image_path,
            "cell_type": cell_type,
            "cell_type_idx": Config.MATEK_CLASSES.index(cell_type),
            "cancer_label": cancer_label,
            "cancer_confidence": cancer_conf,
            "hema_stage": self.mapper.CELL_TO_HEMA.get(cell_type, 6),
            "bmp_label": self.mapper.CELL_TO_BMP.get(cell_type, 0),
            "severity": severity,
            "prognosis": self.mapper.get_prognosis(cancer_label, severity),
            "condition_vector": self.mapper.get_condition_vector(cell_type),
            "source": source,
        }

    def load_matek_dataset(self, path: str) -> pd.DataFrame:
        print("\nLoading Matek-19 dataset...")
        if not os.path.exists(path):
            print(f"  Path not found: {path}")
            return pd.DataFrame()

        _reverse: Dict[str, str] = {}
        for code in Config.MATEK_CLASSES:
            _reverse[code.lower()] = code
        for code, fullname in Config.MATEK_FULL_NAMES.items():
            _reverse[fullname.lower()] = code
            _reverse[fullname.lower().replace(" ", "_")] = code
            _reverse[fullname.lower().replace(" ", "")] = code

        records, skipped = [], []
        for entry in sorted(os.listdir(path)):
            class_path = os.path.join(path, entry)
            if not os.path.isdir(class_path):
                continue

            cell_type: Optional[str] = None
            entry_lower = entry.lower().strip()

            if entry_lower[:3] in {c.lower() for c in Config.MATEK_CLASSES}:
                cell_type = entry_lower[:3].upper()
            if cell_type is None:
                cell_type = _reverse.get(entry_lower)
            if cell_type is None:
                for key, val in _reverse.items():
                    if key in entry_lower:
                        cell_type = val
                        break

            if cell_type is None:
                skipped.append(entry)
                continue

            images = [
                f
                for f in os.listdir(class_path)
                if os.path.splitext(f)[1].lower() in self.IMAGE_EXTS
            ]
            if not images:
                continue

            for img_name in images:
                records.append(
                    self._make_record(
                        os.path.join(class_path, img_name), cell_type, "matek19"
                    )
                )

            cancer_label, _ = self.mapper.CELL_TO_CANCER.get(cell_type, (0, 0.5))
            print(
                f"  {cell_type} ({Config.MATEK_FULL_NAMES.get(cell_type, '?'):30s}): "
                f"{len(images):5d} imgs | cancer={Config.CANCER_CLASSES[cancer_label]:8s}"
            )

        if skipped:
            print(f"  Skipped {len(skipped)} unrecognised dirs: {skipped}")
        if not records:
            print("  WARNING: no records loaded from Matek-19.")
            return pd.DataFrame()

        df = pd.DataFrame(records)
        print(
            f"  Matek-19 total: {len(df):,} images across {df['cell_type'].nunique()} cell types"
        )
        return df

    def load_pbc(self, path: str) -> pd.DataFrame:
        print("\nLoading PBC dataset...")
        if not os.path.exists(path):
            return pd.DataFrame()

        pbc_to_matek = {
            "basophil": "BAS",
            "eosinophil": "EOS",
            "lymphocyte": "LYT",
            "monocyte": "MON",
            "neutrophil": "NGS",
            "ig": "MYO",
        }
        records = []
        for class_dir in sorted(os.listdir(path)):
            class_path = os.path.join(path, class_dir)
            if not os.path.isdir(class_path):
                continue
            cell_type = next(
                (v for k, v in pbc_to_matek.items() if k in class_dir.lower()), None
            )
            if cell_type is None:
                continue
            for img_name in os.listdir(class_path):
                if os.path.splitext(img_name)[1].lower() in self.IMAGE_EXTS:
                    records.append(
                        self._make_record(
                            os.path.join(class_path, img_name), cell_type, "pbc"
                        )
                    )

        df = pd.DataFrame(records)
        print(f"  PBC total: {len(df):,} images")
        return df

    def load_bone_marrow(self, path: str) -> pd.DataFrame:
        print("\nLoading Bone Marrow dataset...")
        if not os.path.exists(path):
            return pd.DataFrame()

        bm_to_matek = {
            "myb": "MYB",
            "myeloblast": "MYB",
            "pmo": "PMO",
            "promyelocyte": "PMO",
            "myo": "MYO",
            "myelocyte": "MYO",
            "mmz": "MMZ",
            "metamyelocyte": "MMZ",
            "ngb": "NGB",
            "band": "NGB",
            "ngs": "NGS",
            "segmented": "NGS",
            "eos": "EOS",
            "eosinophil": "EOS",
            "bas": "BAS",
            "basophil": "BAS",
            "mon": "MON",
            "monocyte": "MON",
            "lyt": "LYT",
            "lymphocyte": "LYT",
            "lya": "LYA",
            "ebo": "EBO",
            "erythroblast": "EBO",
            "ksc": "KSC",
            "smudge": "KSC",
            "mob": "MOB",
            "monoblast": "MOB",
            "pmb": "PMB",
        }
        records = []
        for root, _, files in os.walk(path):
            images = [
                f for f in files if os.path.splitext(f)[1].lower() in self.IMAGE_EXTS
            ]
            if not images:
                continue
            dir_name = os.path.basename(root).lower()
            cell_type = next(
                (v for k, v in bm_to_matek.items() if k in dir_name), "NGS"
            )
            for img_name in images:
                records.append(
                    self._make_record(
                        os.path.join(root, img_name), cell_type, "bone_marrow"
                    )
                )

        df = pd.DataFrame(records)
        print(f"  Bone Marrow total: {len(df):,} images")
        return df

    def create_combined_dataset(
        self,
        matek_path: Optional[str] = None,
        pbc_path: Optional[str] = None,
        bone_marrow_path: Optional[str] = None,
    ) -> pd.DataFrame:
        dfs = []

        if matek_path and os.path.exists(matek_path):
            df_m = self.load_matek_dataset(matek_path)
            if len(df_m):
                dfs.append(df_m)

        if pbc_path and os.path.exists(pbc_path):
            df_p = self.load_pbc(pbc_path)
            if len(df_p):
                dfs.append(df_p)

        if bone_marrow_path and os.path.exists(bone_marrow_path):
            df_b = self.load_bone_marrow(bone_marrow_path)
            if len(df_b):
                dfs.append(df_b)

        if not dfs:
            print("\nERROR: All dataset loaders returned empty DataFrames.")
            print(f"  Looked for Matek-19 at: {matek_path}")
            print("  Make sure the folder exists and contains class subdirectories.")
            return pd.DataFrame()

        df = pd.concat(dfs, ignore_index=True)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        print(f"\nCombined dataset: {len(df):,} images")
        print("Cancer distribution:")
        for i, name in enumerate(Config.CANCER_CLASSES):
            count = (df["cancer_label"] == i).sum()
            if count:
                print(f"  {name:12s}: {count:6,}  ({count/len(df)*100:.1f}%)")
        print(f"Cell types present : {df['cell_type'].nunique()}")
        print(f"Sources            : {dict(Counter(df['source']))}")
        return df

    @staticmethod
    def split_stratified(
        df: pd.DataFrame,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train_df, temp_df = train_test_split(
            df, test_size=1 - train_ratio, stratify=df["cancer_label"], random_state=42
        )
        test_ratio = 1.0 - train_ratio - val_ratio
        val_df, test_df = train_test_split(
            temp_df,
            test_size=test_ratio / (1.0 - train_ratio),
            stratify=temp_df["cancer_label"],
            random_state=42,
        )

        print(
            f"\nSplit — Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}"
        )
        return (
            train_df.reset_index(drop=True),
            val_df.reset_index(drop=True),
            test_df.reset_index(drop=True),
        )


class CellDataset(Dataset):
    def __init__(self, df: pd.DataFrame, config: Config, augment: bool = True):
        self.df = df
        self.config = config
        self.augment = augment

        if augment:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((config.IMAGE_SIZE + 16, config.IMAGE_SIZE + 16)),
                    transforms.RandomCrop(config.IMAGE_SIZE),
                    transforms.RandomHorizontalFlip(0.5),
                    transforms.RandomVerticalFlip(0.3),
                    transforms.RandomRotation(30),
                    transforms.ColorJitter(
                        brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1
                    ),
                    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                    transforms.RandomGrayscale(p=0.05),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        try:
            image = Image.open(row["image_path"]).convert("RGB")
        except Exception:
            image = Image.new("RGB", (self.config.IMAGE_SIZE, self.config.IMAGE_SIZE))
        image = self.transform(image)
        return {
            "image": image,
            "cell_type": torch.tensor(row["cell_type_idx"], dtype=torch.long),
            "cancer": torch.tensor(row["cancer_label"], dtype=torch.long),
            "hema_stage": torch.tensor(row["hema_stage"], dtype=torch.long),
            "bmp": torch.tensor(row["bmp_label"], dtype=torch.long),
            "severity": torch.tensor(row["severity"], dtype=torch.long),
            "prognosis": torch.tensor(row["prognosis"], dtype=torch.long),
            "condition": torch.tensor(row["condition_vector"], dtype=torch.float32),
            "cancer_confidence": torch.tensor(
                row["cancer_confidence"], dtype=torch.float32
            ),
        }


class YoloClassifier(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(config.YOLO_DROPOUT)
        self.cell_type_head = nn.Linear(256, config.NUM_CELL_TYPES)
        self.hema_head = nn.Linear(256, config.NUM_HEMA)
        self.bmp_head = nn.Linear(256, config.NUM_BMP)
        self.feature_projection = nn.Sequential(
            nn.Linear(256, config.YOLO_FEATURE_DIM),
            nn.LayerNorm(config.YOLO_FEATURE_DIM),
            nn.SiLU(),
        )

    def forward(self, x):
        feat = self.dropout(self.flatten(self.features(x)))
        return {
            "cell_type_logits": self.cell_type_head(feat),
            "hema_logits": self.hema_head(feat),
            "bmp_logits": self.bmp_head(feat),
            "features": self.feature_projection(feat),
        }


class CNNFeatureExtractor(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.backbone = models.efficientnet_b0(weights="IMAGENET1K_V1")
        for param in list(self.backbone.parameters())[:-20]:
            param.requires_grad = False
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.projection = nn.Sequential(
            nn.Linear(in_features, config.CNN_FEATURE_DIM),
            nn.LayerNorm(config.CNN_FEATURE_DIM),
            nn.SiLU(),
            nn.Dropout(config.CNN_DROPOUT),
        )
        self.cancer_head = nn.Linear(config.CNN_FEATURE_DIM, config.NUM_CANCER)

    def forward(self, x):
        feat = self.projection(self.backbone(x))
        return feat, self.cancer_head(feat)


class CouplingBlock(nn.Module):
    def __init__(self, dim, condition_dim, hidden_dim, dropout=0.3):
        super().__init__()
        self.split = dim // 2
        input_dim = self.split + condition_dim
        self.scale_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, dim - self.split),
            nn.Tanh(),
        )
        self.translate_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, dim - self.split),
        )

    def forward(self, x, condition):
        x1, x2 = x[:, : self.split], x[:, self.split :]
        ctx = torch.cat([x1, condition], dim=1)
        s = self.scale_net(ctx)
        t = self.translate_net(ctx)
        z2 = x2 * torch.exp(s.clamp(-5, 5)) + t
        return torch.cat([x1, z2], dim=1), s.sum(dim=1)


class EnhancedCINN(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        self.condition_encoder = nn.Sequential(
            nn.Linear(CONDITION_DIM, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(64, config.CINN_CONDITION_DIM),
            nn.LayerNorm(config.CINN_CONDITION_DIM),
            nn.SiLU(),
        )
        self.yolo_integrator = nn.Sequential(
            nn.Linear(config.YOLO_FEATURE_DIM, config.CINN_CONDITION_DIM),
            nn.LayerNorm(config.CINN_CONDITION_DIM),
            nn.SiLU(),
        )

        total_condition = config.CINN_CONDITION_DIM * 2
        self.coupling_layers = nn.ModuleList(
            [
                CouplingBlock(
                    config.CNN_FEATURE_DIM,
                    total_condition,
                    config.CINN_COUPLING_HIDDEN,
                    config.CINN_DROPOUT,
                )
                for _ in range(config.CINN_NUM_COUPLING)
            ]
        )

        combined_dim = config.CNN_FEATURE_DIM + total_condition
        self.logistic_forecast = nn.Sequential(
            nn.Linear(combined_dim, 128),
            nn.ReLU(),
            nn.Linear(128, config.NUM_CANCER),
        )
        self.tree_splits = nn.Parameter(torch.randn(8, combined_dim))
        self.tree_thresholds = nn.Parameter(torch.zeros(8))
        self.tree_leaves = nn.Parameter(torch.randn(16, config.NUM_CANCER))
        self.tree_temperature = 1.0
        self.class_centers = nn.Parameter(
            torch.randn(config.NUM_CANCER, combined_dim) * 0.1
        )
        self.margin_scale = nn.Parameter(torch.ones(1))
        self.cancer_head = self._build_head(combined_dim, config.NUM_CANCER, config)
        self.severity_head = self._build_head(combined_dim, config.NUM_SEVERITY, config)
        self.prognosis_head = self._build_head(
            combined_dim, config.NUM_PROGNOSIS, config
        )

    def _build_head(self, input_dim, num_classes, config):
        layers, prev = [], input_dim
        for h in config.HEAD_HIDDEN:
            layers += [
                nn.Linear(prev, h),
                nn.LayerNorm(h),
                nn.SiLU(),
                nn.Dropout(config.HEAD_DROPOUT),
            ]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        return nn.Sequential(*layers)

    def soft_decision_tree(self, x):
        decisions = torch.sigmoid(
            (x @ self.tree_splits.T - self.tree_thresholds) / self.tree_temperature
        )
        leaf_weights = []
        for i in range(16):
            w = torch.ones(x.size(0), device=x.device)
            for j in range(min(4, decisions.size(1))):
                w = w * (decisions[:, j] if (i >> j) & 1 else 1 - decisions[:, j])
            leaf_weights.append(w)
        leaf_weights = F.softmax(torch.stack(leaf_weights, dim=1), dim=1)
        return leaf_weights @ self.tree_leaves

    def svm_distances(self, x):
        return -torch.cdist(x, self.class_centers) * self.margin_scale

    @staticmethod
    def _standardize(logits):
        # z-score each head's logits so four classifiers on very different
        # scales (a linear forecaster vs. negative distances) blend fairly.
        mean = logits.mean(dim=1, keepdim=True)
        std = logits.std(dim=1, keepdim=True)
        return (logits - mean) / (std + 1e-6)

    def forward(self, cnn_features, condition_vector, yolo_features, nn_only=False):
        condition = torch.cat(
            [
                self.condition_encoder(condition_vector),
                self.yolo_integrator(yolo_features),
            ],
            dim=1,
        )

        z = cnn_features
        total_log_det = torch.zeros(cnn_features.size(0), device=cnn_features.device)
        for layer in self.coupling_layers:
            z, ld = layer(z, condition)
            total_log_det += ld

        combined = torch.cat([z, condition], dim=1)
        cancer_nn = self.cancer_head(combined)
        cancer_lr = self.logistic_forecast(combined)
        cancer_tree = self.soft_decision_tree(combined)
        cancer_svm = self.svm_distances(combined)
        if nn_only:
            # During warmup the auxiliary heads are still random, so lean on the
            # neural head alone instead of letting them drag the blend around.
            cancer_logits = cancer_nn
        else:
            cancer_logits = (
                0.40 * self._standardize(cancer_nn)
                + 0.25 * self._standardize(cancer_lr)
                + 0.20 * self._standardize(cancer_tree)
                + 0.15 * self._standardize(cancer_svm)
            )

        # Compute each auxiliary head once; with dropout active a second call
        # would draw a different mask and desync logits from probs.
        severity_logits = self.severity_head(combined)
        prognosis_logits = self.prognosis_head(combined)

        return {
            "cancer_logits": cancer_logits,
            "cancer_probs": F.softmax(cancer_logits, dim=1),
            "cancer_nn_logits": cancer_nn,
            "cancer_lr_logits": cancer_lr,
            "cancer_tree_logits": cancer_tree,
            "cancer_svm_logits": cancer_svm,
            "severity_logits": severity_logits,
            "severity_probs": F.softmax(severity_logits, dim=1),
            "prognosis_logits": prognosis_logits,
            "prognosis_probs": F.softmax(prognosis_logits, dim=1),
            "log_det_jacobian": total_log_det,
            "latent": z,
            "combined_features": combined,
        }


class CompleteDiagnosticModelV5(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.yolo = YoloClassifier(config)
        self.cnn = CNNFeatureExtractor(config)
        self.cinn = EnhancedCINN(config)
        self.config = config

    def forward(self, images, condition_vector, nn_only=False):
        yolo_out = self.yolo(images)
        cnn_features, cnn_cancer = self.cnn(images)
        cinn_out = self.cinn(
            cnn_features, condition_vector, yolo_out["features"], nn_only=nn_only
        )
        return {
            "yolo_cell_type": yolo_out["cell_type_logits"],
            "yolo_hema": yolo_out["hema_logits"],
            "yolo_bmp": yolo_out["bmp_logits"],
            "cnn_cancer": cnn_cancer,
            "cnn_features": cnn_features,
            **cinn_out,
        }

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


class LabelSmoothingFocalLoss(nn.Module):
    def __init__(self, num_classes, smoothing=0.1, gamma=2.0, class_weights=None):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.gamma = gamma
        if class_weights is not None and not torch.is_tensor(class_weights):
            class_weights = torch.as_tensor(class_weights, dtype=torch.float32)
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits, targets):
        with torch.no_grad():
            smooth = torch.zeros_like(logits)
            smooth.fill_(self.smoothing / (self.num_classes - 1))
            smooth.scatter_(1, targets.unsqueeze(1), 1 - self.smoothing)
        log_probs = F.log_softmax(logits, dim=1)
        focal_weight = (1 - torch.exp(log_probs)) ** self.gamma
        per_sample = -(smooth * log_probs * focal_weight).sum(dim=1)
        if self.class_weights is not None:
            per_sample = per_sample * self.class_weights[targets]
        return per_sample.mean()


class MarginLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, class_centers):
        dists = torch.cdist(class_centers, class_centers)
        mask = ~torch.eye(
            class_centers.size(0), dtype=torch.bool, device=class_centers.device
        )
        return F.relu(self.margin - dists[mask].min())


class ConfidenceCalibrator:
    @staticmethod
    def compute_ece(probabilities, labels, n_bins=15):
        bin_edges = np.linspace(0, 1, n_bins + 1)
        pred_conf = probabilities.max(axis=1)
        pred_labels = probabilities.argmax(axis=1)
        correct = (pred_labels == labels).astype(float)
        ece = 0.0
        for i in range(n_bins):
            mask = (pred_conf > bin_edges[i]) & (pred_conf <= bin_edges[i + 1])
            if mask.sum() == 0:
                continue
            ece += (mask.sum() / len(labels)) * abs(
                correct[mask].mean() - pred_conf[mask].mean()
            )
        return ece

    @staticmethod
    def compute_prediction_entropy(probabilities):
        return entropy(probabilities, axis=1).mean()

    @staticmethod
    def overfitting_score(train_acc, val_acc, train_loss, val_loss):
        acc_gap = max(0.0, train_acc - val_acc)
        loss_gap = max(0.0, val_loss - train_loss) / max(train_loss, 1e-6)
        return min(1.0, (acc_gap * 2 + loss_gap) / 3)

    @staticmethod
    def plot_reliability_diagram(probabilities, labels, save_path, n_bins=15):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        pred_conf = probabilities.max(axis=1)
        pred_labels = probabilities.argmax(axis=1)
        correct = (pred_labels == labels).astype(float)
        bins = np.linspace(0, 1, n_bins + 1)
        bin_accs, bin_confs = [], []
        for i in range(n_bins):
            mask = (pred_conf > bins[i]) & (pred_conf <= bins[i + 1])
            if mask.sum() == 0:
                continue
            bin_accs.append(correct[mask].mean())
            bin_confs.append(pred_conf[mask].mean())

        ax1.bar(
            bin_confs,
            bin_accs,
            width=1 / n_bins,
            alpha=0.7,
            color="steelblue",
            edgecolor="black",
            label="model",
        )
        ax1.plot([0, 1], [0, 1], "r--", label="perfect calibration")
        ax1.set_xlabel("Mean Predicted Probability")
        ax1.set_ylabel("Fraction Correct")
        ax1.set_title("Reliability Diagram")
        ax1.legend()

        ax2.hist(pred_conf, bins=50, alpha=0.7, color="steelblue", edgecolor="black")
        ax2.axvline(
            pred_conf.mean(),
            color="red",
            linestyle="--",
            label=f"avg={pred_conf.mean():.3f}",
        )
        ax2.set_xlabel("Confidence")
        ax2.set_ylabel("Count")
        ax2.set_title("Confidence Distribution")
        ax2.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()


class TrainerV5:
    def __init__(
        self,
        model: CompleteDiagnosticModelV5,
        config: Config,
        cancer_class_weights=None,
    ):
        self.model = model.to(config.DEVICE)
        self.config = config
        self.device = config.DEVICE

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
        )

        self.cancer_loss = LabelSmoothingFocalLoss(
            config.NUM_CANCER,
            config.LABEL_SMOOTHING,
            class_weights=cancer_class_weights,
        ).to(config.DEVICE)
        self.hema_loss = LabelSmoothingFocalLoss(
            config.NUM_HEMA, config.LABEL_SMOOTHING
        )
        self.bmp_loss = LabelSmoothingFocalLoss(config.NUM_BMP, config.LABEL_SMOOTHING)
        self.severity_loss = LabelSmoothingFocalLoss(
            config.NUM_SEVERITY, config.LABEL_SMOOTHING
        )
        self.prognosis_loss = LabelSmoothingFocalLoss(
            config.NUM_PROGNOSIS, config.LABEL_SMOOTHING
        )
        self.cell_type_loss = LabelSmoothingFocalLoss(
            config.NUM_CELL_TYPES, config.LABEL_SMOOTHING
        )
        self.margin_loss = MarginLoss(margin=2.0)
        self.calibrator = ConfidenceCalibrator()

        self.history = defaultdict(list)
        self.best_val_loss = float("inf")
        self.best_val_score = -float("inf")
        self.patience_counter = 0

    def _supervised_loss(self, outputs, targets):
        """Weighted sum of the per-task classification losses for one label set.

        Kept separate from the regularizers so mixup can convex-combine the two
        label sets without double-counting the target-independent terms.
        """
        cfg = self.config
        return (
            self.cancer_loss(outputs["cancer_logits"], targets["cancer"])
            * cfg.CANCER_WEIGHT
            + self.hema_loss(outputs["yolo_hema"], targets["hema"]) * cfg.HEMA_WEIGHT
            + self.bmp_loss(outputs["yolo_bmp"], targets["bmp"]) * cfg.BMP_WEIGHT
            + self.severity_loss(outputs["severity_logits"], targets["severity"])
            * cfg.SEVERITY_WEIGHT
            + self.prognosis_loss(outputs["prognosis_logits"], targets["prognosis"])
            * cfg.PROGNOSIS_WEIGHT
            + self.cell_type_loss(outputs["yolo_cell_type"], targets["cell_type"])
            * cfg.CELL_TYPE_WEIGHT
        )

    def train_epoch(self, loader, scheduler=None, nn_only=False):
        self.model.train()
        cfg = self.config
        total_loss = 0.0
        all_preds, all_labels = [], []

        for batch in tqdm(loader, desc="Train", leave=False):
            images = batch["image"].to(self.device)
            condition = batch["condition"].to(self.device)
            targets = {
                "cancer": batch["cancer"].to(self.device),
                "hema": batch["hema_stage"].to(self.device),
                "bmp": batch["bmp"].to(self.device),
                "severity": batch["severity"].to(self.device),
                "prognosis": batch["prognosis"].to(self.device),
                "cell_type": batch["cell_type"].to(self.device),
            }

            # mixup (Zhang et al., 2018): blend a shuffled partner into the image
            # *and* its condition vector, then split the loss with the same lam so
            # the soft target matches what the network is shown. Mixing pixels
            # while keeping the original hard labels would just inject label noise.
            mixed = cfg.MIXUP_ALPHA > 0 and np.random.random() > 0.5
            if mixed:
                lam = float(np.random.beta(cfg.MIXUP_ALPHA, cfg.MIXUP_ALPHA))
                idx = torch.randperm(images.size(0), device=self.device)
                images = lam * images + (1 - lam) * images[idx]
                condition = lam * condition + (1 - lam) * condition[idx]

            self.optimizer.zero_grad()
            outputs = self.model(images, condition, nn_only=nn_only)

            reg = (
                self.margin_loss(self.model.cinn.class_centers) * cfg.MARGIN_WEIGHT
                + (outputs["log_det_jacobian"] ** 2).mean() * cfg.INVERTIBILITY_WEIGHT
            )
            if mixed:
                partner = {k: v[idx] for k, v in targets.items()}
                loss = (
                    lam * self._supervised_loss(outputs, targets)
                    + (1 - lam) * self._supervised_loss(outputs, partner)
                    + reg
                )
            else:
                loss = self._supervised_loss(outputs, targets) + reg

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
            self.optimizer.step()
            if scheduler is not None:
                scheduler.step()

            total_loss += loss.item()
            all_preds.extend(outputs["cancer_logits"].argmax(1).cpu().numpy())
            all_labels.extend(targets["cancer"].cpu().numpy())

        avg_loss = total_loss / len(loader)
        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        counts = Counter(all_preds)
        self.history["train_class_freq"].append(
            [counts.get(i, 0) for i in range(cfg.NUM_CANCER)]
        )
        return avg_loss, acc, f1

    @torch.no_grad()
    def evaluate(self, loader, prefix="Val", record_class_freq=False):
        self.model.eval()
        total_loss = 0.0
        results = defaultdict(list)

        for batch in tqdm(loader, desc=prefix, leave=False):
            images = batch["image"].to(self.device)
            condition = batch["condition"].to(self.device)
            outputs = self.model(images, condition)

            for out_key, label_key in [
                ("cancer_logits", "cancer"),
                ("severity_logits", "severity"),
                ("prognosis_logits", "prognosis"),
                ("yolo_hema", "hema_stage"),
                ("yolo_bmp", "bmp"),
            ]:
                results[f"{label_key}_preds"].extend(
                    outputs[out_key].argmax(1).cpu().numpy()
                )
                results[f"{label_key}_labels"].extend(batch[label_key].cpu().numpy())

            results["cancer_probs"].extend(outputs["cancer_probs"].cpu().numpy())
            total_loss += self.cancer_loss(
                outputs["cancer_logits"], batch["cancer"].to(self.device)
            ).item()

        avg_loss = total_loss / len(loader)
        metrics = {"loss": avg_loss}

        for task in ["cancer", "severity", "prognosis", "hema_stage", "bmp"]:
            preds = np.array(results[f"{task}_preds"])
            labels = np.array(results[f"{task}_labels"])
            metrics[f"{task}_acc"] = accuracy_score(labels, preds)
            metrics[f"{task}_f1"] = f1_score(
                labels, preds, average="weighted", zero_division=0
            )
            metrics[f"{task}_macro_f1"] = f1_score(
                labels, preds, average="macro", zero_division=0
            )
            metrics[f"{task}_balanced_acc"] = balanced_accuracy_score(labels, preds)
            metrics[f"{task}_n_pred_classes"] = int(len(np.unique(preds)))

        if results["cancer_probs"]:
            probs = np.array(results["cancer_probs"])
            labels = np.array(results["cancer_labels"])
            metrics["ece"] = self.calibrator.compute_ece(probs, labels)
            metrics["mean_entropy"] = self.calibrator.compute_prediction_entropy(probs)

        if record_class_freq:
            counts = Counter(results["cancer_preds"])
            self.history["val_class_freq"].append(
                [counts.get(i, 0) for i in range(self.config.NUM_CANCER)]
            )
        return metrics, results

    def train(self, train_loader, val_loader, test_loader):
        print(f"\n{'='*60}")
        print(f"TRAINING ON {self.device.upper()}")
        total, trainable = self.model.count_parameters()
        print(f"Parameters: {total:,} total  |  {trainable:,} trainable")
        print(f"{'='*60}\n")

        scheduler = OneCycleLR(
            self.optimizer,
            max_lr=self.config.LEARNING_RATE * 10,
            epochs=self.config.NUM_EPOCHS,
            steps_per_epoch=len(train_loader),
            pct_start=0.1,
            anneal_strategy="cos",
        )
        lr_history = []

        for epoch in range(self.config.NUM_EPOCHS):
            t0 = time.time()
            nn_only = epoch < self.config.NN_WARMUP_EPOCHS
            train_loss, train_acc, train_f1 = self.train_epoch(
                train_loader, scheduler, nn_only=nn_only
            )
            current_lr = self.optimizer.param_groups[0]["lr"]
            lr_history.append(current_lr)

            val_metrics, _ = self.evaluate(val_loader, "Val", record_class_freq=True)
            test_metrics = {}
            if (epoch + 1) % 5 == 0 or epoch == 0:
                test_metrics, _ = self.evaluate(
                    test_loader, "Test", record_class_freq=False
                )

            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["train_f1"].append(train_f1)
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_acc"].append(val_metrics["cancer_acc"])
            self.history["val_f1"].append(val_metrics["cancer_f1"])
            self.history["val_macro_f1"].append(val_metrics["cancer_macro_f1"])
            self.history["val_balanced_acc"].append(val_metrics["cancer_balanced_acc"])
            self.history["lr"].append(current_lr)
            if "ece" in val_metrics:
                self.history["val_ece"].append(val_metrics["ece"])
            if "mean_entropy" in val_metrics:
                self.history["val_entropy"].append(val_metrics["mean_entropy"])

            overfit = self.calibrator.overfitting_score(
                train_acc, val_metrics["cancer_acc"], train_loss, val_metrics["loss"]
            )
            self.history["overfit_score"].append(overfit)

            elapsed = time.time() - t0
            print(
                f"Ep {epoch+1:3d}/{self.config.NUM_EPOCHS}{' [nn-warmup]' if nn_only else ''} "
                f"| Train loss={train_loss:.4f} acc={train_acc:.4f} "
                f"| Val loss={val_metrics['loss']:.4f} acc={val_metrics['cancer_acc']:.4f} "
                f"macroF1={val_metrics['cancer_macro_f1']:.4f} "
                f"balAcc={val_metrics['cancer_balanced_acc']:.4f} "
                f"| ECE={val_metrics.get('ece', 0):.4f} "
                f"| Overfit={overfit:.3f} "
                f"| LR={current_lr:.2e} | {elapsed:.1f}s"
            )

            if test_metrics:
                print(
                    f"       Test cancer_acc={test_metrics['cancer_acc']:.4f} "
                    f"sev={test_metrics['severity_acc']:.4f} "
                    f"prog={test_metrics['prognosis_acc']:.4f}"
                )

            val_score = val_metrics["cancer_macro_f1"]
            self.best_val_loss = min(self.best_val_loss, val_metrics["loss"])
            if val_score > self.best_val_score and not nn_only:
                self.best_val_score = val_score
                self.patience_counter = 0
                torch.save(
                    self.model.state_dict(),
                    os.path.join(self.config.MODEL_DIR, "best_model.pth"),
                )
                print(f"  -> Best model saved (val_macroF1={val_score:.4f})")
            elif not nn_only:
                self.patience_counter += 1
                if self.patience_counter >= self.config.EARLY_STOP_PATIENCE:
                    print(f"\n  Early stopping at epoch {epoch+1}")
                    break

        print("\n" + "=" * 60)
        print("FINAL EVALUATION")
        best_path = os.path.join(self.config.MODEL_DIR, "best_model.pth")
        if not os.path.exists(best_path):
            print("  No best checkpoint recorded; saving current weights.")
            torch.save(self.model.state_dict(), best_path)
        self.model.load_state_dict(
            torch.load(best_path, map_location=self.device)
        )
        final_metrics, final_results = self.evaluate(
            test_loader, "Final Test", record_class_freq=False
        )

        print("\nFinal Test Results:")
        for task in ["cancer", "severity", "prognosis", "hema_stage", "bmp"]:
            print(
                f"  {task:15s}: acc={final_metrics[f'{task}_acc']:.4f}  "
                f"f1={final_metrics[f'{task}_f1']:.4f}  "
                f"macroF1={final_metrics[f'{task}_macro_f1']:.4f}  "
                f"balAcc={final_metrics[f'{task}_balanced_acc']:.4f}"
            )
        print(f"  ECE: {final_metrics.get('ece', 0):.4f}")

        self.plot_confusion_matrix(final_results)
        self.plot_convergence(lr_history)
        self.plot_overfitting_analysis()
        self.plot_class_frequency_per_epoch()

        if final_results["cancer_probs"]:
            probs = np.array(final_results["cancer_probs"])
            labels = np.array(final_results["cancer_labels"])
            self.calibrator.plot_reliability_diagram(
                probs,
                labels,
                os.path.join(self.config.PLOTS_DIR, "reliability_diagram.png"),
            )

        self.save_probability_data(final_results)
        return final_metrics, final_results

    def plot_convergence(self, lr_history):
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        epochs = range(1, len(self.history["train_loss"]) + 1)

        for ax, t_key, v_key, ylabel, title in [
            (axes[0, 0], "train_loss", "val_loss", "Loss", "Loss Convergence"),
            (axes[0, 1], "train_acc", "val_acc", "Accuracy", "Accuracy Convergence"),
            (axes[1, 1], "train_f1", "val_f1", "F1", "F1 Score Convergence"),
        ]:
            ax.plot(epochs, self.history[t_key], label="Train", linewidth=2)
            ax.plot(epochs, self.history[v_key], label="Val", linewidth=2)
            ax.set_title(title, fontsize=13)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.legend()
            ax.grid(True, alpha=0.3)

        axes[1, 0].plot(
            range(1, len(lr_history) + 1), lr_history, color="green", linewidth=2
        )
        axes[1, 0].set_title("Learning Rate Schedule", fontsize=13)
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("LR")
        axes[1, 0].set_yscale("log")
        axes[1, 0].grid(True, alpha=0.3)

        plt.suptitle("Training Convergence Analysis", fontsize=15, fontweight="bold")
        plt.tight_layout()
        plt.savefig(
            os.path.join(self.config.PLOTS_DIR, "convergence_curves.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()
        print("Saved convergence_curves.png")

    def plot_overfitting_analysis(self):
        n = len(self.history["overfit_score"])
        ep = np.arange(1, n + 1)
        fig, axes = plt.subplots(2, 3, figsize=(22, 12))

        ax = axes[0, 0]
        ax.plot(ep, self.history["overfit_score"], color="crimson", linewidth=2)
        ax.axhline(0.3, color="orange", linestyle="--", label="Warning")
        ax.axhline(0.5, color="red", linestyle="--", label="Critical")
        ax.fill_between(
            ep, 0, self.history["overfit_score"], alpha=0.15, color="crimson"
        )
        ax.set_title("Overfitting Score")
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[0, 1]
        gap = [
            max(0, t - v)
            for t, v in zip(self.history["train_acc"], self.history["val_acc"])
        ]
        colors = ["crimson" if g > 0.1 else "steelblue" for g in gap]
        ax.bar(ep, gap, color=colors, alpha=0.75, edgecolor="white")
        ax.axhline(0.1, color="orange", linestyle="--", label="10% gap")
        ax.set_title("Train-Val Accuracy Gap")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        ax = axes[0, 2]
        lg = [
            max(0, v - t)
            for t, v in zip(self.history["train_loss"], self.history["val_loss"])
        ]
        ax.plot(ep, lg, color="darkorange", linewidth=2)
        ax.fill_between(ep, 0, lg, alpha=0.15, color="darkorange")
        ax.set_title("Val Loss Excess")
        ax.grid(True, alpha=0.3)

        ax = axes[1, 0]
        if self.history.get("val_ece"):
            ece_ep = np.arange(1, len(self.history["val_ece"]) + 1)
            ax.plot(ece_ep, self.history["val_ece"], color="purple", linewidth=2)
            ax.axhline(0.05, color="green", linestyle="--", label="Good")
            ax.axhline(0.10, color="orange", linestyle="--", label="OK")
            ax.set_title("Expected Calibration Error")
            ax.legend()
        else:
            ax.text(
                0.5,
                0.5,
                "ECE not recorded",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color="gray",
            )
            ax.set_title("ECE")
        ax.grid(True, alpha=0.3)

        ax = axes[1, 1]
        if self.history.get("val_entropy"):
            ax.plot(
                ep[: len(self.history["val_entropy"])],
                self.history["val_entropy"],
                color="teal",
                linewidth=2,
            )
            ax.set_title("Mean Prediction Entropy (Val)")
        else:
            ax.text(
                0.5,
                0.5,
                "Entropy not recorded",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color="gray",
            )
            ax.set_title("Prediction Entropy")
        ax.grid(True, alpha=0.3)

        ax = axes[1, 2]
        ax.plot(
            ep[: len(self.history["lr"])],
            self.history["lr"],
            color="darkgreen",
            linewidth=2,
        )
        ax.set_yscale("log")
        ax.set_title("Learning Rate Schedule")
        ax.grid(True, alpha=0.3)

        plt.suptitle("Training Diagnostics", fontsize=15, fontweight="bold")
        plt.tight_layout()
        plt.savefig(
            os.path.join(self.config.PLOTS_DIR, "overfitting_analysis.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()
        print("Saved overfitting_analysis.png")

    def plot_class_frequency_per_epoch(self):
        if not self.history.get("train_class_freq"):
            return
        train_freq = np.array(self.history["train_class_freq"])
        val_freq = np.array(self.history["val_class_freq"])
        epochs = np.arange(1, train_freq.shape[0] + 1)
        palette = sns.color_palette("tab10", self.config.NUM_CANCER)

        fig, axes = plt.subplots(2, 1, figsize=(18, 12), sharex=True)
        for c_idx, c_name in enumerate(self.config.CANCER_CLASSES):
            for ax, freq in zip(axes, [train_freq, val_freq]):
                ax.plot(
                    epochs,
                    freq[:, c_idx],
                    label=c_name,
                    color=palette[c_idx],
                    linewidth=1.8,
                    marker="o",
                    markersize=3,
                )

        for ax, title in zip(axes, ["Train", "Val"]):
            ax.set_ylabel("Predicted Count")
            ax.set_title(
                f"{title} Prediction Frequency per Epoch",
                fontsize=13,
                fontweight="bold",
            )
            ax.legend(ncol=4, fontsize=9)
            ax.grid(True, alpha=0.3)
        axes[1].set_xlabel("Epoch")

        plt.tight_layout()
        plt.savefig(
            os.path.join(self.config.PLOTS_DIR, "class_frequency_per_epoch.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()
        print("Saved class_frequency_per_epoch.png")

    def plot_confusion_matrix(self, results, split_name="Test"):
        preds = np.array(results["cancer_preds"])
        labels = np.array(results["cancer_labels"])
        cm = confusion_matrix(labels, preds, labels=list(range(self.config.NUM_CANCER)))
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

        fig, axes = plt.subplots(1, 2, figsize=(22, 9))
        for ax, data, fmt, title in zip(
            axes,
            [cm, cm_norm],
            ["d", ".2f"],
            [
                f"Confusion Matrix - Raw ({split_name})",
                f"Confusion Matrix - Normalized ({split_name})",
            ],
        ):
            sns.heatmap(
                data,
                annot=True,
                fmt=fmt,
                cmap="Blues",
                xticklabels=self.config.CANCER_CLASSES,
                yticklabels=self.config.CANCER_CLASSES,
                linewidths=0.5,
                ax=ax,
                cbar_kws={"shrink": 0.8},
            )
            ax.set_xlabel("Predicted Label", fontsize=12)
            ax.set_ylabel("True Label", fontsize=12)
            ax.set_title(title, fontsize=13, fontweight="bold")
            ax.tick_params(axis="x", rotation=45)

        plt.tight_layout()
        fname = f"confusion_matrix_{split_name.lower()}.png"
        plt.savefig(
            os.path.join(self.config.PLOTS_DIR, fname), dpi=150, bbox_inches="tight"
        )
        plt.close()
        print(f"Saved {fname}")

    def save_probability_data(self, results):
        if not results["cancer_probs"]:
            return
        probs = np.array(results["cancer_probs"])
        labels = np.array(results["cancer_labels"])
        assert len(probs) == len(labels), (
            f"probs/labels length mismatch: {len(probs)} vs {len(labels)}"
        )
        preds = probs.argmax(axis=1)

        df = pd.DataFrame(probs, columns=[f"prob_{c}" for c in Config.CANCER_CLASSES])
        df["true_label"] = labels
        df["predicted"] = preds
        df["correct"] = (labels == preds).astype(int)
        df["confidence"] = probs.max(axis=1)
        df["entropy"] = entropy(probs, axis=1)

        path = os.path.join(self.config.METRICS_DIR, "probability_outputs.csv")
        df.to_csv(path, index=False)
        print(f"Saved probability data -> {path}")

        n_pred = int(np.unique(preds).size)
        conf_std = float(df["confidence"].std())
        if n_pred < 2 or conf_std < 1e-3:
            print(
                f"  [WARNING] Possible model collapse: {n_pred} distinct predicted "
                f"class(es), confidence std={conf_std:.2e} (model may be ignoring inputs)"
            )

        self._save_per_class_metrics(labels, preds)

    def _save_per_class_metrics(self, labels, preds):
        report = classification_report(
            labels,
            preds,
            labels=list(range(self.config.NUM_CANCER)),
            target_names=self.config.CANCER_CLASSES,
            output_dict=True,
            zero_division=0,
        )
        label_counts = Counter(labels.tolist())
        rows = []
        for i, name in enumerate(self.config.CANCER_CLASSES):
            r = report.get(name, {})
            rows.append(
                {
                    "class": name,
                    "support": int(label_counts.get(i, 0)),
                    "precision": round(r.get("precision", 0.0), 4),
                    "recall": round(r.get("recall", 0.0), 4),
                    "f1": round(r.get("f1-score", 0.0), 4),
                }
            )
        pc_df = pd.DataFrame(rows)
        path = os.path.join(self.config.METRICS_DIR, "per_class_metrics.csv")
        pc_df.to_csv(path, index=False)

        macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
        bal_acc = balanced_accuracy_score(labels, preds)
        present = sorted(set(labels.tolist()) | set(preds.tolist()))
        print(
            f"  Macro-F1={macro_f1:.4f}  Balanced-Acc={bal_acc:.4f}  "
            f"Classes present={len(present)}/{self.config.NUM_CANCER}"
        )
        print(f"  Saved per-class metrics -> {path}")


class ArchitectureBenchmark:
    def __init__(self, config: Config):
        self.config = config
        self.checkpoint_path = os.path.join(config.MODEL_DIR, "best_model.pth")

    @staticmethod
    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            torch.mps.synchronize()

    @staticmethod
    def _cleanup():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _stage_batches(self, loader):
        batches = []
        for i, batch in enumerate(loader):
            if i >= self.config.BENCHMARK_MAX_BATCHES:
                break
            images = batch["image"].to(self.config.DEVICE)
            condition = batch["condition"].to(self.config.DEVICE)
            cancer = batch["cancer"].clone()  # labels stay on CPU for sklearn
            batches.append((images, condition, cancer))
        return batches

    def _load_weights(self, model, prefix):
        state = torch.load(self.checkpoint_path, map_location=self.config.DEVICE)
        if prefix:
            state = {
                k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)
            }
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            print(f"    note: {len(unexpected)} unexpected key(s) ignored")

    def _flops_g(self, model, sample, logit_fn):
        try:
            from thop import profile
        except Exception:
            return None

        images, condition, _ = sample
        one_img, one_cond = images[:1], condition[:1]

        class _Wrapper(nn.Module):
            def __init__(self, m, fn, cond):
                super().__init__()
                self.m, self.fn, self.cond = m, fn, cond

            def forward(self, x):
                return self.fn(self.m, x, self.cond)

        try:
            macs, _ = profile(
                _Wrapper(model, logit_fn, one_cond), inputs=(one_img,), verbose=False
            )
            return 2 * macs / 1e9  # one MAC is a multiply plus an add
        except Exception:
            return None

    def _run_one(self, model, batches, name, logit_fn):
        model.eval().to(self.config.DEVICE)
        n_samples = sum(img.size(0) for img, _, _ in batches)

        all_preds, all_labels = [], []
        with torch.no_grad():
            for images, condition, cancer in batches:
                logits = logit_fn(model, images, condition)
                all_preds.extend(logits.argmax(1).cpu().numpy())
                all_labels.extend(cancer.numpy())

        with torch.no_grad():
            for images, condition, _ in batches[: self.config.BENCHMARK_WARMUP_BATCHES]:
                logit_fn(model, images, condition)

        times = []
        with torch.no_grad():
            for _ in range(self.config.BENCHMARK_REPEATS):
                self._sync()
                t0 = time.perf_counter()
                for images, condition, _ in batches:
                    logit_fn(model, images, condition)
                self._sync()
                times.append(time.perf_counter() - t0)

        times = np.array(times)
        throughput = n_samples / times
        latency_ms = times / n_samples * 1e3
        return {
            "name": name,
            "accuracy": accuracy_score(all_labels, all_preds),
            "f1": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
            "macro_f1": f1_score(
                all_labels, all_preds, average="macro", zero_division=0
            ),
            "params": sum(p.numel() for p in model.parameters()),
            "gflops": self._flops_g(model, batches[0], logit_fn),
            "throughput_mean": float(throughput.mean()),
            "throughput_std": float(throughput.std()),
            "latency_ms_mean": float(latency_ms.mean()),
            "latency_ms_std": float(latency_ms.std()),
            "n_samples": n_samples,
            "preds": all_preds,
            "labels": all_labels,
        }

    def run_all(self, train_loader, val_loader, test_loader):
        print(f"\n{'='*60}\nARCHITECTURE COMPARISON BENCHMARK\n{'='*60}\n")

        trained = os.path.exists(self.checkpoint_path)
        if not trained:
            print(
                "[WARNING] best_model.pth not found -> benchmarking UNTRAINED models. "
                "Accuracy/F1 are meaningless; only relative speed is informative.\n"
            )

        batches = self._stage_batches(test_loader)
        n_samples = sum(img.size(0) for img, _, _ in batches)
        print(
            f"Staged {len(batches)} batches ({n_samples} samples) on "
            f"{self.config.DEVICE} | warmup={self.config.BENCHMARK_WARMUP_BATCHES} "
            f"repeats={self.config.BENCHMARK_REPEATS}\n"
        )

        specs = [
            ("CNN Only", CNNFeatureExtractor, "cnn.", lambda m, img, cond: m(img)[1]),
            (
                "YOLO Only",
                YoloClassifier,
                "yolo.",
                lambda m, img, cond: m(img)["cell_type_logits"][
                    :, : self.config.NUM_CANCER
                ],
            ),
            (
                "Full Pipeline (=YOLO+CNN+CINN)",
                CompleteDiagnosticModelV5,
                "",
                lambda m, img, cond: m(img, cond)["cancer_logits"],
            ),
        ]

        results = []
        for i, (name, ctor, prefix, logit_fn) in enumerate(specs, 1):
            print(f"{i}/{len(specs)}: {name}...")
            model = ctor(self.config)
            if trained:
                self._load_weights(model, prefix)
            results.append(self._run_one(model, batches, name, logit_fn))
            del model
            self._cleanup()

        print(f"\n{'='*101}")
        print(
            f"{'Architecture':<32} {'Acc':>7} {'MacroF1':>8} {'Params(M)':>10} "
            f"{'GFLOPs':>8} {'Lat ms/img':>14} {'Samples/s':>18}"
        )
        print("=" * 101)
        for r in results:
            gflops = f"{r['gflops']:.2f}" if r["gflops"] else "n/a"
            print(
                f"{r['name']:<32} {r['accuracy']:>7.3f} {r['macro_f1']:>8.3f} "
                f"{r['params']/1e6:>10.3f} {gflops:>8} "
                f"{r['latency_ms_mean']:>8.3f}±{r['latency_ms_std']:<5.3f} "
                f"{r['throughput_mean']:>10.1f}±{r['throughput_std']:<6.1f}"
            )
        print(
            "\nNote: 'Full Pipeline' runs YOLO + CNN + CINN sequentially, so it is a "
            "superset of\nthe other two -- its lower throughput is expected by "
            "construction, not a regression."
        )

        self._plot(results, trained)
        return results

    def _plot(self, results, trained=True):
        names = [r["name"] for r in results]
        palette = sns.color_palette("viridis", len(names))
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))

        acc_title = "Accuracy" if trained else "Accuracy (UNTRAINED - not meaningful)"
        panels = [
            (axes[0, 0], [r["accuracy"] for r in results], None, "Accuracy", acc_title),
            (
                axes[0, 1],
                [r["macro_f1"] for r in results],
                None,
                "Macro F1",
                "Macro F1 (balanced across classes)",
            ),
            (
                axes[1, 0],
                [r["params"] / 1e6 for r in results],
                None,
                "Params (M)",
                "Model Size",
            ),
            (
                axes[1, 1],
                [r["throughput_mean"] for r in results],
                [r["throughput_std"] for r in results],
                "Samples/sec",
                f"Throughput (forward-only, mean±std over {self.config.BENCHMARK_REPEATS} runs)",
            ),
        ]
        for ax, vals, errs, xlabel, title in panels:
            bars = ax.barh(
                names,
                vals,
                xerr=errs,
                color=palette,
                alpha=0.85,
                edgecolor="white",
                error_kw={"ecolor": "black", "capsize": 4},
            )
            ax.bar_label(bars, fmt="%.3f", padding=6, fontsize=9)
            ax.set_xlabel(xlabel)
            ax.set_title(title, fontweight="bold")
            ax.grid(True, alpha=0.2, axis="x")

        suptitle = "Architecture Comparison  (Full Pipeline = YOLO + CNN + CINN)"
        if not trained:
            suptitle += "  [UNTRAINED MODELS]"
        plt.suptitle(suptitle, fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(
            os.path.join(self.config.BENCHMARK_DIR, "architecture_summary.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

        n_archs = len(results)
        cols = min(3, n_archs)
        rows = math.ceil(n_archs / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 7 * rows))
        axes = np.array(axes).flatten()

        for idx, r in enumerate(results):
            cm = confusion_matrix(
                r["labels"], r["preds"], labels=list(range(self.config.NUM_CANCER))
            )
            cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
            sns.heatmap(
                cm_norm,
                annot=True,
                fmt=".2f",
                cmap="Blues",
                xticklabels=self.config.CANCER_CLASSES,
                yticklabels=self.config.CANCER_CLASSES,
                ax=axes[idx],
                cbar=False,
                linewidths=0.4,
                annot_kws={"size": 8},
            )
            axes[idx].set_title(r["name"], fontweight="bold")
            axes[idx].set_xlabel("Predicted")
            axes[idx].set_ylabel("True")
            axes[idx].tick_params(axis="x", rotation=45)

        for j in range(idx + 1, len(axes)):
            axes[j].set_visible(False)

        plt.suptitle(
            "Per-Architecture Confusion Matrices (Normalized)",
            fontsize=14,
            fontweight="bold",
        )
        plt.tight_layout()
        plt.savefig(
            os.path.join(
                self.config.BENCHMARK_DIR, "architecture_confusion_matrices.png"
            ),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()
        print("Saved architecture comparison plots")


def find_image_root(base_path: str) -> str:
    MATEK_CODES = {c.lower() for c in Config.MATEK_CLASSES}
    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    best_path, best_score = base_path, 0

    for root, dirs, _ in os.walk(base_path):
        score, image_subdirs = 0, 0
        for d in dirs:
            d_lower = d.lower().strip()
            subdir = os.path.join(root, d)
            if d_lower[:3] in MATEK_CODES or any(c in d_lower for c in MATEK_CODES):
                score += 1
            try:
                if (
                    sum(
                        1
                        for f in os.listdir(subdir)
                        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
                    )
                    > 5
                ):
                    image_subdirs += 1
            except PermissionError:
                pass
        if image_subdirs >= 5 and score > best_score:
            best_score = score
            best_path = root
        if score >= 15:
            break

    return best_path


def main():
    print("=" * 60)
    print("  CANCER DIAGNOSTIC SYSTEM V5")
    print("=" * 60)
    print(f"PyTorch : {torch.__version__}")
    if torch.cuda.is_available():
        print(
            f"Device  : {torch.cuda.get_device_name(0)}  "
            f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB VRAM)"
        )
    else:
        print("Device  : CPU only")

    config = Config()
    config.create_dirs()

    matek_path = find_image_root(config.MATEK_PATH)
    print(f"\nMatek-19 root: {matek_path}")
    if os.path.exists(matek_path):
        print("Contents:")
        for d in sorted(os.listdir(matek_path)):
            dp = os.path.join(matek_path, d)
            if os.path.isdir(dp):
                n = sum(
                    1
                    for f in os.listdir(dp)
                    if os.path.splitext(f)[1].lower()
                    in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
                )
                print(f"  [{n:5d} imgs]  {d}")

    bone_marrow_path = (
        config.BONE_MARROW_PATH if os.path.exists(config.BONE_MARROW_PATH) else None
    )
    if bone_marrow_path:
        print(f"Bone marrow  : {bone_marrow_path}")
    else:
        print("Bone marrow  : not found, skipping")

    loader = LargeScaleDatasetLoader(config)
    df = loader.create_combined_dataset(
        matek_path=matek_path,
        bone_marrow_path=bone_marrow_path,
    )

    if len(df) == 0:
        print(f"\nERROR: No data loaded. Expected Matek-19 at: {config.MATEK_PATH}")
        sys.exit(1)

    train_df, val_df, test_df = LargeScaleDatasetLoader.split_stratified(df)

    class_counts = np.array(
        [(train_df["cancer_label"] == i).sum() for i in range(config.NUM_CANCER)],
        dtype=np.float64,
    )
    class_weights = class_counts.sum() / (
        config.NUM_CANCER * np.maximum(class_counts, 1.0)
    )
    class_weights = np.minimum(class_weights, config.CLASS_WEIGHT_CAP)
    print("\nTrain cancer-class support / weight:")
    for i, name in enumerate(config.CANCER_CLASSES):
        print(
            f"  {name:8s}: {int(class_counts[i]):7d} samples  "
            f"weight={class_weights[i]:.3f}"
        )

    nw = 0 if sys.platform.startswith("win") else 2

    if config.USE_WEIGHTED_SAMPLER:
        sample_weights = class_weights[train_df["cancer_label"].to_numpy()]
        train_sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_kwargs = {"sampler": train_sampler}
    else:
        train_kwargs = {"shuffle": True}

    train_loader = DataLoader(
        CellDataset(train_df, config, augment=True),
        batch_size=config.BATCH_SIZE,
        num_workers=nw,
        pin_memory=True,
        **train_kwargs,
    )
    val_loader = DataLoader(
        CellDataset(val_df, config, augment=False),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=nw,
        pin_memory=True,
    )
    test_loader = DataLoader(
        CellDataset(test_df, config, augment=False),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=nw,
        pin_memory=True,
    )

    print(f"\nDataLoaders ready:")
    print(f"  Train : {len(train_loader)} batches  ({len(train_df):,} samples)")
    print(f"  Val   : {len(val_loader)} batches  ({len(val_df):,} samples)")
    print(f"  Test  : {len(test_loader)} batches  ({len(test_df):,} samples)")

    model = CompleteDiagnosticModelV5(config)
    total, trainable = model.count_parameters()
    print(f"\nModel: {total:,} total params  |  {trainable:,} trainable")

    cancer_class_weights = (
        class_weights if config.USE_CLASS_WEIGHTED_LOSS else None
    )
    trainer = TrainerV5(model, config, cancer_class_weights=cancer_class_weights)
    metrics, results = trainer.train(train_loader, val_loader, test_loader)

    print("\nRunning architecture benchmark...")
    benchmark = ArchitectureBenchmark(config)
    bench_results = benchmark.run_all(train_loader, val_loader, test_loader)

    print("\n" + "=" * 60)
    print("ALL DONE")
    print("=" * 60)
    print(f"Results       : {config.RESULTS_DIR}")
    print(f"Best model    : {config.MODEL_DIR}/best_model.pth")
    print(f"Plots         : {config.PLOTS_DIR}/")
    print(f"Benchmarks    : {config.BENCHMARK_DIR}/")
    print(f"Probabilities : {config.METRICS_DIR}/probability_outputs.csv")


if __name__ == "__main__":
    main()
