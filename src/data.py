"""Load images, split by patient, export split stats."""

import os
import re
import json
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

from .config import Config
from .labels import BiologicalMapper

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def extract_patient_id(image_path: str, source: str, regex: Optional[str]) -> Optional[str]:
    """Recover a patient/donor id from a filename via a configurable regex.

    Returns ``None`` when no id can be recovered, which the caller treats as
    "patient-level separation not possible for this image".
    """
    if not regex:
        return None
    match = re.search(regex, os.path.basename(image_path))
    if not match:
        return None
    # Prefer a named group "pid", else the first capture group, else whole match.
    if match.groupdict().get("pid"):
        return f"{source}:{match.group('pid')}"
    if match.groups():
        return f"{source}:{match.group(1)}"
    return f"{source}:{match.group(0)}"


class LargeScaleDatasetLoader:
    """Builds a unified record table from the supported single-cell datasets."""

    def __init__(self, config: Config):
        self.config = config
        self.mapper = BiologicalMapper()

    def _make_record(self, image_path: str, cell_type: str, source: str) -> dict:
        record = {
            "image_path": image_path,
            "cell_type": cell_type,
            "source": source,
        }
        record.update(self.mapper.derived_labels(cell_type))
        pid = extract_patient_id(image_path, source, self.config.PATIENT_ID_REGEX)
        # Fallback: a per-image group id. GroupShuffleSplit then behaves like a row
        # split, but n_patients == n_images flags that separation was impossible.
        record["patient_id"] = pid if pid is not None else f"{source}:img:{len(image_path)}:{os.path.basename(image_path)}"
        record["has_patient_id"] = pid is not None
        return record

    def load_matek_dataset(self, path: str) -> pd.DataFrame:
        print("\nLoading Matek-19 dataset...")
        if not os.path.exists(path):
            print(f"  Path not found: {path}")
            return pd.DataFrame()

        class_lookup: Dict[str, str] = {}
        for code in Config.MATEK_CLASSES:
            class_lookup[code.lower()] = code
        for code, fullname in Config.MATEK_FULL_NAMES.items():
            class_lookup[fullname.lower()] = code
            class_lookup[fullname.lower().replace(" ", "_")] = code
            class_lookup[fullname.lower().replace(" ", "")] = code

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
                cell_type = class_lookup.get(entry_lower)
            if cell_type is None:
                for key, value in class_lookup.items():
                    if key in entry_lower:
                        cell_type = value
                        break
            if cell_type is None:
                skipped.append(entry)
                continue

            images = [
                f for f in os.listdir(class_path)
                if os.path.splitext(f)[1].lower() in IMAGE_EXTS
            ]
            for img_name in images:
                records.append(
                    self._make_record(os.path.join(class_path, img_name), cell_type, "matek19")
                )
            if images:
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
        print(f"  Matek-19 total: {len(df):,} images across {df['cell_type'].nunique()} cell types")
        return df

    def load_pbc(self, path: str) -> pd.DataFrame:
        print("\nLoading PBC dataset...")
        if not os.path.exists(path):
            return pd.DataFrame()
        pbc_to_matek = {
            "basophil": "BAS", "eosinophil": "EOS", "lymphocyte": "LYT",
            "monocyte": "MON", "neutrophil": "NGS", "ig": "MYO",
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
                if os.path.splitext(img_name)[1].lower() in IMAGE_EXTS:
                    records.append(
                        self._make_record(os.path.join(class_path, img_name), cell_type, "pbc")
                    )
        df = pd.DataFrame(records)
        print(f"  PBC total: {len(df):,} images")
        return df

    def load_bone_marrow(self, path: str) -> pd.DataFrame:
        print("\nLoading Bone Marrow dataset...")
        if not os.path.exists(path):
            return pd.DataFrame()
        bm_to_matek = {
            "myb": "MYB", "myeloblast": "MYB", "pmo": "PMO", "promyelocyte": "PMO",
            "myo": "MYO", "myelocyte": "MYO", "mmz": "MMZ", "metamyelocyte": "MMZ",
            "ngb": "NGB", "band": "NGB", "ngs": "NGS", "segmented": "NGS",
            "eos": "EOS", "eosinophil": "EOS", "bas": "BAS", "basophil": "BAS",
            "mon": "MON", "monocyte": "MON", "lyt": "LYT", "lymphocyte": "LYT",
            "lya": "LYA", "ebo": "EBO", "erythroblast": "EBO", "ksc": "KSC",
            "smudge": "KSC", "mob": "MOB", "monoblast": "MOB", "pmb": "PMB",
        }
        records = []
        for root, _, files in os.walk(path):
            images = [f for f in files if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
            if not images:
                continue
            dir_name = os.path.basename(root).lower()
            cell_type = next((v for k, v in bm_to_matek.items() if k in dir_name), "NGS")
            for img_name in images:
                records.append(
                    self._make_record(os.path.join(root, img_name), cell_type, "bone_marrow")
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
            df = self.load_matek_dataset(matek_path)
            if len(df):
                dfs.append(df)
        if pbc_path and os.path.exists(pbc_path):
            df = self.load_pbc(pbc_path)
            if len(df):
                dfs.append(df)
        if bone_marrow_path and os.path.exists(bone_marrow_path):
            df = self.load_bone_marrow(bone_marrow_path)
            if len(df):
                dfs.append(df)

        if not dfs:
            print("\nERROR: All dataset loaders returned empty DataFrames.")
            print(f"  Looked for Matek-19 at: {matek_path}")
            return pd.DataFrame()

        df = pd.concat(dfs, ignore_index=True)
        df = df.sample(frac=1, random_state=self.config.SEED).reset_index(drop=True)

        print(f"\nCombined dataset: {len(df):,} images")
        print("Cancer distribution (WEAK, cell-type-derived labels):")
        for i, name in enumerate(Config.CANCER_CLASSES):
            count = int((df["cancer_label"] == i).sum())
            if count:
                print(f"  {name:12s}: {count:6,}  ({count / len(df) * 100:.1f}%)")
        present = sorted(df["cancer_label"].unique().tolist())
        missing = [Config.CANCER_CLASSES[i] for i in range(Config.NUM_CANCER) if i not in present]
        if missing:
            print(f"  NOTE: classes absent from the loaded data: {missing}")
            print("        A 7-class claim cannot be supported without these.")
        print(f"Cell types present : {df['cell_type'].nunique()}")
        print(f"Sources            : {dict(Counter(df['source']))}")
        return df


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------
def split_by_patient(
    df: pd.DataFrame,
    config: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Patient-disjoint train/val/test split.

    Uses GroupShuffleSplit on ``patient_id`` so that every cell from a patient
    stays within a single split. Falls back transparently (with a printed
    warning) to the per-image grouping when no patient ids were recoverable.
    """
    groups = df["patient_id"].to_numpy()
    n_patients = df["patient_id"].nunique()
    id_coverage = float(df["has_patient_id"].mean())

    if id_coverage < 1.0:
        print(
            f"\n[WARNING] Patient ids recovered for {id_coverage * 100:.1f}% of images "
            f"(set Config.PATIENT_ID_REGEX to match your filenames).\n"
            f"          {n_patients:,} groups over {len(df):,} images. Where ids are "
            f"missing, each image is its own group and true patient-level separation "
            f"cannot be guaranteed for those rows. This limitation is recorded in "
            f"dataset_stats.json."
        )

    idx = np.arange(len(df))
    gss1 = GroupShuffleSplit(
        n_splits=1, train_size=config.TRAIN_RATIO, random_state=config.SEED
    )
    train_idx, temp_idx = next(gss1.split(idx, groups=groups))

    temp_groups = groups[temp_idx]
    rel = config.VAL_RATIO / (1.0 - config.TRAIN_RATIO)
    gss2 = GroupShuffleSplit(n_splits=1, train_size=rel, random_state=config.SEED)
    val_rel, test_rel = next(gss2.split(temp_idx, groups=temp_groups))
    val_idx, test_idx = temp_idx[val_rel], temp_idx[test_rel]

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Hard assertion: no patient may straddle splits.
    _assert_disjoint(train_df, val_df, test_df)

    print(
        f"\nPatient-level split  Train: {len(train_df):,}  Val: {len(val_df):,}  "
        f"Test: {len(test_df):,}"
    )
    print(
        f"  Patients  Train: {train_df['patient_id'].nunique():,}  "
        f"Val: {val_df['patient_id'].nunique():,}  "
        f"Test: {test_df['patient_id'].nunique():,}"
    )
    return train_df, val_df, test_df


def subsample_splits_by_patient(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    fraction: float,
    config: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Keep ``fraction`` of train/val patients (stratified by cancer label).

    The test split is never subsampled so every model sees the same holdout.
    """
    if fraction is None or fraction >= 1.0:
        return train_df, val_df
    fraction = float(fraction)
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"SAMPLE_FRACTION must be in (0, 1], got {fraction}")

    rng = np.random.default_rng(config.SEED)

    def _pick(df: pd.DataFrame) -> pd.DataFrame:
        by_patient = (
            df.groupby("patient_id")["cancer_label"]
            .agg(lambda s: int(s.mode().iloc[0]))
            .reset_index()
        )
        chosen = []
        for label in sorted(by_patient["cancer_label"].unique()):
            pool = by_patient.loc[by_patient["cancer_label"] == label, "patient_id"].tolist()
            n = max(1, int(round(len(pool) * fraction)))
            n = min(n, len(pool))
            chosen.extend(rng.choice(pool, size=n, replace=False).tolist())
        target_n = max(1, int(round(by_patient["patient_id"].nunique() * fraction)))
        remaining = [p for p in by_patient["patient_id"].tolist() if p not in chosen]
        rng.shuffle(remaining)
        for pid in remaining:
            if len(chosen) >= target_n:
                break
            if pid not in chosen:
                chosen.append(pid)
        out = df[df["patient_id"].isin(chosen)].reset_index(drop=True)
        return out

    sub_train = _pick(train_df)
    sub_val = _pick(val_df)
    print(
        f"\nSubsampled train/val to {fraction:.0%} of patients "
        f"(train {len(train_df):,}->{len(sub_train):,}, "
        f"val {len(val_df):,}->{len(sub_val):,}); test split unchanged."
    )
    return sub_train, sub_val


def _assert_disjoint(train_df, val_df, test_df):
    tr = set(train_df["patient_id"])
    va = set(val_df["patient_id"])
    te = set(test_df["patient_id"])
    assert not (tr & va), "patient leak between train and val"
    assert not (tr & te), "patient leak between train and test"
    assert not (va & te), "patient leak between val and test"


def build_balanced_eval(
    test_df: pd.DataFrame,
    config: Config,
    per_class: Optional[int] = None,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Down-sample the test split to an (approximately) balanced multi-class set.

    The natural test split is dominated by the Healthy proxy; macro metrics on it
    are unstable. This produces a class-balanced view so that per-class precision/
    recall/F1 are meaningful. Classes that are simply absent from the data cannot
    be conjured -- they are reported as missing instead of silently dropped.
    """
    seed = config.SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    counts = test_df["cancer_label"].value_counts().to_dict()
    present = sorted(counts)
    if per_class is None:
        per_class = min(counts.values())

    parts = []
    for c in present:
        rows = test_df[test_df["cancer_label"] == c]
        take = min(per_class, len(rows))
        parts.append(rows.sample(n=take, random_state=int(rng.integers(0, 2**31 - 1))))
    balanced = pd.concat(parts, ignore_index=True)

    missing = [Config.CANCER_CLASSES[i] for i in range(config.NUM_CANCER) if i not in present]
    print(
        f"\nBalanced eval set: {len(balanced):,} images, {per_class} per class, "
        f"{len(present)}/{config.NUM_CANCER} classes present."
    )
    if missing:
        print(f"  Absent classes (NOT evaluated, do not claim them): {missing}")
    return balanced.sample(frac=1, random_state=seed).reset_index(drop=True)


def export_dataset_stats(splits: Dict[str, pd.DataFrame], config: Config) -> str:
    """Write per-split, per-class, per-patient counts to a JSON artefact."""
    config.create_dirs()
    stats = {"classes": config.CANCER_CLASSES, "splits": {}}
    for name, df in splits.items():
        if df is None or not len(df):
            continue
        class_counts = {
            config.CANCER_CLASSES[i]: int((df["cancer_label"] == i).sum())
            for i in range(config.NUM_CANCER)
        }
        stats["splits"][name] = {
            "n_images": int(len(df)),
            "n_patients": int(df["patient_id"].nunique()),
            "patient_id_coverage": float(df["has_patient_id"].mean()),
            "n_classes_present": int((df["cancer_label"].nunique())),
            "class_counts": class_counts,
            "cell_type_counts": {
                k: int(v) for k, v in df["cell_type"].value_counts().to_dict().items()
            },
            "source_counts": {
                k: int(v) for k, v in df["source"].value_counts().to_dict().items()
            },
        }
        if "label_source" in df.columns:
            stats["splits"][name]["label_source_counts"] = {
                k: int(v) for k, v in df["label_source"].value_counts().to_dict().items()
            }
    path = os.path.join(config.METRICS_DIR, "dataset_stats.json")
    with open(path, "w") as handle:
        json.dump(stats, handle, indent=2)
    print(f"Saved dataset transparency stats -> {path}")
    return path


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
class CellDataset(Dataset):
    def __init__(self, df: pd.DataFrame, config: Config, augment: bool = True, homologator=None):
        self.df = df.reset_index(drop=True)
        self.config = config
        self.augment = augment
        self.homologator = homologator
        if augment:
            self.transform = transforms.Compose([
                transforms.Resize((config.IMAGE_SIZE + 16, config.IMAGE_SIZE + 16)),
                transforms.RandomCrop(config.IMAGE_SIZE),
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomVerticalFlip(0.3),
                transforms.RandomRotation(30),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                transforms.RandomGrayscale(p=0.05),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        try:
            image = Image.open(row["image_path"]).convert("RGB")
        except Exception:
            image = Image.new("RGB", (self.config.IMAGE_SIZE, self.config.IMAGE_SIZE))
        if self.homologator is not None:
            arr = np.asarray(image, dtype=np.float32) / 255.0
            arr = self.homologator.transform_rgb(arr, row["source"])
            image = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8))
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
            "cancer_confidence": torch.tensor(row["cancer_confidence"], dtype=torch.float32),
        }


def find_image_root(base_path: str) -> str:
    """Locate the directory that actually contains the cell-type subfolders."""
    matek_codes = {c.lower() for c in Config.MATEK_CLASSES}
    best_path, best_score = base_path, 0
    if not os.path.exists(base_path):
        return base_path
    for root, dirs, _ in os.walk(base_path):
        score, image_subdirs = 0, 0
        for d in dirs:
            d_lower = d.lower().strip()
            subdir = os.path.join(root, d)
            if d_lower[:3] in matek_codes or any(c in d_lower for c in matek_codes):
                score += 1
            try:
                if sum(
                    1 for f in os.listdir(subdir)
                    if os.path.splitext(f)[1].lower() in IMAGE_EXTS
                ) > 5:
                    image_subdirs += 1
            except (PermissionError, FileNotFoundError):
                pass
        if image_subdirs >= 5 and score > best_score:
            best_score, best_path = score, root
        if score >= 15:
            break
    return best_path


def compute_class_weights(train_df: pd.DataFrame, config: Config) -> np.ndarray:
    """Inverse-frequency class weights, capped to avoid exploding the loss."""
    counts = np.array(
        [(train_df["cancer_label"] == i).sum() for i in range(config.NUM_CANCER)],
        dtype=np.float64,
    )
    weights = counts.sum() / (config.NUM_CANCER * np.maximum(counts, 1.0))
    return np.minimum(weights, config.CLASS_WEIGHT_CAP)
