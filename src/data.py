import os
import re
import json
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

from .config import Config
from .labels import LabelMapper

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def extract_patient_id(
    image_path: str, source: str, regex: Optional[str]
) -> Optional[str]:
    if not regex:
        return None
    match = re.search(regex, os.path.basename(image_path))
    if not match:
        return None
    if match.groupdict().get("pid"):
        return f"{source}:{match.group('pid')}"
    if match.groups():
        return f"{source}:{match.group(1)}"
    return f"{source}:{match.group(0)}"


class DatasetLoader:

    def __init__(self, config: Config):
        self.config = config
        self.mapper = LabelMapper()

    def _make_record(self, image_path: str, cell_type: str, source: str) -> dict:
        record = {
            "image_path": image_path,
            "cell_type": cell_type,
            "source": source,
        }
        record.update(self.mapper.derived_labels(cell_type))
        pid = extract_patient_id(image_path, source, self.config.PATIENT_ID_REGEX)
        record["patient_id"] = (
            pid
            if pid is not None
            else f"{source}:img:{len(image_path)}:{os.path.basename(image_path)}"
        )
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
                f
                for f in os.listdir(class_path)
                if os.path.splitext(f)[1].lower() in IMAGE_EXTS
            ]
            for img_name in images:
                records.append(
                    self._make_record(
                        os.path.join(class_path, img_name), cell_type, "matek19"
                    )
                )
            if images:
                cancer_label, _ = self.mapper.CELL_TO_CANCER.get(cell_type, (0, 0.5))
                print(
                    f"  {cell_type} ({Config.MATEK_FULL_NAMES.get(cell_type, '?'):30s}): "
                    f"{len(images):5d} imgs | cancer={Config.RAW_CANCER_CLASSES[cancer_label]:8s}"
                )

        if skipped:
            print(f"  Skipped {len(skipped)} unrecognised dirs: {skipped}")
        if not records:
            print("  note: no Matek images found")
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
                if os.path.splitext(img_name)[1].lower() in IMAGE_EXTS:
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
            images = [f for f in files if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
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
        print("Cancer distribution (WEAK, cell-type-derived labels; raw 7-class space):")
        for i, name in enumerate(Config.RAW_CANCER_CLASSES):
            count = int((df["cancer_label"] == i).sum())
            if count:
                print(f"  {name:12s}: {count:6,}  ({count / len(df) * 100:.1f}%)")
        present = sorted(df["cancer_label"].unique().tolist())
        missing = [
            Config.RAW_CANCER_CLASSES[i]
            for i in range(Config.NUM_RAW_CANCER)
            if i not in present
        ]
        if missing:
            print(f"  note: missing classes in this export: {missing}")
        print(f"Cell types present : {df['cell_type'].nunique()}")
        print(f"Sources            : {dict(Counter(df['source']))}")
        return df


def scope_to_active_cancer_classes(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Scope the canonical dataframe down to the active clinical classes.

    Label generation upstream runs in the full RAW_CANCER_CLASSES (7-class) index
    space. This is the single choke point that (1) drops rows whose cancer_label is
    not in config.ACTIVE_CANCER_RAW_INDICES (e.g. AML/CML/MPN, which lack
    diagnosis-sourced ground truth) and (2) reindexes the kept classes to a
    contiguous 0..NUM_CANCER-1 space matching config.CANCER_CLASSES. Everything
    downstream (heads, loss, splits, balanced eval, metrics) reads the active space.
    """
    if "cancer_label" not in df.columns or not len(df):
        return df
    keep = [int(i) for i in config.ACTIVE_CANCER_RAW_INDICES]
    expected = [config.RAW_CANCER_CLASSES[i] for i in keep]
    if list(config.CANCER_CLASSES) != expected:
        raise ValueError(
            "CANCER_CLASSES must match ACTIVE_CANCER_RAW_INDICES order: "
            f"expected {expected}, got {config.CANCER_CLASSES}"
        )
    raw_to_active = {raw: new for new, raw in enumerate(keep)}
    before = len(df)
    df = df[df["cancer_label"].astype(int).isin(keep)].copy()
    df["cancer_label"] = df["cancer_label"].astype(int).map(raw_to_active).astype(int)
    dropped = before - len(df)
    dropped_names = [
        config.RAW_CANCER_CLASSES[i]
        for i in range(config.NUM_RAW_CANCER)
        if i not in keep
    ]
    kept_counts = {
        config.CANCER_CLASSES[int(k)]: int(v)
        for k, v in df["cancer_label"].value_counts().sort_index().to_dict().items()
    }
    print(
        f"\nScoped to {config.NUM_CANCER} active cancer classes "
        f"{config.CANCER_CLASSES}: kept {len(df):,}/{before:,} rows "
        f"(dropped {dropped:,} from {dropped_names})."
    )
    print(f"  active cancer-class row counts: {kept_counts}")
    return df.reset_index(drop=True)


def split_by_patient(
    df: pd.DataFrame,
    config: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = df["patient_id"].to_numpy()
    n_patients = df["patient_id"].nunique()
    id_coverage = float(df["has_patient_id"].mean())

    if id_coverage < 1.0:
        print(
            f"warning: patient ids on {id_coverage * 100:.1f}% of rows "
            f"({n_patients:,} groups / {len(df):,} images)"
        )

    train_idx, temp_idx = _best_group_shuffle_split(
        df,
        train_size=config.TRAIN_RATIO,
        seed=config.SEED,
        config=config,
    )

    rel = config.VAL_RATIO / (1.0 - config.TRAIN_RATIO)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)
    val_rel, test_rel = _best_group_shuffle_split(
        temp_df,
        train_size=rel,
        seed=config.SEED + 1,
        config=config,
    )
    val_idx, test_idx = temp_idx[val_rel], temp_idx[test_rel]

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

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


def _class_distribution(labels: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(labels.astype(int), minlength=n_classes).astype(np.float64)
    total = counts.sum()
    return counts / total if total else counts


def _split_score(labels: np.ndarray, left: np.ndarray, right: np.ndarray, config: Config) -> float:
    full_dist = _class_distribution(labels, config.NUM_CANCER)
    left_dist = _class_distribution(labels[left], config.NUM_CANCER)
    right_dist = _class_distribution(labels[right], config.NUM_CANCER)
    score = float(np.abs(left_dist - full_dist).sum() + np.abs(right_dist - full_dist).sum())
    full_present = set(np.where(np.bincount(labels.astype(int), minlength=config.NUM_CANCER) > 0)[0])
    left_present = set(np.unique(labels[left]).astype(int).tolist())
    right_present = set(np.unique(labels[right]).astype(int).tolist())
    missing_penalty = len(full_present - left_present) + len(full_present - right_present)
    return score + missing_penalty * 10.0


def _best_group_shuffle_split(
    df: pd.DataFrame,
    train_size: float,
    seed: int,
    config: Config,
) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(df))
    groups = df["patient_id"].to_numpy()
    labels = df["cancer_label"].astype(int).to_numpy()
    n_splits = max(1, int(getattr(config, "SPLIT_SEARCH_TRIES", 1)))
    splitter = GroupShuffleSplit(
        n_splits=n_splits,
        train_size=train_size,
        random_state=seed,
    )
    best = None
    best_score = float("inf")
    for left_idx, right_idx in splitter.split(idx, y=labels, groups=groups):
        score = _split_score(labels, left_idx, right_idx, config)
        if score < best_score:
            best_score = score
            best = (left_idx, right_idx)
    if best is None:
        raise ValueError("unable to create group split")
    return best


def subsample_splits_by_patient(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    fraction: float,
    config: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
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
            pool = by_patient.loc[
                by_patient["cancer_label"] == label, "patient_id"
            ].tolist()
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
    for column, label in [("patient_id", "patient"), ("image_path", "image path")]:
        if column not in train_df or column not in val_df or column not in test_df:
            continue
        tr = set(train_df[column])
        va = set(val_df[column])
        te = set(test_df[column])
        assert not (tr & va), f"{label} leak between train and val"
        assert not (tr & te), f"{label} leak between train and test"
        assert not (va & te), f"{label} leak between val and test"


def build_balanced_eval(
    test_df: pd.DataFrame,
    config: Config,
    per_class: Optional[int] = None,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    seed = config.SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    unit = str(getattr(config, "BALANCED_EVAL_UNIT", "patient")).lower().strip()
    if unit in ("patient", "group", "patient_group"):
        return _build_patient_balanced_eval(test_df, config, per_class, seed, rng)

    counts = test_df["cancer_label"].value_counts().to_dict()
    present = sorted(counts)
    if per_class is None:
        per_class = min(counts.values())

    parts = []
    for c in present:
        rows = test_df[test_df["cancer_label"] == c]
        take = min(per_class, len(rows))
        parts.append(
            rows.sample(n=take, random_state=int(rng.integers(0, 2**31 - 1)))
        )
    balanced = pd.concat(parts, ignore_index=True)

    missing = [
        Config.CANCER_CLASSES[i] for i in range(config.NUM_CANCER) if i not in present
    ]
    print(
        f"\nBalanced eval set: {len(balanced):,} images, {per_class} per class, "
        f"{len(present)}/{config.NUM_CANCER} classes present."
    )
    if missing:
        print(f"  missing from balanced eval: {missing}")
    return balanced.sample(frac=1, random_state=seed).reset_index(drop=True)


def _build_patient_balanced_eval(
    test_df: pd.DataFrame,
    config: Config,
    per_class: Optional[int],
    seed: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    patient_rows = []
    for patient_id, group in test_df.groupby("patient_id", sort=False):
        labels = group["cancer_label"].astype(int)
        patient_rows.append(
            {
                "patient_id": patient_id,
                "cancer_label": int(labels.mode().iloc[0]),
                "n_images": int(len(group)),
                "has_patient_id": bool(group["has_patient_id"].astype(bool).any()),
            }
        )
    patient_df = pd.DataFrame(patient_rows)
    counts = patient_df["cancer_label"].value_counts().to_dict()
    present = sorted(counts)
    if not present:
        return test_df.iloc[[]].copy()

    if per_class is None:
        per_class = min(counts.values())
    max_patients = getattr(config, "BALANCED_EVAL_MAX_PATIENTS_PER_CLASS", None)
    if max_patients is not None:
        per_class = min(int(per_class), int(max_patients))
    per_class = max(1, int(per_class))

    max_images = getattr(config, "BALANCED_EVAL_MAX_IMAGES_PER_PATIENT", 1)
    max_images = None if max_images is None else max(1, int(max_images))
    min_images = int(getattr(config, "MIN_EVAL_PER_CLASS", 1))
    warnings = []

    parts = []
    for c in present:
        pool = patient_df.loc[patient_df["cancer_label"] == c, "patient_id"].tolist()
        take_patients = min(per_class, len(pool))
        chosen = rng.choice(pool, size=take_patients, replace=False).tolist()
        class_parts = []
        for patient_id in chosen:
            rows = test_df[
                (test_df["patient_id"] == patient_id) & (test_df["cancer_label"] == c)
            ]
            if not len(rows):
                continue
            if max_images is not None and len(rows) > max_images:
                rows = rows.sample(
                    n=max_images,
                    random_state=int(rng.integers(0, 2**31 - 1)),
                )
            class_parts.append(rows)

        class_eval = (
            pd.concat(class_parts, ignore_index=True)
            if class_parts
            else test_df.iloc[[]].copy()
        )
        if len(class_eval) < min_images:
            all_class_rows = test_df[test_df["cancer_label"] == c]
            class_name = Config.CANCER_CLASSES[int(c)]
            if len(all_class_rows) > len(class_eval):
                take = min(len(all_class_rows), min_images)
                class_eval = all_class_rows.sample(
                    n=take,
                    random_state=int(rng.integers(0, 2**31 - 1)),
                )
                warnings.append(
                    f"{class_name}: patient-balanced eval yielded {len(class_parts)} "
                    f"patients/groups and fewer than {min_images} images; fell back "
                    f"to image-level sampling with {len(class_eval)} test images."
                )
            if len(class_eval) < min_images:
                warnings.append(
                    f"{class_name}: only {len(class_eval)} test images available, "
                    f"below MIN_EVAL_PER_CLASS={min_images}; metrics remain underpowered."
                )
        parts.append(class_eval)

    balanced = pd.concat(parts, ignore_index=True) if parts else test_df.iloc[[]].copy()
    missing = [
        Config.CANCER_CLASSES[i] for i in range(config.NUM_CANCER) if i not in present
    ]
    image_counts = {
        Config.CANCER_CLASSES[int(k)]: int(v)
        for k, v in balanced["cancer_label"].value_counts().sort_index().to_dict().items()
    }
    print(
        f"\nPatient-balanced eval set: {len(balanced):,} images from "
        f"{balanced['patient_id'].nunique():,} patients/groups, {per_class} "
        f"patients/groups per present class, max_images_per_patient={max_images}, "
        f"{len(present)}/{config.NUM_CANCER} classes present."
    )
    print(f"  eval image counts: {image_counts}")
    if missing:
        print(f"  missing from balanced eval: {missing}")
    if warnings:
        balanced.attrs["balanced_eval_warnings"] = warnings
        for warning in warnings:
            print(f"  warning: {warning}")
    return balanced.sample(frac=1, random_state=seed).reset_index(drop=True)


def _split_overlap_report(splits: Dict[str, pd.DataFrame], column: str) -> Dict[str, int]:
    names = [name for name, df in splits.items() if df is not None and column in df]
    report = {}
    for i, left_name in enumerate(names):
        left_values = set(splits[left_name][column].dropna().astype(str))
        for right_name in names[i + 1 :]:
            right_values = set(splits[right_name][column].dropna().astype(str))
            report[f"{left_name}_vs_{right_name}"] = int(
                len(left_values & right_values)
            )
    return report


def direct_diagnosis_rows(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    if df is None or not len(df) or "label_source" not in df.columns:
        return df.iloc[[]].copy() if df is not None else pd.DataFrame()
    direct_sources = {
        str(value).lower().strip()
        for value in getattr(config, "DIRECT_DIAGNOSIS_LABEL_SOURCES", ["diagnosis"])
    }
    label_source = df["label_source"].fillna("").astype(str).str.lower().str.strip()
    return df[label_source.isin(direct_sources)].reset_index(drop=True)


def _label_source_counts_by_class(df: pd.DataFrame, config: Config) -> Dict[str, Dict[str, int]]:
    if "label_source" not in df.columns:
        return {}
    out = {}
    for i, class_name in enumerate(config.CANCER_CLASSES):
        part = df[df["cancer_label"] == i]
        if not len(part):
            out[class_name] = {}
            continue
        out[class_name] = {
            str(k): int(v) for k, v in part["label_source"].value_counts().to_dict().items()
        }
    return out


def _direct_counts_by_class(df: pd.DataFrame, config: Config) -> Dict[str, Dict[str, int]]:
    direct = direct_diagnosis_rows(df, config)
    out = {}
    for i, class_name in enumerate(config.CANCER_CLASSES):
        part = direct[direct["cancer_label"] == i]
        out[class_name] = {
            "images": int(len(part)),
            "patients_or_groups": int(part["patient_id"].nunique()) if len(part) else 0,
        }
    return out


def _clinical_claim_readiness(
    splits: Dict[str, pd.DataFrame], config: Config
) -> Dict[str, object]:
    min_patients = int(getattr(config, "MIN_DIRECT_DIAGNOSIS_PATIENTS_PER_CLASS", 5))
    eval_df = splits.get("diagnosis_balanced_test")
    if eval_df is None or not len(eval_df):
        eval_df = direct_diagnosis_rows(splits.get("test", pd.DataFrame()), config)
        eval_split = "diagnosis_test"
    else:
        eval_split = "diagnosis_balanced_test"

    by_class = {}
    for i, class_name in enumerate(config.CANCER_CLASSES):
        part = eval_df[eval_df["cancer_label"] == i] if len(eval_df) else eval_df
        patients = int(part["patient_id"].nunique()) if len(part) else 0
        images = int(len(part))
        by_class[class_name] = {
            "direct_eval_images": images,
            "direct_eval_patients_or_groups": patients,
            "meets_minimum": patients >= min_patients,
        }
    return {
        "direct_diagnosis_eval_split": eval_split,
        "minimum_direct_patients_or_groups_per_class": min_patients,
        "all_classes_direct_diagnosis_ready": all(
            item["meets_minimum"] for item in by_class.values()
        ),
        "ready_classes": [
            name for name, item in by_class.items() if item["meets_minimum"]
        ],
        "not_ready_classes": [
            name for name, item in by_class.items() if not item["meets_minimum"]
        ],
        "by_class": by_class,
    }


def _label_independence_audit(splits: Dict[str, pd.DataFrame]) -> dict:
    """Conditional-entropy leakage audit of the auxiliary labels vs cancer subtype,
    computed over all available rows (train+val+test)."""
    from .leakage_audit import audit_label_independence

    frames = [df for df in splits.values() if df is not None and len(df)]
    if not frames:
        return {"n_rows": 0, "tasks": {}}
    combined = pd.concat(frames, ignore_index=True)
    return audit_label_independence(combined)


def export_dataset_stats(splits: Dict[str, pd.DataFrame], config: Config) -> str:
    config.create_dirs()
    primary_splits = {
        k: v for k, v in splits.items() if k in ("train", "val", "test")
    }
    eval_source_splits = {
        k: v for k, v in splits.items() if k in ("train", "val", "balanced_test")
    }
    stats = {
        "classes": config.CANCER_CLASSES,
        "balanced_eval_policy": {
            "unit": getattr(config, "BALANCED_EVAL_UNIT", "patient"),
            "max_images_per_patient": getattr(
                config, "BALANCED_EVAL_MAX_IMAGES_PER_PATIENT", None
            ),
            "max_patients_per_class": getattr(
                config, "BALANCED_EVAL_MAX_PATIENTS_PER_CLASS", None
            ),
            "min_images_per_class": getattr(config, "MIN_EVAL_PER_CLASS", None),
        },
        "label_provenance_policy": {
            "direct_diagnosis_label_sources": getattr(
                config, "DIRECT_DIAGNOSIS_LABEL_SOURCES", ["diagnosis"]
            ),
            "weak_label_sources": ["morphology"],
            "clinical_claim_rule": (
                "Strong diagnosis conclusions require direct-diagnosis evaluation "
                "support for every reported class; morphology rows are weak-label "
                "evidence and should not be used alone for clinical diagnosis claims."
            ),
        },
        "leakage_checks": {
            "patient_id_overlap_train_val_test": _split_overlap_report(
                primary_splits, "patient_id"
            ),
            "image_path_overlap_train_val_test": _split_overlap_report(
                primary_splits, "image_path"
            ),
            "balanced_eval_overlap_with_train_val": {
                "patient_id": _split_overlap_report(eval_source_splits, "patient_id"),
                "image_path": _split_overlap_report(eval_source_splits, "image_path"),
            },
        },
        "clinical_claim_readiness": _clinical_claim_readiness(splits, config),
        "label_independence_audit": _label_independence_audit(splits),
        "splits": {},
    }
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
        if getattr(df, "attrs", None) and df.attrs.get("balanced_eval_warnings"):
            stats["splits"][name]["warnings"] = list(
                df.attrs["balanced_eval_warnings"]
            )
        if "label_source" in df.columns:
            stats["splits"][name]["label_source_counts"] = {
                k: int(v)
                for k, v in df["label_source"].value_counts().to_dict().items()
            }
            stats["splits"][name]["label_source_counts_by_class"] = (
                _label_source_counts_by_class(df, config)
            )
            stats["splits"][name]["direct_diagnosis_counts_by_class"] = (
                _direct_counts_by_class(df, config)
            )
    path = os.path.join(config.METRICS_DIR, "dataset_stats.json")
    with open(path, "w") as handle:
        json.dump(stats, handle, indent=2)
    print(f"wrote {path}")
    return path



class CellDataset(Dataset):
    def __init__(
        self, df: pd.DataFrame, config: Config, augment: bool = True, homologator=None
    ):
        self.df = df.reset_index(drop=True)
        self.config = config
        self.augment = augment
        self.homologator = homologator
        import torchvision.transforms as transforms

        # Domain-shortcut suppressor: when STAIN_ROBUST_AUGMENT is on, jitter color/stain hard
        # and drop color often so the model cannot lean on the acquisition stain signature
        # (each class comes from a distinct source). See FIX.md / GRAYSCALE_INPUT.
        stain_robust = bool(getattr(config, "STAIN_ROBUST_AUGMENT", False))
        jitter = (
            transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.3)
            if stain_robust
            else transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1)
        )
        gray_p = 0.30 if stain_robust else 0.05
        if augment:
            self.prefix = transforms.Resize(
                (config.IMAGE_SIZE + 16, config.IMAGE_SIZE + 16)
            )
            self.post = transforms.Compose(
                [
                    transforms.RandomCrop(config.IMAGE_SIZE),
                    transforms.RandomHorizontalFlip(0.5),
                    transforms.RandomVerticalFlip(0.3),
                    transforms.RandomRotation(30),
                    jitter,
                    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                    transforms.RandomGrayscale(p=gray_p),
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
                ]
            )
        else:
            self.prefix = transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE))
            self.post = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                ]
            )
    def _prefix_image(self, row):
        try:
            image = Image.open(row["image_path"]).convert("RGB")
        except Exception:
            image = Image.new("RGB", (self.config.IMAGE_SIZE, self.config.IMAGE_SIZE))
        if self.homologator is not None:
            arr = np.asarray(image, dtype=np.float32) / 255.0
            arr = self.homologator.transform_rgb(arr, row["source"])
            image = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8))
        # Domain-shortcut suppressor: drop color on every split so the model cannot separate
        # classes by stain color (each class is drawn from a distinct source). Kept 3-channel
        # so the ImageNet-pretrained encoder input shape is unchanged. See FIX.md.
        if bool(getattr(self.config, "GRAYSCALE_INPUT", False)):
            image = image.convert("L").convert("RGB")
        return self.prefix(image)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image = self.post(self._prefix_image(row))
        label_source = str(row.get("label_source", "")).lower()
        aux_weight = 1.0
        if self.config.AUXILIARY_LOSS_REQUIRES_MORPHOLOGY_LABELS:
            aux_weight = 1.0 if label_source == "morphology" else 0.0

        clinical_sources = {
            str(s).lower().strip()
            for s in getattr(self.config, "DIRECT_DIAGNOSIS_LABEL_SOURCES", ["diagnosis"])
        }
        condition = np.asarray(row["condition_vector"], dtype=np.float32)
        if label_source not in clinical_sources:
            condition = np.zeros_like(condition)
        cancer_weight = 1.0
        if self.config.USE_LABEL_CONFIDENCE_WEIGHTS:
            cancer_weight = max(
                float(row.get("cancer_confidence", 1.0)),
                float(self.config.MIN_LABEL_CONFIDENCE_WEIGHT),
            )
        return {
            "image": image,
            "cell_type": torch.tensor(row["cell_type_idx"], dtype=torch.long),
            "cancer": torch.tensor(row["cancer_label"], dtype=torch.long),
            "hema_stage": torch.tensor(row["hema_stage"], dtype=torch.long),
            "bmp": torch.tensor(row["bmp_label"], dtype=torch.long),
            "severity": torch.tensor(row["severity"], dtype=torch.long),
            "prognosis": torch.tensor(row["prognosis"], dtype=torch.long),
            "condition": torch.tensor(condition, dtype=torch.float32),
            "cancer_confidence": torch.tensor(
                row["cancer_confidence"], dtype=torch.float32
            ),
            "cancer_sample_weight": torch.tensor(cancer_weight, dtype=torch.float32),
            "auxiliary_sample_weight": torch.tensor(aux_weight, dtype=torch.float32),
        }


class PatientBagDataset(Dataset):
    """One item = one patient bag: sampled instance images, majority diagnosis label, mean condition vector."""

    def __init__(self, df, config: Config, augment: bool = True, homologator=None,
                 max_instances: Optional[int] = None):
        self.config = config
        self.max_instances = int(max_instances or config.MIL_MAX_INSTANCES_PER_BAG)
        self.instances = CellDataset(df, config, augment=augment, homologator=homologator)
        frame = self.instances.df
        self.bags = [
            (patient_id, list(rows))
            for patient_id, rows in frame.groupby("patient_id").groups.items()
        ]
        self._rng = np.random.default_rng(config.SEED)

    def __len__(self):
        return len(self.bags)

    def __getitem__(self, index):
        patient_id, rows = self.bags[index]
        if len(rows) > self.max_instances:
            rows = self._rng.choice(rows, size=self.max_instances, replace=False).tolist()
        items = [self.instances[int(r)] for r in rows]
        images = torch.stack([it["image"] for it in items], dim=0)

        def _majority(key):
            return torch.mode(torch.stack([it[key] for it in items])).values

        return {
            "images": images,
            "n_instances": images.size(0),
            "cancer": _majority("cancer"),
            "severity": _majority("severity"),
            "prognosis": _majority("prognosis"),
            "condition": torch.stack([it["condition"] for it in items]).mean(dim=0),
            "patient_id": patient_id,
        }


def mil_collate(bags):
    """Flatten patient bags into one instance batch tagged with bag ids for pooling."""
    images = torch.cat([b["images"] for b in bags], dim=0)
    bag_ids: List[object] = []
    for b in bags:
        bag_ids.extend([b["patient_id"]] * int(b["n_instances"]))
    return {
        "images": images,
        "bag_ids": bag_ids,
        "patient_ids": [b["patient_id"] for b in bags],
        "cancer": torch.stack([b["cancer"] for b in bags]),
        "severity": torch.stack([b["severity"] for b in bags]),
        "prognosis": torch.stack([b["prognosis"] for b in bags]),
        "condition": torch.stack([b["condition"] for b in bags]),
    }


def make_mil_loader(df, config: Config, augment: bool, homologator=None,
                    shuffle: bool = False, workers: int = 0):
    dataset = PatientBagDataset(df, config, augment=augment, homologator=homologator)
    return DataLoader(
        dataset,
        batch_size=int(getattr(config, "MIL_BAGS_PER_BATCH", 4)),
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=mil_collate,
        drop_last=shuffle,  # avoids lone-instance batches hitting BatchNorm in train mode
        pin_memory=bool(getattr(config, "PIN_MEMORY", False)) and config.DEVICE == "cuda",
    )


def find_image_root(base_path: str) -> str:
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
                if (
                    sum(
                        1
                        for f in os.listdir(subdir)
                        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
                    )
                    > 5
                ):
                    image_subdirs += 1
            except (PermissionError, FileNotFoundError):
                pass
        if image_subdirs >= 5 and score > best_score:
            best_score, best_path = score, root
        if score >= 15:
            break
    return best_path


def compute_class_weights(train_df: pd.DataFrame, config: Config) -> np.ndarray:
    counts = np.array(
        [(train_df["cancer_label"] == i).sum() for i in range(config.NUM_CANCER)],
        dtype=np.float64,
    )
    present = counts > 0
    weights = np.ones(config.NUM_CANCER, dtype=np.float64)
    if str(getattr(config, "CLASS_WEIGHT_METHOD", "inverse")).lower() == "effective_number":
        beta = float(getattr(config, "CLASS_WEIGHT_BETA", 0.999))
        beta = min(max(beta, 0.0), 0.999999)
        effective = (1.0 - np.power(beta, np.maximum(counts, 1.0))) / (1.0 - beta)
        weights = 1.0 / np.maximum(effective, 1.0)
        if present.any():
            weights = weights / weights[present].mean()
    else:
        weights = counts.sum() / (config.NUM_CANCER * np.maximum(counts, 1.0))
    weights[~present] = 0.0
    return np.minimum(weights, config.CLASS_WEIGHT_CAP)


def class_weights_for_loss(weights, config):
    return weights if config.USE_CLASS_WEIGHTED_LOSS else None
