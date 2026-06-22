import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .cancer_corpus import CancerCorpusLoader
from .config import Config
from .data import DatasetLoader


CANONICAL_COLUMNS = [
    "dataset_name",
    "source",
    "image_path",
    "cell_type",
    "cell_type_idx",
    "cancer_label",
    "cancer_confidence",
    "hema_stage",
    "bmp_label",
    "severity",
    "prognosis",
    "condition_vector",
    "patient_id",
    "has_patient_id",
    "label_source",
]


SUPPORTED_DATASET_TYPES = {
    "matek19",
    "pbc",
    "bone_marrow",
    "cancer_corpus",
    "cnmc",
}


def _resolve_path(path: str, base_dir: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(base_dir, path))


def _load_manifest(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    datasets = payload.get("datasets", payload if isinstance(payload, list) else None)
    if not isinstance(datasets, list):
        raise ValueError("dataset manifest must be a list or contain a 'datasets' list")
    return [item for item in datasets if item.get("enabled", True)]


def _condition_to_json(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        return json.dumps(value.astype(float).tolist())
    if isinstance(value, (list, tuple)):
        return json.dumps(list(value))
    return json.dumps([])


def _condition_from_json(value):
    if isinstance(value, np.ndarray):
        return value.astype(np.float32)
    if isinstance(value, list):
        return np.asarray(value, dtype=np.float32)
    if pd.isna(value):
        return np.zeros(25, dtype=np.float32)
    return np.asarray(json.loads(value), dtype=np.float32)


def dataframe_for_pipeline(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "condition_vector" in df.columns:
        df["condition_vector"] = df["condition_vector"].apply(_condition_from_json)
    return df


class NormalizedDatasetBuilder:
    def __init__(self, config: Config):
        self.config = config
        self.dataset_loader = DatasetLoader(config)
        self.corpus_loader = CancerCorpusLoader(config)

    def load_one(self, spec: Dict, manifest_dir: Optional[str] = None) -> pd.DataFrame:
        dataset_type = str(spec.get("type", "")).lower().strip()
        if dataset_type not in SUPPORTED_DATASET_TYPES:
            raise ValueError(
                f"unsupported dataset type '{dataset_type}'. "
                f"Supported: {sorted(SUPPORTED_DATASET_TYPES)}"
            )

        name = spec.get("name") or dataset_type
        path = spec.get("path")
        if not path:
            raise ValueError(f"dataset '{name}' is missing required 'path'")
        root = _resolve_path(path, manifest_dir or self.config.BASE_DIR)

        if dataset_type == "matek19":
            df = self.dataset_loader.load_matek_dataset(root)
            default_label_source = "morphology"
        elif dataset_type == "pbc":
            df = self.dataset_loader.load_pbc(root)
            default_label_source = "morphology"
        elif dataset_type == "bone_marrow":
            df = self.dataset_loader.load_bone_marrow(root)
            default_label_source = "morphology"
        else:
            df = self.corpus_loader.load_cnmc(root)
            default_label_source = "diagnosis"

        if not len(df):
            print(f"  warning: dataset '{name}' produced no rows from {root}")
            return pd.DataFrame(columns=CANONICAL_COLUMNS)

        df = df.copy()
        df["dataset_name"] = name
        if "label_source" not in df.columns:
            df["label_source"] = default_label_source
        self._validate(df, name)
        return df[CANONICAL_COLUMNS]

    def build_from_manifest(self, manifest_path: str) -> pd.DataFrame:
        manifest_path = os.path.abspath(manifest_path)
        specs = _load_manifest(manifest_path)
        manifest_dir = os.path.dirname(manifest_path)
        parts = [self.load_one(spec, manifest_dir) for spec in specs]
        parts = [df for df in parts if len(df)]
        if not parts:
            return pd.DataFrame(columns=CANONICAL_COLUMNS)
        df = pd.concat(parts, ignore_index=True)
        return df.sample(frac=1, random_state=self.config.SEED).reset_index(drop=True)

    @staticmethod
    def _validate(df: pd.DataFrame, name: str) -> None:
        missing = [column for column in CANONICAL_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(f"dataset '{name}' is missing canonical columns: {missing}")
        if df["image_path"].isna().any():
            raise ValueError(f"dataset '{name}' contains rows without image_path")
        bad_cell = ~df["cell_type"].isin(Config.MATEK_CLASSES)
        if bad_cell.any():
            examples = sorted(df.loc[bad_cell, "cell_type"].astype(str).unique())[:10]
            raise ValueError(f"dataset '{name}' has unsupported cell types: {examples}")


def write_normalized_exports(
    df: pd.DataFrame, output_dir: str, config: Config
) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    export_df = df.copy()
    export_df["condition_vector"] = export_df["condition_vector"].apply(_condition_to_json)

    paths: Dict[str, str] = {}
    combined_path = os.path.join(output_dir, "combined_normalized.csv")
    export_df.to_csv(combined_path, index=False)
    paths["combined"] = combined_path

    for dataset_name, part in export_df.groupby("dataset_name", sort=True):
        safe_name = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(dataset_name)
        )
        path = os.path.join(output_dir, f"{safe_name}.normalized.csv")
        part.to_csv(path, index=False)
        paths[str(dataset_name)] = path

    summary = {
        "n_rows": int(len(df)),
        "datasets": {
            str(name): {
                "n_rows": int(len(part)),
                "source_counts": {
                    str(k): int(v) for k, v in part["source"].value_counts().items()
                },
                "label_source_counts": {
                    str(k): int(v) for k, v in part["label_source"].value_counts().items()
                },
                "cell_type_counts": {
                    str(k): int(v) for k, v in part["cell_type"].value_counts().items()
                },
                "cancer_class_counts": {
                    config.CANCER_CLASSES[i]: int((part["cancer_label"] == i).sum())
                    for i in range(config.NUM_CANCER)
                },
                "patient_id_coverage": float(part["has_patient_id"].mean()),
            }
            for name, part in df.groupby("dataset_name", sort=True)
        },
    }
    summary_path = os.path.join(output_dir, "normalization_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    paths["summary"] = summary_path
    return paths


def normalize_from_manifest(
    config: Config,
    manifest_path: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> pd.DataFrame:
    manifest_path = manifest_path or config.DATASET_MANIFEST
    output_dir = output_dir or config.NORMALIZED_DATA_DIR
    builder = NormalizedDatasetBuilder(config)
    df = builder.build_from_manifest(manifest_path)
    if len(df):
        paths = write_normalized_exports(df, output_dir, config)
        print(f"\nNormalized dataset rows: {len(df):,}")
        print(f"  combined csv: {paths['combined']}")
        print(f"  summary     : {paths['summary']}")
    else:
        print(f"\nNo rows normalized from manifest: {manifest_path}")
    return df
