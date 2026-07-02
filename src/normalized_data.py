import json
import os
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .cancer_corpus import CancerCorpusLoader, FOLDER_TO_CANCER
from .config import Config
from .data import DatasetLoader, IMAGE_EXTS, extract_patient_id, find_image_root
from .labels import LabelMapper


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
    "generic_image_tree",
    "metadata_table",
    "clinical_metadata_table",
    "controlled_hematology_table",
}

# Parsing runs in the raw 7-class space; scoping to active classes happens later at
# data.scope_to_active_cancer_classes.
CANCER_NAME_TO_INDEX = {
    name.lower(): idx for idx, name in enumerate(Config.RAW_CANCER_CLASSES)
}
CANCER_NAME_TO_INDEX.update({str(idx): idx for idx in range(Config.NUM_RAW_CANCER)})

CANCER_TO_PROXY_CELL = {
    0: "NGS",
    1: "MYB",
    2: "PMO",
    3: "LYA",
    4: "LYA",
    5: "EBO",
    6: "BAS",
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


def _block(spec: Dict, key: str) -> Dict:
    value = spec.get(key, {})
    return value if isinstance(value, dict) else {}


def _dataset_type(spec: Dict) -> str:
    return str(spec.get("dataset_type") or spec.get("type", "")).lower().strip()


def _dataset_path(spec: Dict) -> Optional[str]:
    return _block(spec, "storage").get("path") or spec.get("path")


def _dataset_source(spec: Dict, fallback: str) -> str:
    source = spec.get("source")
    if isinstance(source, dict):
        return str(source.get("name") or fallback)
    if source:
        return str(source)
    return str(fallback)


def _normalization_value(spec: Dict, key: str, default=None):
    return _block(spec, "normalization").get(key, spec.get(key, default))


def _label_value(spec: Dict, key: str, default=None):
    return _block(spec, "labels").get(key, spec.get(key, default))


def _split_value(spec: Dict, key: str, default=None):
    return _block(spec, "split").get(key, spec.get(key, default))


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


def _read_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tsv", ".tab"):
        return pd.read_csv(path, sep="\t")
    if ext in (".json", ".jsonl"):
        return pd.read_json(path, lines=ext == ".jsonl")
    return pd.read_csv(path)


def dataframe_for_pipeline(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "condition_vector" in df.columns:
        df["condition_vector"] = df["condition_vector"].apply(_condition_from_json)
    return df


def _normalise_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def _class_lookup() -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for code in Config.MATEK_CLASSES:
        lookup[code.lower()] = code
    for code, fullname in Config.MATEK_FULL_NAMES.items():
        lookup[_normalise_token(fullname)] = code
        lookup[fullname.lower().replace(" ", "")] = code
    return lookup


def _coerce_cancer_label(value) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, (int, np.integer)):
        idx = int(value)
        return idx if 0 <= idx < Config.NUM_RAW_CANCER else None
    token = _normalise_token(value)
    if token in CANCER_NAME_TO_INDEX:
        return CANCER_NAME_TO_INDEX[token]
    if token in FOLDER_TO_CANCER:
        return FOLDER_TO_CANCER[token]
    for key, idx in FOLDER_TO_CANCER.items():
        if key in token.split("_"):
            return idx
    return None


def _coerce_cell_type(value) -> Optional[str]:
    if value is None:
        return None
    token = _normalise_token(value)
    lookup = _class_lookup()
    if token.upper() in Config.MATEK_CLASSES:
        return token.upper()
    if token in lookup:
        return lookup[token]
    for key, code in lookup.items():
        if key and key in token:
            return code
    return None


def _coerce_float(value) -> Optional[float]:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    text = str(value).strip()
    if not text or text.lower() in {"na", "nan", "none", "null", "unknown", "not_reported"}:
        return None
    text = text.replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def _coerce_int_label(value, n_classes: int) -> Optional[int]:
    numeric = _coerce_float(value)
    if numeric is None:
        return None
    idx = int(numeric)
    return idx if 0 <= idx < n_classes else None


def _mapped_value(tokens: List[str], label_map: Dict) -> Optional[object]:
    if not label_map:
        return None
    normalised = {_normalise_token(k): v for k, v in label_map.items()}
    for token in tokens:
        t = _normalise_token(token)
        if t in normalised:
            return normalised[t]
        for key, value in normalised.items():
            if key and key in t.split("_"):
                return value
    return None


def _resolve_image_path(value, root: str, image_root: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    text = str(value).strip()
    if not text:
        return None
    if os.path.isabs(text):
        return text
    base = image_root or root
    return os.path.abspath(os.path.join(base, text))


def _transform_condition_value(value, feature: Dict) -> float:
    numeric = _coerce_float(value)
    if numeric is None:
        return float(feature.get("missing", 0.0))
    transform = str(feature.get("transform", "identity")).lower()
    if transform == "log1p":
        numeric = float(np.log1p(max(numeric, 0.0)))
    elif transform == "binary":
        numeric = 1.0 if numeric else 0.0

    if "min" in feature and "max" in feature:
        lo = float(feature["min"])
        hi = float(feature["max"])
        numeric = (numeric - lo) / max(hi - lo, 1e-8)
    elif "scale" in feature:
        numeric = numeric / max(float(feature["scale"]), 1e-8)

    if "clip" in feature and isinstance(feature["clip"], list) and len(feature["clip"]) == 2:
        numeric = float(np.clip(numeric, float(feature["clip"][0]), float(feature["clip"][1])))
    return float(numeric)


def _condition_from_metadata(row: pd.Series, spec: Dict, cell_type: str) -> np.ndarray:
    condition_spec = (
        _block(spec, "condition_vector")
        or _block(spec, "biomarkers")
        or _block(spec, "metadata_features")
    )
    base_mode = str(condition_spec.get("base", "morphology_prior")).lower()
    if base_mode in {"zeros", "clinical_only"}:
        vector = np.zeros(25, dtype=np.float32)
    else:
        vector = LabelMapper.get_condition_vector(cell_type).astype(np.float32)

    features = condition_spec.get("features", [])
    if isinstance(features, dict):
        features = [
            {"column": column, **(cfg if isinstance(cfg, dict) else {"index": cfg})}
            for column, cfg in features.items()
        ]
    for feature in features:
        if not isinstance(feature, dict):
            continue
        column = feature.get("column")
        index = feature.get("index")
        if column is None or index is None or column not in row.index:
            continue
        idx = int(index)
        if idx < 0:
            continue
        if idx >= len(vector):
            vector = np.pad(vector, (0, idx + 1 - len(vector))).astype(np.float32)
        vector[idx] = _transform_condition_value(row[column], feature)
    return vector.astype(np.float32)


class NormalizedDatasetBuilder:
    def __init__(self, config: Config):
        self.config = config
        self.dataset_loader = DatasetLoader(config)
        self.corpus_loader = CancerCorpusLoader(config)
        self.mapper = LabelMapper()

    def load_one(self, spec: Dict, manifest_dir: Optional[str] = None) -> pd.DataFrame:
        dataset_type = _dataset_type(spec)
        if dataset_type not in SUPPORTED_DATASET_TYPES:
            raise ValueError(
                f"unsupported dataset type '{dataset_type}'. "
                f"Supported: {sorted(SUPPORTED_DATASET_TYPES)}"
            )

        name = spec.get("name") or dataset_type
        path = _dataset_path(spec)
        if not path:
            raise ValueError(f"dataset '{name}' is missing required 'path'")
        root = _resolve_path(path, manifest_dir or self.config.BASE_DIR)

        if dataset_type == "matek19":
            df = self.dataset_loader.load_matek_dataset(find_image_root(root))
            default_label_source = _normalization_value(
                spec, "label_source", "morphology"
            )
        elif dataset_type == "pbc":
            df = self.dataset_loader.load_pbc(root)
            default_label_source = _normalization_value(
                spec, "label_source", "morphology"
            )
        elif dataset_type == "bone_marrow":
            df = self.dataset_loader.load_bone_marrow(root)
            default_label_source = _normalization_value(
                spec, "label_source", "morphology"
            )
        elif dataset_type in ("cancer_corpus", "cnmc"):
            df = self.corpus_loader.load_cnmc(root)
            default_label_source = _normalization_value(
                spec, "label_source", "diagnosis"
            )
        elif dataset_type in (
            "metadata_table",
            "clinical_metadata_table",
            "controlled_hematology_table",
        ):
            df = self._load_metadata_table(root, spec, name)
            default_label_source = str(
                _normalization_value(spec, "label_source", "diagnosis")
            )
        else:
            df = self._load_generic_image_tree(root, spec, name)
            default_label_source = str(
                _normalization_value(spec, "label_source", "diagnosis")
            )

        if not len(df):
            print(f"  warning: dataset '{name}' produced no rows from {root}")
            return pd.DataFrame(columns=CANONICAL_COLUMNS)

        df = df.copy()
        df["dataset_name"] = name
        df["source"] = df.get("source", _dataset_source(spec, name))
        if "label_source" not in df.columns:
            df["label_source"] = default_label_source
        self._validate(df, name)
        extra_columns = [column for column in df.columns if column not in CANONICAL_COLUMNS]
        return df[CANONICAL_COLUMNS + extra_columns]

    def _load_metadata_table(
        self, root: str, spec: Dict, dataset_name: str
    ) -> pd.DataFrame:
        storage = _block(spec, "storage")
        normalization = _block(spec, "normalization")
        table_name = (
            storage.get("metadata_table")
            or normalization.get("metadata_table")
            or normalization.get("metadata_file")
            or "metadata.csv"
        )
        table_path = _resolve_path(str(table_name), root)
        if not os.path.exists(table_path):
            print(f"  Metadata table not found for '{dataset_name}': {table_path}")
            return pd.DataFrame()

        print(f"\nLoading metadata-table dataset '{dataset_name}' from {table_path} ...")
        table = _read_table(table_path)
        column_map = normalization.get("column_map", {}) or {}
        label_map = _label_value(spec, "label_map", {}) or {}
        cell_type_map = _label_value(spec, "cell_type_map", {}) or {}
        source = _dataset_source(spec, dataset_name)
        default_label_source = str(_normalization_value(spec, "label_source", "diagnosis"))
        default_cell_type = _coerce_cell_type(
            _normalization_value(spec, "default_cell_type")
        )
        patient_regex = (
            _split_value(spec, "patient_id_regex")
            or _normalization_value(spec, "patient_id_regex")
            or self.config.PATIENT_ID_REGEX
        )

        image_columns = normalization.get("image_columns") or column_map.get("image_path")
        if isinstance(image_columns, str):
            image_columns = [image_columns]
        if not image_columns:
            image_columns = ["image_path"]
        image_kind_map = normalization.get("image_kind_map", {}) or {}
        image_root = storage.get("image_root") or normalization.get("image_root")
        if image_root:
            image_root = _resolve_path(str(image_root), root)

        records: List[Dict] = []
        skipped_no_image = 0
        skipped_no_label = 0
        for _, row in table.iterrows():
            label_column = column_map.get("cancer_label") or column_map.get("diagnosis")
            label_value = row[label_column] if label_column in table.columns else None
            mapped_label = _mapped_value([label_value], label_map)
            cancer_idx = _coerce_cancer_label(mapped_label)
            if cancer_idx is None:
                cancer_idx = _coerce_cancer_label(label_value)
            if cancer_idx is None:
                skipped_no_label += 1
                continue

            cell_column = column_map.get("cell_type")
            cell_value = row[cell_column] if cell_column in table.columns else None
            mapped_cell = _mapped_value([cell_value], cell_type_map)
            cell_type = _coerce_cell_type(mapped_cell) or _coerce_cell_type(cell_value)
            if cell_type is None:
                cell_type = default_cell_type or CANCER_TO_PROXY_CELL[int(cancer_idx)]

            base = self.mapper.derived_labels(cell_type)
            base["cancer_label"] = int(cancer_idx)
            conf_column = column_map.get("label_confidence")
            conf_value = (
                _coerce_float(row[conf_column])
                if conf_column in table.columns
                else _label_value(spec, "label_confidence", 1.0)
            )
            base["cancer_confidence"] = float(conf_value if conf_value is not None else 1.0)

            severity_column = column_map.get("severity")
            severity = (
                _coerce_int_label(row[severity_column], self.config.NUM_SEVERITY)
                if severity_column in table.columns
                else None
            )
            if severity is None:
                severity = self.mapper.get_severity(cell_type, int(cancer_idx))
            base["severity"] = severity

            prognosis_column = column_map.get("prognosis")
            prognosis = (
                _coerce_int_label(row[prognosis_column], self.config.NUM_PROGNOSIS)
                if prognosis_column in table.columns
                else None
            )
            if prognosis is None:
                prognosis = self.mapper.get_prognosis(int(cancer_idx), severity)
            base["prognosis"] = prognosis
            base["condition_vector"] = _condition_from_metadata(row, spec, cell_type)

            patient_column = column_map.get("patient_id")
            patient_id = (
                str(row[patient_column]).strip()
                if patient_column in table.columns and not pd.isna(row[patient_column])
                else None
            )
            label_source_column = column_map.get("label_source")
            label_source = (
                str(row[label_source_column]).strip()
                if label_source_column in table.columns and not pd.isna(row[label_source_column])
                else default_label_source
            )

            subtype_column = column_map.get("cancer_subtype") or column_map.get("subtype")
            subtype = (
                str(row[subtype_column]).strip()
                if subtype_column in table.columns and not pd.isna(row[subtype_column])
                else ""
            )

            for image_column in image_columns:
                if image_column not in table.columns:
                    skipped_no_image += 1
                    continue
                image_path = _resolve_image_path(row[image_column], root, image_root)
                if not image_path:
                    skipped_no_image += 1
                    continue
                item = dict(base)
                item["image_path"] = image_path
                item["cell_type"] = cell_type
                item["source"] = source
                item["label_source"] = label_source
                item["patient_id"] = patient_id or extract_patient_id(
                    image_path, source, patient_regex
                ) or f"{source}:img:{os.path.basename(image_path)}"
                item["has_patient_id"] = patient_id is not None or extract_patient_id(
                    image_path, source, patient_regex
                ) is not None
                item["image_kind"] = image_kind_map.get(image_column, image_column)
                item["cancer_subtype"] = subtype
                records.append(item)

        df = pd.DataFrame(records)
        print(f"  Metadata-table total: {len(df):,} images")
        if skipped_no_label:
            print(f"  Skipped {skipped_no_label:,} rows without a supported cancer label")
        if skipped_no_image:
            print(f"  Skipped {skipped_no_image:,} missing image references")
        return df

    def _load_generic_image_tree(
        self, root: str, spec: Dict, dataset_name: str
    ) -> pd.DataFrame:
        print(f"\nScanning generic image-tree dataset '{dataset_name}' at {root} ...")
        if not os.path.isdir(root):
            print(f"  Path not found: {root}")
            return pd.DataFrame()

        source = _dataset_source(spec, dataset_name)
        label_mode = str(
            _normalization_value(spec, "label_mode", "cancer_folder")
        ).lower().strip()
        label_map = _label_value(spec, "label_map", {}) or {}
        # single-diagnosis datasets (e.g. an MDS-only or MPN-only export) may not spell
        # the class out in any folder name, so allow a fixed fallback label for them.
        default_label = _coerce_cancer_label(_label_value(spec, "default_label"))
        default_cell_type = _coerce_cell_type(
            _normalization_value(spec, "default_cell_type")
        )
        patient_regex = (
            _split_value(spec, "patient_id_regex")
            or _normalization_value(spec, "patient_id_regex")
            or self.config.PATIENT_ID_REGEX
        )

        records: List[Dict] = []
        skipped = 0
        for dirpath, _, files in os.walk(root):
            rel = os.path.relpath(dirpath, root)
            parts = [p for p in rel.split(os.sep) if p not in (".", "")]
            for fname in files:
                if os.path.splitext(fname)[1].lower() not in IMAGE_EXTS:
                    continue
                image_path = os.path.join(dirpath, fname)
                tokens = parts + [os.path.basename(dirpath), fname]
                mapped = _mapped_value(tokens, label_map)

                cell_type = None
                cancer_idx = None
                if label_mode in ("cell_folder", "cell_type", "morphology"):
                    cell_type = _coerce_cell_type(mapped)
                    if cell_type is None:
                        for token in tokens:
                            cell_type = _coerce_cell_type(token)
                            if cell_type is not None:
                                break
                    if cell_type is not None:
                        base = self.mapper.derived_labels(cell_type)
                        cancer_idx = int(base["cancer_label"])
                    else:
                        skipped += 1
                        continue
                else:
                    # label_map entries take priority over the FOLDER_TO_CANCER
                    # keyword lookup -- critical for single-diagnosis datasets where
                    # every cell is from patients with one disease (e.g. an MDS-only
                    # export) but the cell-type subfolders contain generic hematology
                    # terms that partially match other cancer keywords.
                    cancer_idx = _coerce_cancer_label(mapped)
                    if cancer_idx is None and default_label is not None:
                        # When a caller commits to a fixed diagnosis for all images in
                        # this dataset, trust that rather than running partial token
                        # matching against FOLDER_TO_CANCER, which may fire on
                        # incidental cell-type words like "myeloblast" or "early".
                        cancer_idx = default_label
                    if cancer_idx is None:
                        for token in tokens:
                            cancer_idx = _coerce_cancer_label(token)
                            if cancer_idx is not None:
                                break
                    if cancer_idx is None:
                        skipped += 1
                        continue
                    cell_type = default_cell_type or CANCER_TO_PROXY_CELL[cancer_idx]
                    base = self.mapper.derived_labels(cell_type)
                    base["cancer_label"] = int(cancer_idx)
                    base["cancer_confidence"] = float(
                        _label_value(spec, "label_confidence", 1.0)
                    )

                severity = self.mapper.get_severity(cell_type, int(cancer_idx))
                base["severity"] = severity
                base["prognosis"] = self.mapper.get_prognosis(int(cancer_idx), severity)
                base["image_path"] = image_path
                base["cell_type"] = cell_type
                base["source"] = source
                base["label_source"] = str(
                    _normalization_value(
                        spec,
                        "label_source",
                        "morphology"
                        if label_mode in ("cell_folder", "cell_type", "morphology")
                        else "diagnosis",
                    )
                )
                pid = extract_patient_id(image_path, source, patient_regex)
                base["patient_id"] = pid or f"{source}:img:{os.path.basename(image_path)}"
                base["has_patient_id"] = pid is not None
                records.append(base)

        df = pd.DataFrame(records)
        print(f"  Generic image tree total: {len(df):,} images")
        if skipped:
            print(f"  Skipped {skipped:,} images without a supported label token")
        return df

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
        "schema_version": 2,
        "canonical_columns": CANONICAL_COLUMNS,
        "n_rows": int(len(df)),
        "leakage_policy": {
            "classifier_inputs": "image pixels/features only",
            "target_derived_columns_excluded_from_fast_ml": [
                "cell_type",
                "cell_type_idx",
                "cancer_label",
                "cancer_confidence",
                "hema_stage",
                "bmp_label",
                "severity",
                "prognosis",
                "condition_vector",
                "dataset_name",
                "source",
                "label_source",
            ],
            "auxiliary_losses": "trained only when label_source == morphology",
        },
        "quality": {
            "n_datasets": int(df["dataset_name"].nunique()),
            "n_sources": int(df["source"].nunique()),
            "duplicate_image_paths": int(df["image_path"].duplicated().sum()),
            "missing_image_paths": int(df["image_path"].isna().sum()),
            "missing_patient_ids": int((~df["has_patient_id"].astype(bool)).sum()),
            "condition_vector_dim": int(
                len(df["condition_vector"].iloc[0]) if len(df) else 0
            ),
        },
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
                    config.RAW_CANCER_CLASSES[i]: int((part["cancer_label"] == i).sum())
                    for i in range(config.NUM_RAW_CANCER)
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
