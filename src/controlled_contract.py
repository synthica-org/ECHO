import json
import os
from typing import Dict, List, Optional

import pandas as pd

from .config import Config
from .normalized_data import (
    _block,
    _coerce_cancer_label,
    _dataset_type,
    _label_value,
    _mapped_value,
    _normalization_value,
    _read_table,
    _resolve_image_path,
    _resolve_path,
)


DIRECT_LABEL_SOURCES = {
    "diagnosis",
    "clinical",
    "clinical_diagnosis",
    "pathology",
    "molecular",
    "controlled_clinical_diagnosis",
}


def _load_manifest_payload(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return {"datasets": payload}
    return payload


def _find_dataset(payload: Dict, dataset_name: str) -> Optional[Dict]:
    for spec in payload.get("datasets", []):
        if spec.get("name") == dataset_name:
            return spec
    return None


def _gate(name: str, passed: bool, evidence: str, action: str = "") -> Dict:
    return {
        "name": name,
        "status": "pass" if passed else "fail",
        "evidence": evidence,
        "action": action,
    }


def _column_map(spec: Dict) -> Dict:
    return _block(spec, "normalization").get("column_map", {}) or {}


def _mapped_column(spec: Dict, logical_name: str, default: Optional[str] = None) -> str:
    return str(_column_map(spec).get(logical_name) or default or logical_name)


def _image_columns(spec: Dict, contract: Dict) -> List[str]:
    normalization = _block(spec, "normalization")
    columns = (
        contract.get("required_image_columns")
        or normalization.get("image_columns")
        or _column_map(spec).get("image_path")
        or ["image_path"]
    )
    if isinstance(columns, str):
        return [columns]
    return [str(col) for col in columns]


def _is_missing(value) -> bool:
    try:
        if pd.isna(value):
            return True
    except TypeError:
        pass
    return str(value).strip() == ""


def _coverage(table: pd.DataFrame, column: str) -> float:
    if column not in table.columns or not len(table):
        return 0.0
    return float((~table[column].apply(_is_missing)).mean())


def _mapped_labels(table: pd.DataFrame, spec: Dict, diagnosis_column: str) -> pd.Series:
    label_map = _label_value(spec, "label_map", {}) or {}

    def _map(value):
        mapped = _mapped_value([value], label_map)
        idx = _coerce_cancer_label(mapped)
        return idx if idx is not None else _coerce_cancer_label(value)

    if diagnosis_column not in table.columns:
        return pd.Series([None] * len(table), index=table.index)
    return table[diagnosis_column].apply(_map)


def _dataset_root(spec: Dict, manifest_path: str, config: Config) -> str:
    storage = _block(spec, "storage")
    raw_path = str(storage.get("path") or spec.get("path"))
    if os.path.isabs(raw_path):
        return raw_path
    if os.path.basename(manifest_path) == "setup_datasets.json":
        return os.path.abspath(os.path.join(config.DATA_DIR, raw_path))
    return _resolve_path(raw_path, os.path.dirname(manifest_path))


def _resolve_table_path(spec: Dict, manifest_path: str, config: Config) -> str:
    root = _dataset_root(spec, manifest_path, config)
    storage = _block(spec, "storage")
    table_name = (
        storage.get("metadata_table")
        or _block(spec, "normalization").get("metadata_table")
        or "metadata.csv"
    )
    return _resolve_path(str(table_name), root)


def _resolve_image_root(spec: Dict, manifest_path: str, config: Config) -> Optional[str]:
    storage = _block(spec, "storage")
    root = _dataset_root(spec, manifest_path, config)
    image_root = storage.get("image_root") or _block(spec, "normalization").get("image_root")
    if not image_root:
        return None
    return _resolve_path(str(image_root), root)


def _write_report(report: Dict, output_dir: str) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "controlled_dataset_contract_report.json")
    md_path = os.path.join(output_dir, "controlled_dataset_contract_report.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)

    lines = [
        "# Controlled Dataset Contract Report",
        "",
        f"Dataset: `{report['dataset_name']}`",
        f"Overall status: **{report['overall_status']}**",
        "",
        "## Gates",
    ]
    for gate in report["gates"]:
        lines.append(
            f"- **{gate['status'].upper()}** `{gate['name']}`: {gate['evidence']}"
        )
        if gate.get("action") and gate["status"] != "pass":
            lines.append(f"  Action: {gate['action']}")
    lines.extend(["", "## Summary", report["summary"]])
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return {"json": json_path, "markdown": md_path}


def _template_columns(spec: Dict, contract: Dict) -> List[str]:
    columns: List[str] = []

    def add(column: str):
        if column and column not in columns:
            columns.append(column)

    for logical in contract.get(
        "required_metadata_columns", ["patient_id", "diagnosis", "subtype"]
    ):
        add(_mapped_column(spec, logical, logical))
    for logical in ("label_confidence", "label_source", "cell_type"):
        add(_mapped_column(spec, logical, logical))
    for column in _image_columns(spec, contract):
        add(column)
    for column in contract.get("required_biomarkers", []):
        add(str(column))
    return columns


def write_controlled_metadata_template(
    manifest_path: str,
    dataset_name: str,
    output_dir: Optional[str] = None,
    config: Config = Config,
) -> Dict:
    manifest_path = os.path.abspath(manifest_path)
    payload = _load_manifest_payload(manifest_path)
    spec = _find_dataset(payload, dataset_name)
    if spec is None:
        raise ValueError(f"dataset '{dataset_name}' not found in {manifest_path}")
    contract = _block(spec, "data_contract")
    if not contract:
        raise ValueError(f"dataset '{dataset_name}' has no data_contract block")

    if output_dir is None:
        output_dir = _dataset_root(spec, manifest_path, config)
    os.makedirs(output_dir, exist_ok=True)

    columns = _template_columns(spec, contract)
    csv_path = os.path.join(output_dir, "metadata_template.csv")
    json_path = os.path.join(output_dir, "metadata_template_dictionary.json")
    md_path = os.path.join(output_dir, "metadata_template_dictionary.md")
    pd.DataFrame(columns=columns).to_csv(csv_path, index=False)

    required_metadata = set(
        _mapped_column(spec, logical, logical)
        for logical in contract.get(
            "required_metadata_columns", ["patient_id", "diagnosis", "subtype"]
        )
    )
    required_images = set(_image_columns(spec, contract))
    required_biomarkers = set(str(col) for col in contract.get("required_biomarkers", []))
    optional = set(columns) - required_metadata - required_images - required_biomarkers
    dictionary = {
        "dataset_name": dataset_name,
        "template_csv": csv_path,
        "required_cancer_classes": contract.get(
            "required_cancer_classes", config.CANCER_CLASSES
        ),
        "minimum_rows": contract.get("minimum_rows"),
        "minimum_patients": contract.get("minimum_patients"),
        "minimum_patients_per_class": contract.get("minimum_patients_per_class"),
        "minimum_biomarker_coverage": contract.get("minimum_biomarker_coverage"),
        "minimum_image_column_coverage": contract.get("minimum_image_column_coverage"),
        "columns": [
            {
                "name": column,
                "required": column
                in (required_metadata | required_images | required_biomarkers),
                "role": (
                    "metadata"
                    if column in required_metadata
                    else "image_path"
                    if column in required_images
                    else "biomarker"
                    if column in required_biomarkers
                    else "optional_metadata"
                ),
            }
            for column in columns
        ],
        "allowed_label_sources": sorted(DIRECT_LABEL_SOURCES),
        "notes": [
            "This is a header-only template, not synthetic training data.",
            "Use real, legally obtained patient-level records only.",
            "Image path values should be relative to the configured image_root or absolute paths.",
        ],
    }
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(dictionary, handle, indent=2, default=str)

    lines = [
        "# Controlled Metadata Template",
        "",
        f"Dataset: `{dataset_name}`",
        "",
        "This file describes a header-only metadata template. It is not synthetic data.",
        "",
        "## Columns",
    ]
    for item in dictionary["columns"]:
        required = "required" if item["required"] else "optional"
        lines.append(f"- `{item['name']}` ({item['role']}, {required})")
    lines.extend(
        [
            "",
            "## Contract",
            f"- Required classes: {', '.join(dictionary['required_cancer_classes'])}",
            f"- Minimum rows: {dictionary['minimum_rows']}",
            f"- Minimum patients: {dictionary['minimum_patients']}",
            f"- Minimum patients/class: {dictionary['minimum_patients_per_class']}",
            f"- Minimum biomarker coverage: {dictionary['minimum_biomarker_coverage']}",
            f"- Minimum image-column coverage: {dictionary['minimum_image_column_coverage']}",
            "",
            "Use `python run.py validate-controlled-dataset` before training.",
        ]
    )
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    return {
        "dataset_name": dataset_name,
        "columns": columns,
        "paths": {
            "csv": csv_path,
            "json": json_path,
            "markdown": md_path,
        },
    }


def validate_controlled_dataset_contract(
    manifest_path: str,
    dataset_name: str,
    output_dir: str,
    config: Config = Config,
) -> Dict:
    manifest_path = os.path.abspath(manifest_path)
    gates: List[Dict] = []

    payload = _load_manifest_payload(manifest_path)
    spec = _find_dataset(payload, dataset_name)
    gates.append(
        _gate(
            "dataset_spec_exists",
            spec is not None,
            f"manifest={manifest_path}, dataset={dataset_name}",
            "Add the controlled dataset entry to the manifest.",
        )
    )
    if spec is None:
        report = {
            "dataset_name": dataset_name,
            "manifest": manifest_path,
            "overall_status": "not_ready",
            "gates": gates,
            "summary": "Controlled dataset spec is missing.",
        }
        report["paths"] = _write_report(report, output_dir)
        return report

    dataset_type = _dataset_type(spec)
    gates.append(
        _gate(
            "controlled_dataset_type",
            dataset_type == "controlled_hematology_table",
            f"dataset_type={dataset_type}",
            "Use dataset_type=controlled_hematology_table for the paper-ready cohort.",
        )
    )

    contract = _block(spec, "data_contract")
    gates.append(
        _gate(
            "data_contract_present",
            bool(contract),
            f"keys={sorted(contract.keys()) if contract else []}",
            "Add a data_contract block with class, patient, biomarker, and image requirements.",
        )
    )
    table_path = _resolve_table_path(spec, manifest_path, config)
    table_exists = os.path.exists(table_path)
    gates.append(
        _gate(
            "metadata_table_exists",
            table_exists,
            f"path={table_path}",
            "Place the legally obtained metadata table at the configured path.",
        )
    )

    table = _read_table(table_path) if table_exists else pd.DataFrame()
    minimum_rows = int(contract.get("minimum_rows", 1))
    gates.append(
        _gate(
            "minimum_rows",
            len(table) >= minimum_rows,
            f"rows={len(table)}, minimum={minimum_rows}",
            "Add the full controlled cohort metadata before training conclusions.",
        )
    )

    patient_column = _mapped_column(spec, "patient_id", "patient_id")
    diagnosis_column = _mapped_column(spec, "diagnosis", "diagnosis")
    subtype_column = _mapped_column(spec, "cancer_subtype", "subtype")
    required_metadata = [
        _mapped_column(spec, col, col)
        for col in contract.get(
            "required_metadata_columns", ["patient_id", "diagnosis", "subtype"]
        )
    ]
    missing_metadata = [col for col in required_metadata if col not in table.columns]
    gates.append(
        _gate(
            "required_metadata_columns",
            not missing_metadata,
            f"missing={missing_metadata}",
            "Add required patient, diagnosis, and subtype columns.",
        )
    )

    patient_coverage = _coverage(table, patient_column)
    minimum_patients = int(contract.get("minimum_patients", 1))
    n_patients = (
        int(table[patient_column].dropna().astype(str).str.strip().replace("", pd.NA).dropna().nunique())
        if patient_column in table.columns
        else 0
    )
    gates.append(
        _gate(
            "patient_id_coverage",
            patient_coverage >= 1.0 and n_patients >= minimum_patients,
            f"coverage={patient_coverage:.3f}, patients={n_patients}, minimum={minimum_patients}",
            "Every row needs a real patient identifier, and the cohort needs enough patients.",
        )
    )

    labels = _mapped_labels(table, spec, diagnosis_column)
    table_with_labels = table.copy()
    table_with_labels["_cancer_label_idx"] = labels
    required_classes = contract.get("required_cancer_classes", config.CANCER_CLASSES)
    required_idx = {
        config.CANCER_CLASSES.index(name)
        for name in required_classes
        if name in config.CANCER_CLASSES
    }
    present_idx = {int(x) for x in labels.dropna().tolist()}
    missing_classes = [
        config.CANCER_CLASSES[i] for i in sorted(required_idx - present_idx)
    ]
    gates.append(
        _gate(
            "all_required_cancer_classes_present",
            not missing_classes,
            f"present={[config.CANCER_CLASSES[i] for i in sorted(present_idx)]}, missing={missing_classes}",
            "Add direct-diagnosis rows for every required cancer class.",
        )
    )

    min_per_class = int(contract.get("minimum_patients_per_class", 1))
    patients_per_class = {}
    if patient_column in table_with_labels.columns:
        for idx in sorted(required_idx):
            part = table_with_labels[table_with_labels["_cancer_label_idx"] == idx]
            patients_per_class[config.CANCER_CLASSES[idx]] = int(
                part[patient_column].dropna().astype(str).nunique()
            )
    low_classes = [
        name for name, count in patients_per_class.items() if count < min_per_class
    ]
    gates.append(
        _gate(
            "minimum_patients_per_class",
            not low_classes and bool(patients_per_class),
            f"patients_per_class={patients_per_class}, minimum={min_per_class}",
            "Add enough independent patients/groups for every class.",
        )
    )

    label_source_column = _mapped_column(spec, "label_source", "label_source")
    default_label_source = str(_normalization_value(spec, "label_source", "diagnosis"))
    if label_source_column in table.columns:
        sources = set(table[label_source_column].dropna().astype(str).str.lower().str.strip())
    else:
        sources = {default_label_source.lower().strip()}
    require_direct = bool(contract.get("require_direct_label_source", True))
    direct_ok = (not require_direct) or sources.issubset(DIRECT_LABEL_SOURCES)
    gates.append(
        _gate(
            "direct_label_sources_only",
            direct_ok,
            f"label_sources={sorted(sources)}, allowed={sorted(DIRECT_LABEL_SOURCES)}",
            "Use only direct diagnosis/clinical label sources for the controlled cohort.",
        )
    )

    image_columns = _image_columns(spec, contract)
    missing_image_cols = [col for col in image_columns if col not in table.columns]
    gates.append(
        _gate(
            "required_image_columns",
            not missing_image_cols,
            f"missing={missing_image_cols}, required={image_columns}",
            "Add single-cell, ROI/multicell, and WSI/tile image path columns.",
        )
    )

    min_image_coverage = float(contract.get("minimum_image_column_coverage", 0.5))
    image_coverage = {col: _coverage(table, col) for col in image_columns}
    low_image_cols = [
        col for col, value in image_coverage.items() if value < min_image_coverage
    ]
    gates.append(
        _gate(
            "image_column_coverage",
            not low_image_cols and bool(image_coverage),
            f"coverage={image_coverage}, minimum={min_image_coverage}",
            "Populate each required image modality column for enough rows.",
        )
    )

    if bool(contract.get("require_existing_images", True)) and len(table):
        storage = _block(spec, "storage")
        root = _dataset_root(spec, manifest_path, config)
        image_root = _resolve_image_root(spec, manifest_path, config)
        missing_paths = 0
        checked_paths = 0
        duplicate_paths = 0
        all_paths = []
        for column in image_columns:
            if column not in table.columns:
                continue
            for value in table[column].tolist():
                image_path = _resolve_image_path(value, root, image_root)
                if not image_path:
                    continue
                checked_paths += 1
                all_paths.append(image_path)
                if not os.path.exists(image_path):
                    missing_paths += 1
        duplicate_paths = len(all_paths) - len(set(all_paths))
        image_path_ok = checked_paths > 0 and missing_paths == 0 and duplicate_paths == 0
        evidence = (
            f"checked={checked_paths}, missing_files={missing_paths}, "
            f"duplicate_image_paths={duplicate_paths}"
        )
    else:
        image_path_ok = True
        evidence = "existing image check disabled or empty table"
    gates.append(
        _gate(
            "image_paths_exist_and_unique",
            image_path_ok,
            evidence,
            "Fix missing or duplicate image paths before using the cohort.",
        )
    )

    required_biomarkers = contract.get("required_biomarkers", [])
    missing_biomarkers = [col for col in required_biomarkers if col not in table.columns]
    biomarker_coverage = {
        col: _coverage(table, col)
        for col in required_biomarkers
        if col in table.columns
    }
    min_biomarker_coverage = float(contract.get("minimum_biomarker_coverage", 0.8))
    low_biomarkers = [
        col for col, value in biomarker_coverage.items() if value < min_biomarker_coverage
    ]
    biomarker_ok = (
        not missing_biomarkers
        and not low_biomarkers
        and len(biomarker_coverage) == len(required_biomarkers)
    )
    gates.append(
        _gate(
            "biomarker_coverage",
            biomarker_ok,
            f"missing={missing_biomarkers}, low={low_biomarkers}, coverage={biomarker_coverage}",
            "Populate required real biomarker columns before condition-vector training claims.",
        )
    )

    subtype_coverage = _coverage(table, subtype_column)
    gates.append(
        _gate(
            "subtype_coverage",
            subtype_coverage >= 0.95,
            f"subtype_column={subtype_column}, coverage={subtype_coverage:.3f}",
            "Provide cancer subtype metadata for nearly every patient/row.",
        )
    )

    failures = [gate for gate in gates if gate["status"] != "pass"]
    overall = "ready" if not failures else "not_ready"
    summary = (
        "Controlled cohort satisfies the configured contract."
        if overall == "ready"
        else "Controlled cohort is not ready for paper conclusions."
    )
    report = {
        "dataset_name": dataset_name,
        "manifest": manifest_path,
        "metadata_table": table_path,
        "overall_status": overall,
        "n_rows": int(len(table)),
        "n_patients": int(n_patients),
        "gates": gates,
        "summary": summary,
    }
    report["paths"] = _write_report(report, output_dir)
    return report
