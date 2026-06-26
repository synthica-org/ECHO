import os
import sys
import shutil
import zipfile
import subprocess
import argparse
import json
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
MATEK_DIR = DATA_DIR / "matek19"
BONE_DIR = DATA_DIR / "bone_marrow"
KAGGLE_DIR = Path.home() / ".kaggle"
KAGGLE_JSON = KAGGLE_DIR / "kaggle.json"

MATEK_SLUG = "inhvnnhn/matek-19-dataset"
BONE_MARROW_SLUG = "andrewmvd/bone-marrow-cell-classification"
LEUKEMIA_CORPUS_SLUG = "andrewmvd/leukemia-classification"
CORPUS_DIR = DATA_DIR / "cancer_corpus" / "leukemia_classification"
SETUP_CONFIG = BASE_DIR / "setup_datasets.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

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


def banner(text):
    print(f"\n{text}")


def parse_args():
    parser = argparse.ArgumentParser(description="Download/register training datasets")
    parser.add_argument(
        "--skip-defaults",
        action="store_true",
        help="skip Matek/Bone/C-NMC downloads and only register/download the extra dataset",
    )
    parser.add_argument(
        "--manifest",
        default=str(DATA_DIR / "datasets.json"),
        help="dataset manifest to update",
    )
    parser.add_argument(
        "--setup-config",
        default=str(SETUP_CONFIG),
        help="structured setup/normalization instructions to materialize into the manifest",
    )
    parser.add_argument("--extra-name", help="name for a new dataset manifest entry")
    parser.add_argument(
        "--extra-type",
        default="generic_image_tree",
        choices=[
            "matek19",
            "pbc",
            "bone_marrow",
            "cancer_corpus",
            "cnmc",
            "generic_image_tree",
            "metadata_table",
            "clinical_metadata_table",
            "controlled_hematology_table",
        ],
        help="loader type for the new dataset",
    )
    parser.add_argument(
        "--extra-path",
        help="local path for the new dataset; defaults to data/<extra-name> for Kaggle downloads",
    )
    parser.add_argument("--extra-kaggle-slug", help="Kaggle dataset slug to download")
    parser.add_argument(
        "--extra-label-mode",
        default="cancer_folder",
        choices=["cancer_folder", "cell_folder", "metadata_table"],
        help="generic_image_tree label inference mode",
    )
    parser.add_argument(
        "--extra-metadata-table",
        help="metadata-table filename relative to --extra-path, e.g. metadata.csv",
    )
    parser.add_argument(
        "--extra-image-column",
        action="append",
        help="metadata-table image path column; repeat for WSI/ROI/single-cell columns",
    )
    parser.add_argument(
        "--extra-patient-column",
        default="patient_id",
        help="metadata-table patient id column",
    )
    parser.add_argument(
        "--extra-diagnosis-column",
        default="diagnosis",
        help="metadata-table diagnosis/coarse label column",
    )
    parser.add_argument(
        "--extra-cell-type-column",
        default=None,
        help="optional metadata-table cell type column",
    )
    parser.add_argument(
        "--extra-patient-regex",
        help="optional regex with a pid group or first capture group for patient IDs",
    )
    parser.add_argument(
        "--extra-disabled",
        action="store_true",
        help="register the extra dataset but leave it disabled in the manifest",
    )
    return parser.parse_args()


def find_kaggle_binary():
    venv_bin = Path(sys.executable).parent
    for candidate in [
        venv_bin / "kaggle",
        Path.home() / ".local" / "bin" / "kaggle",
        Path("/usr/local/bin/kaggle"),
        Path("/usr/bin/kaggle"),
    ]:
        if candidate.exists():
            return str(candidate)

    result = subprocess.run(["which", "kaggle"], capture_output=True, text=True)
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()

    return None


def ensure_kaggle():
    banner("Checking kaggle installation")

    kaggle_bin = find_kaggle_binary()
    if kaggle_bin:
        print(f"  kaggle binary: {kaggle_bin}")
        result = subprocess.run(
            [kaggle_bin, "--version"], capture_output=True, text=True
        )
        print(f"  {result.stdout.strip()}")
        return kaggle_bin

    print("  kaggle not found, installing...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle"], check=True)

    kaggle_bin = find_kaggle_binary()
    if kaggle_bin:
        print(f"  Installed: {kaggle_bin}")
        return kaggle_bin

    print("  ERROR: kaggle binary not found after install.")
    print(f"  Try running:  {sys.executable} -m pip install kaggle")
    return None


def setup_credentials():
    banner("Checking Kaggle credentials")

    local_credentials = BASE_DIR / "kaggle.json"
    if local_credentials.exists() and not KAGGLE_JSON.exists():
        print("  Copying kaggle.json from project folder -> ~/.kaggle/")
        KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy(local_credentials, KAGGLE_JSON)
        os.chmod(KAGGLE_JSON, 0o600)

    if KAGGLE_JSON.exists():
        os.chmod(KAGGLE_JSON, 0o600)
        print(f"  Credentials OK: {KAGGLE_JSON}")
        return True

    print("\n  ERROR: kaggle.json not found.")
    print("  Fix:")
    print("    1. Go to https://www.kaggle.com/settings")
    print("    2. API section -> Create New Token")
    print(f"   3. Place kaggle.json at: {KAGGLE_JSON}")
    print(f"      or here:              {local_credentials}")
    return False


def download_dataset(kaggle_bin, slug, dest_dir, label):
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n  Downloading {label}...")
    print(f"  Slug        : {slug}")
    print(f"  Destination : {dest_dir}")

    cmd = [
        kaggle_bin,
        "datasets",
        "download",
        "-d",
        slug,
        "-p",
        str(dest_dir),
        "--force",
    ]

    result = subprocess.run(cmd, text=True)

    if result.returncode != 0:
        print(f"\n  ERROR: download failed for {label}")
        return False

    print(f"  Download complete.")
    return True


def unzip_all(directory):
    zips = list(directory.glob("*.zip"))
    if not zips:
        print("  No zip files found; may already be extracted.")
        return True

    for archive_path in zips:
        print(f"  Unzipping {archive_path.name}...")
        with zipfile.ZipFile(archive_path, "r") as archive:
            archive.extractall(directory)
        archive_path.unlink()
        print(f"  Done, removed {archive_path.name}")

    return True


def download_url_archive(url, dest_dir, label):
    """Fetch a dataset that lives behind a plain HTTP(S) link (figshare, Zenodo, a
    university mirror...).  Kaggle datasets go through the kaggle client instead; this
    is the fallback for the open-access sources that don't have a Kaggle slug."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = url.split("?")[0].rstrip("/").split("/")[-1] or "download"
    if "." not in name:
        name += ".zip"  # figshare file ids carry no suffix; assume a zip bundle
    target = dest_dir / name
    print(f"\n  Downloading {label}...")
    print(f"  URL         : {url}")
    print(f"  Destination : {target}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(target, "wb") as out:
            shutil.copyfileobj(resp, out)
    except Exception as exc:
        print(f"  ERROR: download failed for {label}: {exc}")
        return False
    print(f"  Download complete ({target.stat().st_size / 1e6:.0f} MB).")
    return True


def count_images(directory):
    if not directory.exists():
        return 0
    return sum(
        1
        for _, _, files in os.walk(directory)
        for f in files
        if Path(f).suffix.lower() in IMAGE_EXTS
    )


def find_class_root(base, known_codes):
    codes_lower = {c.lower() for c in known_codes}
    best_path = base
    best_score = 0

    for root, dirs, _ in os.walk(base):
        score = 0
        image_subdirs = 0
        for dirname in dirs:
            dirname_lower = dirname.lower().strip()
            subdir = Path(root) / dirname
            if dirname_lower[:3] in codes_lower or any(
                c in dirname_lower for c in codes_lower
            ):
                score += 1
            try:
                image_count = sum(
                    1
                    for filename in os.listdir(subdir)
                    if Path(filename).suffix.lower() in IMAGE_EXTS
                )
                if image_count > 5:
                    image_subdirs += 1
            except PermissionError:
                pass

        if image_subdirs >= 5 and score > best_score:
            best_score = score
            best_path = Path(root)

        if score >= len(known_codes):
            return Path(root)

    return best_path


def verify_matek(directory):
    banner("Verifying Matek-19")
    root = find_class_root(directory, MATEK_CLASSES)
    total = 0

    print(f"  Class root: {root}")
    for dirname in sorted(os.listdir(root)):
        class_dir = root / dirname
        if not class_dir.is_dir():
            continue
        image_count = sum(
            1
            for filename in os.listdir(class_dir)
            if Path(filename).suffix.lower() in IMAGE_EXTS
        )
        if image_count > 0:
            total += image_count
            print(f"    [{image_count:5d} imgs]  {dirname}")

    print(f"\n  Total: {total:,} images")

    if total == 0:
        print("  WARNING: No images found after extraction.")
        return False

    if root != directory:
        relative_root = root.relative_to(BASE_DIR)
        print(f"\n  NOTE: Update MATEK_PATH in src/config.py:")
        print(f"    MATEK_PATH = os.path.join(DATA_DIR, '{relative_root}')")

    return True


def verify_bone_marrow(directory):
    banner("Verifying Bone Marrow")
    total = count_images(directory)
    subdirs = [d for d in os.listdir(directory) if (directory / d).is_dir()]

    print(f"  Directory   : {directory}")
    print(f"  Total images: {total:,}")
    print(f"  Subdirs     : {len(subdirs)}")
    for dirname in sorted(subdirs)[:10]:
        class_dir = directory / dirname
        image_count = sum(
            1
            for filename in os.listdir(class_dir)
            if Path(filename).suffix.lower() in IMAGE_EXTS
        )
        print(f"    [{image_count:5d} imgs]  {dirname}")
    if len(subdirs) > 10:
        print(f"    ... and {len(subdirs)-10} more")

    if total == 0:
        print("  WARNING: No images found.")
        return False

    return True


def already_downloaded(directory, min_images=100):
    return count_images(directory) >= min_images


def _manifest_relative(path: Path, manifest_path: Path) -> str:
    path = path.resolve()
    base = manifest_path.resolve().parent
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def _load_setup_payload(setup_config_path: Path) -> dict:
    if not setup_config_path.exists():
        return {}
    with open(setup_config_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload.get("datasets"), list):
        raise ValueError(f"{setup_config_path} must contain a datasets list")
    return payload


def _manifest_payload_from_setup(setup_config_path: Path) -> dict:
    payload = _load_setup_payload(setup_config_path)
    if not payload:
        return {}
    out = {
        k: v
        for k, v in payload.items()
        if k not in {"manifest_output", "normalized_output", "setup_instructions"}
    }
    out["datasets"] = payload.get("datasets", [])
    return out


def materialize_manifest_from_setup(setup_config_path: Path, manifest_path: Path) -> bool:
    payload = _manifest_payload_from_setup(setup_config_path)
    if not payload:
        return False
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"\n  Wrote normalized dataset manifest: {manifest_path}")
    print(f"  Source setup config             : {setup_config_path}")
    return True


def _default_manifest_payload(manifest_path: Path, setup_config_path: Path = None) -> dict:
    if setup_config_path is not None:
        payload = _manifest_payload_from_setup(setup_config_path)
        if payload:
            return payload
    return {
        "schema_version": 2,
        "datasets": [
            {
                "name": "matek19",
                "dataset_type": "matek19",
                "source": {"name": "matek19", "kind": "cell_morphology"},
                "storage": {"path": _manifest_relative(MATEK_DIR, manifest_path)},
                "normalization": {
                    "loader": "matek19",
                    "label_mode": "cell_folder",
                    "label_source": "morphology",
                },
                "labels": {"label_map": {}, "label_confidence": None},
                "split": {"group_by": "patient_id", "patient_id_regex": None},
                "training": {"use_for_train": True, "train_auxiliary_heads": True},
                "enabled": True,
            },
            {
                "name": "pbc",
                "dataset_type": "pbc",
                "source": {"name": "pbc", "kind": "cell_morphology"},
                "storage": {"path": _manifest_relative(DATA_DIR / "pbc", manifest_path)},
                "normalization": {
                    "loader": "pbc",
                    "label_mode": "cell_folder",
                    "label_source": "morphology",
                },
                "labels": {"label_map": {}, "label_confidence": None},
                "split": {"group_by": "patient_id", "patient_id_regex": None},
                "training": {"use_for_train": True, "train_auxiliary_heads": True},
                "enabled": False,
            },
            {
                "name": "bone_marrow",
                "dataset_type": "bone_marrow",
                "source": {"name": "bone_marrow", "kind": "cell_morphology"},
                "storage": {"path": _manifest_relative(BONE_DIR, manifest_path)},
                "normalization": {
                    "loader": "bone_marrow",
                    "label_mode": "cell_folder",
                    "label_source": "morphology",
                },
                "labels": {"label_map": {}, "label_confidence": None},
                "split": {"group_by": "patient_id", "patient_id_regex": None},
                "training": {"use_for_train": True, "train_auxiliary_heads": True},
                "enabled": True,
            },
            {
                "name": "cnmc",
                "dataset_type": "cancer_corpus",
                "source": {"name": "cnmc", "kind": "diagnosis"},
                "storage": {"path": _manifest_relative(CORPUS_DIR, manifest_path)},
                "normalization": {
                    "loader": "cancer_corpus",
                    "label_mode": "cancer_folder",
                    "label_source": "diagnosis",
                },
                "labels": {"label_map": {}, "label_confidence": 1.0},
                "split": {
                    "group_by": "patient_id",
                    "patient_id_regex": r"UID_(?P<pid>[A-Za-z0-9]+)_\d+_\d+_(all|hem)",
                },
                "training": {"use_for_train": True, "train_auxiliary_heads": False},
                "enabled": True,
            },
        ]
    }


def upsert_manifest_dataset(
    manifest_path: Path,
    *,
    name: str,
    dataset_type: str,
    path: Path,
    enabled: bool = True,
    label_mode: str = "cancer_folder",
    patient_regex: str = None,
    download_slug: str = None,
    metadata_table: str = None,
    image_columns: list = None,
    patient_column: str = "patient_id",
    diagnosis_column: str = "diagnosis",
    cell_type_column: str = None,
):
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = _default_manifest_payload(manifest_path, SETUP_CONFIG)
    datasets = payload.get("datasets")
    if not isinstance(datasets, list):
        datasets = []
        payload["datasets"] = datasets

    spec = {
        "name": name,
        "enabled": enabled,
        "dataset_type": dataset_type,
        "source": {
            "name": name,
            "kind": "diagnosis" if label_mode == "cancer_folder" else "cell_morphology",
        },
        "storage": {
            "path": _manifest_relative(path, manifest_path),
            "download": {
                "provider": "kaggle" if download_slug else "manual",
                "slug": download_slug,
                "required": False,
                "min_images": 100,
            },
        },
        "normalization": {
            "loader": dataset_type,
            "label_mode": label_mode,
            "label_source": "diagnosis"
            if label_mode == "cancer_folder"
            else "morphology",
            "default_cell_type": None,
            "image_extensions": [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"],
        },
        "labels": {
            "label_map": {},
            "cell_type_map": "diagnosis_proxy_cell_type"
            if label_mode == "cancer_folder"
            else "matek_classes",
            "label_confidence": 1.0 if label_mode == "cancer_folder" else None,
            "cancer_labels_are_direct_diagnosis": label_mode == "cancer_folder",
        },
        "split": {
            "group_by": "patient_id",
            "patient_id_regex": patient_regex,
            "fallback_group": "image_path",
        },
        "training": {
            "use_for_train": True,
            "use_for_eval": True,
            "allow_weak_cancer_labels": label_mode != "cancer_folder",
            "train_auxiliary_heads": label_mode != "cancer_folder",
        },
    }
    if dataset_type == "generic_image_tree":
        spec["labels"].update(
            {
                "label_map": {
                    "healthy": "Healthy",
                    "normal": "Healthy",
                    "aml": "AML",
                    "cml": "CML",
                    "all": "ALL",
                    "cll": "CLL",
                    "mds": "MDS",
                    "mpn": "MPN",
                },
            }
        )
    elif dataset_type in {
        "metadata_table",
        "clinical_metadata_table",
        "controlled_hematology_table",
    }:
        spec["source"]["kind"] = "controlled_clinical_diagnosis"
        spec["storage"]["metadata_table"] = "metadata.csv"
        spec["normalization"].update(
            {
                "loader": dataset_type,
                "label_mode": "metadata_table",
                "label_source": "diagnosis",
                "image_columns": ["image_path"],
                "column_map": {
                    "image_path": "image_path",
                    "patient_id": "patient_id",
                    "diagnosis": "diagnosis",
                    "cancer_subtype": "subtype",
                    "label_confidence": "label_confidence",
                    "cell_type": "cell_type",
                },
            }
        )
        spec["labels"].update(
            {
                "label_map": {
                    "healthy": "Healthy",
                    "normal": "Healthy",
                    "no_malignancy": "Healthy",
                    "control": "Healthy",
                    "aml": "AML",
                    "acute_myeloid_leukemia": "AML",
                    "cml": "CML",
                    "chronic_myeloid_leukemia": "CML",
                    "all": "ALL",
                    "acute_lymphoblastic_leukemia": "ALL",
                    "cll": "CLL",
                    "chronic_lymphocytic_leukemia": "CLL",
                    "mds": "MDS",
                    "myelodysplastic_syndrome": "MDS",
                    "mpn": "MPN",
                    "myeloproliferative_neoplasm": "MPN",
                    "chronic_myeloproliferative_disorder": "MPN",
                },
                "cell_type_map": {},
                "label_confidence": 1.0,
                "cancer_labels_are_direct_diagnosis": True,
            }
        )
        spec["condition_vector"] = {
            "base": "clinical_only",
            "features": [
                {"column": "blast_pct", "index": 0, "scale": 100, "clip": [0, 1], "missing": 0},
                {"column": "wbc", "index": 1, "transform": "log1p", "scale": 8, "clip": [0, 1], "missing": 0},
                {"column": "hemoglobin", "index": 2, "scale": 20, "clip": [0, 1], "missing": 0},
                {"column": "platelets", "index": 3, "transform": "log1p", "scale": 8, "clip": [0, 1], "missing": 0},
                {"column": "ldh", "index": 4, "transform": "log1p", "scale": 8, "clip": [0, 1], "missing": 0},
                {"column": "urate", "index": 5, "scale": 15, "clip": [0, 1], "missing": 0},
                {"column": "neutrophil_pct", "index": 6, "scale": 100, "clip": [0, 1], "missing": 0},
                {"column": "lymphocyte_pct", "index": 7, "scale": 100, "clip": [0, 1], "missing": 0},
                {"column": "monocyte_pct", "index": 8, "scale": 100, "clip": [0, 1], "missing": 0},
                {"column": "eosinophil_pct", "index": 9, "scale": 100, "clip": [0, 1], "missing": 0},
                {"column": "granule_size", "index": 21, "scale": 1, "clip": [0, 1], "missing": 0}
            ]
        }
        contract_image_columns = image_columns or ["image_path"]
        spec["data_contract"] = {
            "purpose": "Paper-ready controlled cohort gate. The dataset is not considered conclusion-ready until this contract passes.",
            "required_cancer_classes": [
                "Healthy",
                "AML",
                "CML",
                "ALL",
                "CLL",
                "MDS",
                "MPN",
            ],
            "required_image_columns": contract_image_columns,
            "required_metadata_columns": ["patient_id", "diagnosis", "subtype"],
            "required_biomarkers": [
                "blast_pct",
                "wbc",
                "hemoglobin",
                "platelets",
                "ldh",
                "neutrophil_pct",
                "lymphocyte_pct",
                "granule_size",
                "marrow_blast_pct",
                "dysplasia_score",
                "molecular_risk_score",
            ],
            "minimum_rows": 1000,
            "minimum_patients": 200,
            "minimum_patients_per_class": 20,
            "minimum_biomarker_coverage": 0.8,
            "minimum_image_column_coverage": 0.5,
            "require_existing_images": True,
            "require_direct_label_source": True,
        }
        if metadata_table:
            spec["storage"]["metadata_table"] = metadata_table
        if image_columns:
            spec["normalization"]["image_columns"] = image_columns
            spec["normalization"]["column_map"]["image_path"] = image_columns[0]
        if patient_column:
            spec["normalization"]["column_map"]["patient_id"] = patient_column
        if diagnosis_column:
            spec["normalization"]["column_map"]["diagnosis"] = diagnosis_column
        if cell_type_column:
            spec["normalization"]["column_map"]["cell_type"] = cell_type_column

    replaced = False
    for idx, item in enumerate(datasets):
        if item.get("name") == name:
            datasets[idx] = spec
            replaced = True
            break
    if not replaced:
        datasets.append(spec)

    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"\n  Registered dataset '{name}' in {manifest_path}")
    print(
        f"  type={dataset_type} path={spec['storage']['path']} enabled={enabled}"
    )


def provision_manifest_datasets(manifest_path: Path, kaggle_bin=None):
    """Download every enabled dataset declared in the manifest using the appropriate channel."""
    if not manifest_path.exists():
        return
    with open(manifest_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    datasets = [d for d in payload.get("datasets", []) if d.get("enabled", True)]
    if not datasets:
        return
    manifest_dir = manifest_path.resolve().parent
    banner("Provisioning enabled datasets from manifest")
    manual = []
    for spec in datasets:
        name = spec.get("name", "?")
        storage = spec.get("storage", {})
        rel = storage.get("path") or spec.get("path") or name
        dest = (manifest_dir / rel).resolve()
        download = storage.get("download", {}) or {}
        min_images = int(download.get("min_images", 100))

        if already_downloaded(dest, min_images=min_images):
            print(f"  {name}: present ({count_images(dest):,} images), skipping.")
            continue

        provider = (download.get("provider") or "").lower()
        slug = download.get("slug") or spec.get("source", {}).get("kaggle_slug")
        url = download.get("url")

        if provider == "kaggle" and slug:
            if kaggle_bin is None:
                kaggle_bin = ensure_kaggle()
                if not kaggle_bin or not setup_credentials():
                    manual.append((name, "kaggle.json missing", slug))
                    continue
            if download_dataset(kaggle_bin, slug, dest, name):
                unzip_all(dest)
        elif url and url.lower().startswith("http"):
            if download_url_archive(url, dest, name):
                unzip_all(dest)
        else:
            src = spec.get("source", {})
            ref = src.get("url") or src.get("doi") or provider or "see manifest"
            manual.append((name, provider or "manual", ref))

        if already_downloaded(dest, min_images=min_images):
            print(f"  {name}: ready ({count_images(dest):,} images).")
        elif dest.exists():
            print(f"  {name}: WARNING only {count_images(dest):,} images at {dest}.")

    if manual:
        banner("Manual datasets (no automatic download channel)")
        print("  These open datasets need a one-time manual fetch; the manifest entry")
        print("  is already wired, so once the files are in place the pipeline loads them:")
        for name, why, ref in manual:
            print(f"    - {name:22s} [{why}] -> {ref}")


def setup_extra_dataset(args, kaggle_bin=None):
    if not args.extra_name and not args.extra_kaggle_slug and not args.extra_path:
        return
    if not args.extra_name:
        print("\n  ERROR: --extra-name is required for extra dataset registration.")
        sys.exit(1)

    manifest_path = Path(args.manifest)
    dataset_path = Path(args.extra_path) if args.extra_path else DATA_DIR / args.extra_name
    if args.extra_kaggle_slug:
        if kaggle_bin is None:
            kaggle_bin = ensure_kaggle()
            if not kaggle_bin:
                sys.exit(1)
            if not setup_credentials():
                sys.exit(1)
        banner(f"Downloading extra dataset: {args.extra_name}")
        if download_dataset(
            kaggle_bin,
            args.extra_kaggle_slug,
            dataset_path,
            args.extra_name,
        ):
            unzip_all(dataset_path)

    if not dataset_path.exists():
        print(f"\n  WARNING: extra dataset path does not exist yet: {dataset_path}")
        print("  It will still be registered; fill it before running normalization.")

    upsert_manifest_dataset(
        manifest_path,
        name=args.extra_name,
        dataset_type=args.extra_type,
        path=dataset_path,
        enabled=not args.extra_disabled,
        label_mode=args.extra_label_mode,
        patient_regex=args.extra_patient_regex,
        download_slug=args.extra_kaggle_slug,
        metadata_table=args.extra_metadata_table,
        image_columns=args.extra_image_column,
        patient_column=args.extra_patient_column,
        diagnosis_column=args.extra_diagnosis_column,
        cell_type_column=args.extra_cell_type_column,
    )


def main():
    args = parse_args()
    manifest_path = Path(args.manifest)
    setup_config_path = Path(args.setup_config)
    banner("dataset setup")
    print(f"  Project : {BASE_DIR}")
    print(f"  Data    : {DATA_DIR}")

    kaggle_bin = None
    if args.skip_defaults:
        materialize_manifest_from_setup(setup_config_path, manifest_path)
        provision_manifest_datasets(manifest_path, kaggle_bin=None)
        setup_extra_dataset(args, kaggle_bin=None)
        print("\n  Skipped hard-coded default downloads (manifest datasets still provisioned).")
        return

    kaggle_bin = ensure_kaggle()
    if not kaggle_bin:
        sys.exit(1)

    if not setup_credentials():
        sys.exit(1)

    matek_ok = False
    if already_downloaded(MATEK_DIR):
        image_count = count_images(MATEK_DIR)
        print(f"\n  Matek-19 already present ({image_count:,} images), skipping.")
        matek_ok = True
    else:
        banner("Downloading Matek-19  (~1.5 GB, ~18k images)")
        if download_dataset(kaggle_bin, MATEK_SLUG, MATEK_DIR, "Matek-19"):
            unzip_all(MATEK_DIR)
            matek_ok = verify_matek(MATEK_DIR)

    bone_ok = False
    if already_downloaded(BONE_DIR):
        image_count = count_images(BONE_DIR)
        print(f"\n  Bone Marrow already present ({image_count:,} images), skipping.")
        bone_ok = True
    else:
        banner("Downloading Bone Marrow  (~3.8 GB, ~170k images)")
        print("  This may take several minutes.")
        if download_dataset(kaggle_bin, BONE_MARROW_SLUG, BONE_DIR, "Bone Marrow"):
            unzip_all(BONE_DIR)
            bone_ok = verify_bone_marrow(BONE_DIR)

    corpus_ok = False
    if already_downloaded(CORPUS_DIR, min_images=500):
        n = count_images(CORPUS_DIR)
        print(f"\n  Leukemia corpus (C-NMC) already present ({n:,} images), skipping.")
        corpus_ok = True
    else:
        banner(
            "Downloading Leukemia Classification / C-NMC  (~870 MB, ALL + hem labels)"
        )
        CORPUS_DIR.mkdir(parents=True, exist_ok=True)
        if download_dataset(
            kaggle_bin, LEUKEMIA_CORPUS_SLUG, CORPUS_DIR, "Leukemia corpus"
        ):
            unzip_all(CORPUS_DIR)
            n = count_images(CORPUS_DIR)
            corpus_ok = n >= 500
            print(f"  Corpus images: {n:,}")

    materialize_manifest_from_setup(setup_config_path, manifest_path)
    provision_manifest_datasets(manifest_path, kaggle_bin=kaggle_bin)
    setup_extra_dataset(args, kaggle_bin=kaggle_bin)

    banner("Summary")
    matek_count = count_images(MATEK_DIR)
    bone_count = count_images(BONE_DIR)
    matek_status = f"OK  ({matek_count} images)" if matek_ok else "FAILED"
    bone_status = f"OK  ({bone_count} images)" if bone_ok else "FAILED (optional)"
    print(f"  Matek-19    : {matek_status}")
    print(f"  Bone Marrow : {bone_status}")
    corpus_status = (
        f"OK  ({count_images(CORPUS_DIR)} images)"
        if corpus_ok
        else "FAILED (needed for ALL labels)"
    )
    print(f"  C-NMC corpus: {corpus_status}")

    if matek_ok:
        print("\n  Ready. Run:")
        print("    python run.py smoke   # offline self-test")
        print("    python run.py train   # full training with patient-level splits")
        print(
            "\n  NOTE: for patient-level (leakage-free) splitting, set "
            "Config.PATIENT_ID_REGEX in src/config.py to a pattern that matches\n"
            "  the donor/patient id in your image filenames. The public exports do "
            "not ship a stable id, so this is left unset by default and the\n"
            "  resulting limitation is reported in results_v5/metrics/dataset_stats.json."
        )
    else:
        print("\n  Matek-19 failed; check errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
