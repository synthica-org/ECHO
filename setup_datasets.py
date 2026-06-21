import os
import sys
import shutil
import zipfile
import subprocess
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


def main():
    banner("dataset setup")
    print(f"  Project : {BASE_DIR}")
    print(f"  Data    : {DATA_DIR}")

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
