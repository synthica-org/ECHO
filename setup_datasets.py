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
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}")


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

    local = BASE_DIR / "kaggle.json"
    if local.exists() and not KAGGLE_JSON.exists():
        print(f"  Copying kaggle.json from project folder -> ~/.kaggle/")
        KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy(local, KAGGLE_JSON)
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
    print(f"      or here:              {local}")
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
        print(f"  No zip files found — may already be extracted.")
        return True

    for z in zips:
        print(f"  Unzipping {z.name}...")
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(directory)
        z.unlink()
        print(f"  Done, removed {z.name}")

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
        for d in dirs:
            d_lower = d.lower().strip()
            subdir = Path(root) / d
            if d_lower[:3] in codes_lower or any(c in d_lower for c in codes_lower):
                score += 1
            try:
                n = sum(
                    1
                    for f in os.listdir(subdir)
                    if Path(f).suffix.lower() in IMAGE_EXTS
                )
                if n > 5:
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
    for d in sorted(os.listdir(root)):
        dp = root / d
        if not dp.is_dir():
            continue
        n = sum(1 for f in os.listdir(dp) if Path(f).suffix.lower() in IMAGE_EXTS)
        if n > 0:
            total += n
            print(f"    [{n:5d} imgs]  {d}")

    print(f"\n  Total: {total:,} images")

    if total == 0:
        print("  WARNING: No images found after extraction.")
        return False

    if root != directory:
        rel = root.relative_to(BASE_DIR)
        print(f"\n  NOTE: Update MATEK_PATH in model.py:")
        print(f"    MATEK_PATH = os.path.join(BASE_DIR, '{rel}')")

    return True


def verify_bone_marrow(directory):
    banner("Verifying Bone Marrow")
    total = count_images(directory)
    subdirs = [d for d in os.listdir(directory) if (directory / d).is_dir()]

    print(f"  Directory   : {directory}")
    print(f"  Total images: {total:,}")
    print(f"  Subdirs     : {len(subdirs)}")
    for d in sorted(subdirs)[:10]:
        dp = directory / d
        n = sum(1 for f in os.listdir(dp) if Path(f).suffix.lower() in IMAGE_EXTS)
        print(f"    [{n:5d} imgs]  {d}")
    if len(subdirs) > 10:
        print(f"    ... and {len(subdirs)-10} more")

    if total == 0:
        print("  WARNING: No images found.")
        return False

    return True


def already_downloaded(directory, min_images=100):
    return count_images(directory) >= min_images


def main():
    banner("IEEEV5 Dataset Setup")
    print(f"  Project : {BASE_DIR}")
    print(f"  Data    : {DATA_DIR}")

    kaggle_bin = ensure_kaggle()
    if not kaggle_bin:
        sys.exit(1)

    if not setup_credentials():
        sys.exit(1)

    matek_ok = False
    if already_downloaded(MATEK_DIR):
        n = count_images(MATEK_DIR)
        print(f"\n  Matek-19 already present ({n:,} images), skipping.")
        matek_ok = True
    else:
        banner("Downloading Matek-19  (~1.5 GB, ~18k images)")
        if download_dataset(kaggle_bin, MATEK_SLUG, MATEK_DIR, "Matek-19"):
            unzip_all(MATEK_DIR)
            matek_ok = verify_matek(MATEK_DIR)

    bone_ok = False
    if already_downloaded(BONE_DIR):
        n = count_images(BONE_DIR)
        print(f"\n  Bone Marrow already present ({n:,} images), skipping.")
        bone_ok = True
    else:
        banner("Downloading Bone Marrow  (~3.8 GB, ~170k images)")
        print("  This may take several minutes.")
        if download_dataset(kaggle_bin, BONE_MARROW_SLUG, BONE_DIR, "Bone Marrow"):
            unzip_all(BONE_DIR)
            bone_ok = verify_bone_marrow(BONE_DIR)

    banner("Summary")
    matek_n = count_images(MATEK_DIR)
    bone_n = count_images(BONE_DIR)
    print(
        f"  Matek-19    : {'OK  (' + str(matek_n) + ' images)' if matek_ok else 'FAILED'}"
    )
    print(
        f"  Bone Marrow : {'OK  (' + str(bone_n)  + ' images)' if bone_ok  else 'FAILED (optional)'}"
    )

    if matek_ok:
        print("\n  Ready. Run:")
        print("    python model.py")
    else:
        print("\n  Matek-19 failed — check errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
