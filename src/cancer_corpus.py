"""Direct diagnosis-labelled images (folder name = cancer subtype).

Used alongside the Matek morphology pipeline so every one of the seven headline
classes can actually appear in train/val/test. C-NMC gives real ALL vs healthy;
Matek + bone marrow fill AML/CML/MDS/MPN through morphology when needed.
"""

import os
import re
from typing import Dict, List, Optional

import pandas as pd

from .config import Config
from .data import IMAGE_EXTS, extract_patient_id
from .labels import BiologicalMapper

# folder / filename token -> index in Config.CANCER_CLASSES
FOLDER_TO_CANCER: Dict[str, int] = {
    "healthy": 0, "normal": 0, "benign": 0, "hem": 0, "h": 0, "negative": 0,
    "aml": 1, "acute_myeloid": 1, "myeloblast": 1,
    "cml": 2, "chronic_myeloid": 2,
    "all": 3, "acute_lymphoblastic": 3, "lymphoblast": 3, "early": 3, "pre": 3, "pro": 3,
    "cll": 4, "chronic_lymphocytic": 4,
    "mds": 5, "myelodysplastic": 5, "dysplastic": 5,
    "mpn": 6, "myeloproliferative": 6,
}


def _token_to_cancer(token: str) -> Optional[int]:
    t = re.sub(r"[^a-z0-9]+", "_", token.lower()).strip("_")
    if t in FOLDER_TO_CANCER:
        return FOLDER_TO_CANCER[t]
    for key, idx in FOLDER_TO_CANCER.items():
        if key in t.split("_"):
            return idx
    return None


def _cnmc_patient_id(filename: str) -> Optional[str]:
    low = filename.lower()
    m = re.search(r"uid_(?P<pid>[a-z0-9]+)_\d+_\d+_(all|hem)", low)
    if m:
        return f"cnmc:{m.group('pid')}"
    return None


class CancerCorpusLoader:
    def __init__(self, config: Config):
        self.config = config
        self.mapper = BiologicalMapper()

    def _record_from_diagnosis(self, path: str, cancer_idx: int, source: str, cell_type: str = "UNK"):
        if cell_type == "UNK":
            # pick a morphology proxy so auxiliary heads still have targets
            proxy = {
                0: "NGS", 1: "MYB", 2: "PMO", 3: "LYA", 4: "LYA", 5: "EBO", 6: "BAS",
            }[cancer_idx]
            cell_type = proxy
        base = self.mapper.derived_labels(cell_type)
        base["cancer_label"] = cancer_idx
        base["label_source"] = "diagnosis"
        base["image_path"] = path
        base["cell_type"] = cell_type
        base["source"] = source
        pid = extract_patient_id(path, source, self.config.CNMC_PATIENT_REGEX or self.config.PATIENT_ID_REGEX)
        if pid is None:
            pid = _cnmc_patient_id(os.path.basename(path))
        base["patient_id"] = pid or f"{source}:img:{os.path.basename(path)}"
        base["has_patient_id"] = pid is not None
        return base

    def scan_tree(self, root: str, source: str) -> List[dict]:
        if not os.path.isdir(root):
            return []
        records = []
        for dirpath, _, files in os.walk(root):
            rel = os.path.relpath(dirpath, root)
            parts = [p for p in rel.split(os.sep) if p not in (".", "")]
            cancer_idx = None
            for part in parts + [os.path.basename(dirpath)]:
                cancer_idx = _token_to_cancer(part)
                if cancer_idx is not None:
                    break
            if cancer_idx is None:
                continue
            for fname in files:
                if os.path.splitext(fname)[1].lower() not in IMAGE_EXTS:
                    continue
                path = os.path.join(dirpath, fname)
                if cancer_idx is None:
                    # C-NMC filenames: 123_1_0_all.bmp
                    low = fname.lower()
                    if "_all." in low or low.endswith("_all"):
                        cancer_idx = 3
                    elif "_hem." in low or low.endswith("_hem"):
                        cancer_idx = 0
                if cancer_idx is None:
                    continue
                records.append(self._record_from_diagnosis(path, cancer_idx, source))
        return records

    def load_cnmc(self, root: str) -> pd.DataFrame:
        print(f"\nScanning C-NMC / leukemia corpus at {root} ...")
        records = self.scan_tree(root, "cnmc")
        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records)
        print(f"  C-NMC corpus: {len(df):,} images")
        for i, name in enumerate(Config.CANCER_CLASSES):
            n = int((df["cancer_label"] == i).sum())
            if n:
                print(f"    {name:8s}: {n:,}")
        return df

    @staticmethod
    def merge_with_morphology(corpus_df: pd.DataFrame, morph_df: pd.DataFrame) -> pd.DataFrame:
        """Prefer diagnosis labels; use morphology rows to cover missing classes."""
        if morph_df is None or not len(morph_df):
            if corpus_df is not None and len(corpus_df):
                return corpus_df.copy()
            return pd.DataFrame()
        if corpus_df is None or not len(corpus_df):
            morph_df = morph_df.copy()
            morph_df["label_source"] = "morphology"
            return morph_df
        morph_df = morph_df.copy()
        morph_df["label_source"] = "morphology"
        present = set(corpus_df["cancer_label"].unique())
        missing = [i for i in range(Config.NUM_CANCER) if i not in present]
        if missing:
            names = [Config.CANCER_CLASSES[i] for i in missing]
            print(f"  filling missing diagnosis classes from morphology map: {names}")
            extra = morph_df[morph_df["cancer_label"].isin(missing)]
            df = pd.concat([corpus_df, extra], ignore_index=True)
        else:
            df = pd.concat([corpus_df, morph_df], ignore_index=True)
        return df.sample(frac=1, random_state=42).reset_index(drop=True)
