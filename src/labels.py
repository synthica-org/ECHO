from typing import Dict

import numpy as np

from .config import Config

MORPHOLOGY_PRIOR_DIM = 25


class LabelMapper:
    CELL_TO_HEMA = {
        "MYB": 1,
        "MOB": 1,
        "EBO": 1,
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
            return 3 if cancer_label in (1, 5) else 2
        if cell_type in {"PMO", "PMB", "MYO"}:
            return 2
        return 1

    @staticmethod
    def get_prognosis(cancer_label: int, severity: int) -> int:
        if cancer_label == 0:
            return 0
        if cancer_label == 1:
            return 3 if severity >= 3 else 2
        if cancer_label == 2:
            return 1
        if cancer_label in (3, 4):
            return 0 if severity <= 2 else 3
        return 1

    @staticmethod
    def get_condition_vector(cell_type: str) -> np.ndarray:
        v = np.zeros(MORPHOLOGY_PRIOR_DIM, dtype=np.float32)
        idx = (
            Config.MATEK_CLASSES.index(cell_type)
            if cell_type in Config.MATEK_CLASSES
            else 0
        )
        v[idx] = 1.0
        v[15] = LabelMapper.CELL_TO_HEMA.get(cell_type, 6) / 6.0
        v[16] = 1.0 if cell_type in {"MYB", "MOB", "EBO"} else 0.0
        mat = {
            "MYB": 0.0,
            "MOB": 0.0,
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
        v[17] = mat.get(cell_type, 0.5)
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
        v[18] = float(cell_type in myeloid)
        v[19] = float(cell_type in {"LYT", "LYA", "KSC"})
        v[20] = float(cell_type == "EBO")
        gran = {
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
        v[21] = gran.get(cell_type, 0.3)
        nuc = {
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
        v[22] = nuc.get(cell_type, 0.5)
        v[23] = 1.0 - v[22]
        chrom = {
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
        v[24] = chrom.get(cell_type, 0.5)
        return v

    @staticmethod
    def derived_labels(cell_type: str) -> Dict:
        cancer_label, cancer_conf = LabelMapper.CELL_TO_CANCER.get(
            cell_type, (0, 0.5)
        )
        severity = LabelMapper.get_severity(cell_type, cancer_label)
        return {
            "cell_type_idx": Config.MATEK_CLASSES.index(cell_type),
            "cancer_label": cancer_label,
            "cancer_confidence": cancer_conf,
            "hema_stage": LabelMapper.CELL_TO_HEMA.get(cell_type, 6),
            "bmp_label": LabelMapper.CELL_TO_BMP.get(cell_type, 0),
            "severity": severity,
            "prognosis": LabelMapper.get_prognosis(cancer_label, severity),
            "condition_vector": LabelMapper.get_condition_vector(cell_type),
        }
