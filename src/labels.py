from typing import Dict

import numpy as np

from .config import Config

MORPHOLOGY_PRIOR_DIM = 25


class LabelMapper:
    CELL_TO_HEMA = {
        "MYB": 1, "MOB": 1, "EBO": 1,
        "PMO": 2, "PMB": 2,
        "MYO": 3,
        "MMZ": 4,
        "NGB": 5,
        "NGS": 6, "EOS": 6, "BAS": 6, "MON": 6, "LYT": 6, "LYA": 6, "KSC": 6,
    }

    CELL_TO_CANCER = {
        "MYB": (1, 0.85), "MOB": (1, 0.80),
        "PMO": (2, 0.60), "PMB": (2, 0.55), "MYO": (2, 0.40), "MMZ": (2, 0.35),
        "LYA": (4, 0.65), "KSC": (4, 0.70),
        "EBO": (5, 0.50),
        "NGB": (0, 0.90), "NGS": (0, 0.95), "EOS": (0, 0.85),
        "BAS": (6, 0.40), "MON": (0, 0.80), "LYT": (0, 0.90),
    }

    CELL_TO_BMP = {
        "MYB": 5, "MOB": 5,
        "PMO": 1, "PMB": 1, "MYO": 1, "MMZ": 1,
        "NGB": 0, "NGS": 0, "EOS": 0, "BAS": 0, "MON": 0, "LYT": 0,
        "LYA": 2, "EBO": 3, "KSC": 4,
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
        # Real clinical values come from metadata tables (normalized_data._condition_from_metadata).
        # Cell-type-derived values were removed to prevent label leakage.
        return np.zeros(MORPHOLOGY_PRIOR_DIM, dtype=np.float32)

    @staticmethod
    def derived_labels(cell_type: str) -> Dict:
        cancer_label, cancer_conf = LabelMapper.CELL_TO_CANCER.get(cell_type, (0, 0.5))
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
