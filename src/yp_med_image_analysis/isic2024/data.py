"""Загрузка метаданных ISIC 2024 и список запрещённых признаков."""
import os
from pathlib import Path

import pandas as pd

from ..common.paths import LOGS_ROOT, MODELS_ROOT, PROCESSED_ROOT, RAW_ROOT, REPORTS_ROOT, ROOT  # noqa: F401

NAME = "isic2024"
RAW_DIR = RAW_ROOT / "task_2024"
PROCESSED_DIR = PROCESSED_ROOT / NAME
# Один эксперимент = одно имя: свой сплит, свои отчёты, веса и логи. Выбирается переменной ISIC_EXPERIMENT.
EXPERIMENT = os.environ.get("ISIC_EXPERIMENT", "exp2_seed7")
REPORTS_STUDY = REPORTS_ROOT / NAME                    # отчёты всех экспериментов исследования
REPORTS_DIR = REPORTS_STUDY / EXPERIMENT               # метрики, OOF, runs/<модель>/ (оценки фолдов, config.json)
MODELS_DIR = MODELS_ROOT / NAME / EXPERIMENT           # веса: <модель>/fold<k>.pt
LOGS_DIR = LOGS_ROOT / NAME / EXPERIMENT
SPLITS_FILE = PROCESSED_DIR / f"splits_{EXPERIMENT}.csv"

TARGET = "target"
GROUP = "patient_id"
ID = "isic_id"

# Колонки, которых нет в тесте соревнования, либо которые напрямую кодируют ответ (см. EDA, раздел 3).
LEAKY_COLS = [
    "lesion_id",
    "iddx_full", "iddx_1", "iddx_2", "iddx_3", "iddx_4", "iddx_5",
    "mel_mitotic_index", "mel_thick_mm",
    "tbp_lv_dnn_lesion_confidence",
]
# Не признаки: источник (конфаундер, нужен только для срезов), константа, служебные.
NON_FEATURE_COLS = [TARGET, ID, "attribution", "copyright_license", "image_type"]


def load_metadata(path: Path | None = None) -> pd.DataFrame:
    """Читает train-metadata.csv целиком (все колонки, включая запрещённые)."""
    return pd.read_csv(path or RAW_DIR / "train-metadata.csv", low_memory=False)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Колонки, допустимые как признаки: без утечек и служебных."""
    banned = set(LEAKY_COLS) | set(NON_FEATURE_COLS)
    return [c for c in df.columns if c not in banned]
