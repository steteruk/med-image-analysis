"""Разбиение ISIC 2018 на train / val / test (70/15/15), случайное, детерминировано по seed.

val — для ранней остановки и выбора лучшей эпохи/конфигурации; test открывается один раз в конце эксперимента.
В Task 1 нет идентификатора пациента, поэтому групп нет: делим снимки.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from .data import ID, SPLIT, SPLITS_FILE, TEST, TRAIN, VAL

SEED = 42  # как в исходном ML.ipynb; эксперимент exp1_seed42


def make_splits(df: pd.DataFrame, seed: int = SEED, val_frac: float = 0.15, test_frac: float = 0.15) -> pd.Series:
    """Series `split` (индекс как у df): train / val / test. Сначала отделяем val+test, потом делим их пополам."""
    train, rest = train_test_split(df.index, test_size=val_frac + test_frac, random_state=seed)
    val, test = train_test_split(rest, test_size=test_frac / (val_frac + test_frac), random_state=seed)
    split = pd.Series(TRAIN, index=df.index, name=SPLIT)
    split.loc[val], split.loc[test] = VAL, TEST
    return split


def split_report(df: pd.DataFrame, split: pd.Series) -> pd.DataFrame:
    n = split.value_counts().reindex([TRAIN, VAL, TEST])
    return pd.DataFrame({"images": n, "share_%": (n / len(df) * 100).round(1)})


def check_no_leak(df: pd.DataFrame, split: pd.Series) -> None:
    """Каждый снимок ровно в одной части, идентификаторы уникальны."""
    assert df[ID].is_unique, "дубликаты image_id"
    assert split.notna().all() and set(split) <= {TRAIN, VAL, TEST}, "у части снимков нет метки split"


def save_splits(df: pd.DataFrame, split: pd.Series, path=None):
    path = path or SPLITS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({ID: df[ID], SPLIT: split}).to_csv(path, index=False)
    return path


def load_splits(path=None) -> pd.DataFrame:
    return pd.read_csv(path or SPLITS_FILE)
