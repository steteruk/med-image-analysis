"""Сплиты ISIC 2024: группы = patient_id, стратификация по target. Логика — в common.cv."""
import pandas as pd

from ..common.cv import HOLDOUT, check_no_leak as _check, make_group_splits, split_report as _report  # noqa: F401
from .data import GROUP, ID, SPLITS_FILE, TARGET

SEED = 7  # сплит эксперимента exp2_seed7 (exp1 шёл на seed=42, exp3 — на seed=11)
N_FOLDS = 5


def make_splits(df: pd.DataFrame, seed: int = SEED, n_folds: int = N_FOLDS, holdout: bool = True) -> pd.Series:
    return make_group_splits(df, TARGET, GROUP, seed, n_folds, holdout)


def check_no_leak(df: pd.DataFrame, fold: pd.Series) -> None:
    _check(df, fold, GROUP)


def split_report(df: pd.DataFrame, fold: pd.Series) -> pd.DataFrame:
    return _report(df, fold, TARGET, GROUP)


def save_splits(df: pd.DataFrame, fold: pd.Series, path=None):
    path = path or SPLITS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({ID: df[ID], GROUP: df[GROUP], TARGET: df[TARGET], "fold": fold}).to_csv(path, index=False)
    return path


def load_splits(path=None) -> pd.DataFrame:
    return pd.read_csv(path or SPLITS_FILE)
