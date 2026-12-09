"""Разбиения с группировкой (например, по пациенту): holdout + StratifiedGroupKFold. Детерминировано по seed."""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HOLDOUT = -1
HOLDOUT_SPLITS = 5  # 1 из 5 групп (~20%) уходит в тест: 80/20


def make_group_splits(df: pd.DataFrame, target: str, group: str, seed: int = 42, n_folds: int = 5,
                      holdout: bool = True, holdout_splits: int = HOLDOUT_SPLITS) -> pd.Series:
    """Series `fold` (индекс как у df): -1 = тест (20 %, не трогаем до конца), 0..n_folds-1 = CV-фолды.

    Группа (пациент) целиком попадает в один фолд или в holdout; `target` стратифицируется.
    """
    fold = pd.Series(0, index=df.index, name="fold", dtype="int16")
    rest = df.index
    if holdout:
        sgkf = StratifiedGroupKFold(holdout_splits, shuffle=True, random_state=seed)
        _, ho_pos = next(sgkf.split(df, df[target], df[group]))
        fold.iloc[ho_pos] = HOLDOUT
        rest = df.index[fold != HOLDOUT]
    sub = df.loc[rest]
    sgkf = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
    for k, (_, val_pos) in enumerate(sgkf.split(sub, sub[target], sub[group])):
        fold.loc[sub.index[val_pos]] = k
    return fold


def split_report(df: pd.DataFrame, fold: pd.Series, target: str, group: str) -> pd.DataFrame:
    g = df.assign(fold=fold).groupby("fold")
    return pd.DataFrame({"rows": g.size(), "groups": g[group].nunique(), "positives": g[target].sum(),
                         "positives_%": (g[target].mean() * 100).round(3)})


def check_no_leak(df: pd.DataFrame, fold: pd.Series, group: str) -> None:
    """Каждая группа должна быть ровно в одном фолде."""
    n = df.assign(fold=fold).groupby(group)["fold"].nunique()
    assert (n == 1).all(), f"{(n > 1).sum()} групп попали в несколько фолдов"
