"""Строит и сохраняет сплиты (data/processed/isic2024/splits_<эксперимент>.csv, эксперимент = переменная ISIC_EXPERIMENT), печатает отчёт и Dummy-baseline."""
import argparse

import numpy as np
import pandas as pd

from yp_med_image_analysis.isic2024.cv import HOLDOUT, check_no_leak, make_splits, save_splits, split_report
from yp_med_image_analysis.isic2024.data import REPORTS_DIR, load_metadata
from yp_med_image_analysis.common.metrics import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--avoid-test-of", default=None,
                help="splits.csv прежнего эксперимента: пациенты его теста в новый тест НЕ попадают (идут в обучение)")
a = ap.parse_args()
df = load_metadata()
if a.avoid_test_of is None:
    fold = make_splits(df) if a.seed is None else make_splits(df, seed=a.seed)
else:  # новый тест (~20 %) берём только из пациентов, не бывших в старом тесте; старый тест уходит в обучающие фолды
    from yp_med_image_analysis.common.cv import make_group_splits
    from yp_med_image_analysis.isic2024.data import GROUP, TARGET
    old = pd.read_csv(a.avoid_test_of)
    old_test = set(old[old.fold == HOLDOUT].patient_id)
    pool = df[~df[GROUP].isin(old_test)]
    n_hold = int(round(0.2 * df[GROUP].nunique()))
    k = round(pool[GROUP].nunique() / n_hold)  # ~1/k пула = ~20 % всех пациентов
    ho = make_group_splits(pool, TARGET, GROUP, a.seed or 7, n_folds=2, holdout=True, holdout_splits=k) == HOLDOUT
    test_idx = pool.index[ho.to_numpy()]
    rest = df.drop(index=test_idx)
    fold = pd.Series(HOLDOUT, index=df.index, dtype="int16")
    fold.loc[rest.index] = make_group_splits(rest, TARGET, GROUP, a.seed or 7, n_folds=5, holdout=False)
    assert not (set(df.loc[test_idx, GROUP]) & old_test)
check_no_leak(df, fold)
print("сохранено:", save_splits(df, fold))
rep = split_report(df, fold)
print(rep, "\n")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
rep.to_csv(REPORTS_DIR / "split_report.csv")  # маленькая таблица для отчёта (ML.ipynb не нужны ни метаданные, ни сплит)

rng = np.random.default_rng(0)
cv = df[fold != HOLDOUT]
print("Dummy: случайные оценки, pAUC/PR-AUC по CV-фолдам")
for k in range(5):
    m = fold[cv.index] == k
    print(k, {a: round(b, 4) for a, b in evaluate(cv.target[m], rng.random(m.sum())).items()})
print("Константа (всё равно):", evaluate(cv.target, np.zeros(len(cv))))
