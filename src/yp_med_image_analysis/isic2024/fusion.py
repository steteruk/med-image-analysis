"""Объединение оценок картинки и таблицы: blend (среднее рангов) и stack на логистической регрессии.

LightGBM-stack (таблица + оценка сети как признак) строится через tabular.seed_scores с колонкой `img` в X.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def logit(p, eps: float = 1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def rank_pct(v) -> np.ndarray:
    return pd.Series(v).rank(pct=True).to_numpy()


def blend_cv(tab, img, fold) -> np.ndarray:
    """Среднее рангов 0.5/0.5; ранги считаются внутри каждого CV-фолда (у фолд-моделей разный масштаб оценок)."""
    r = lambda v: pd.Series(v).groupby(fold).rank(pct=True).to_numpy()
    return 0.5 * r(tab) + 0.5 * r(img)


def blend_test(tab, img) -> np.ndarray:
    """То же для теста: ранги внутри всего теста."""
    return 0.5 * rank_pct(tab) + 0.5 * rank_pct(img)


def lr_stack(tab_cv, img_cv, y_cv, fold_cv, tab_te=None, img_te=None):
    """Логистическая регрессия на двух входах (logit оценки таблицы, оценка сети), z-нормировка по CV-строкам.

    Возвращает (OOF-оценки по фолдам, веса по фолдам [n_folds, 2], оценки теста или None).
    OOF: регрессия обучается на OOF-оценках других фолдов. Тест: обучение на всех CV-строках.
    Два параметра — переобучиться она практически не может, утечка пренебрежимо мала."""
    Z0 = np.c_[logit(tab_cv), img_cv]
    mu, sd = Z0.mean(0), Z0.std(0)
    Z = (Z0 - mu) / sd
    oof, W = np.zeros(len(y_cv)), []
    for k in np.unique(fold_cv):
        m = LogisticRegression(max_iter=1000).fit(Z[fold_cv != k], y_cv[fold_cv != k])
        oof[fold_cv == k] = m.decision_function(Z[fold_cv == k])
        W.append(m.coef_[0])
    te = None
    if tab_te is not None:
        m = LogisticRegression(max_iter=1000).fit(Z, y_cv)
        te = m.decision_function((np.c_[logit(tab_te), img_te] - mu) / sd)
    return oof, np.array(W), te
