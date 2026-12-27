"""Метрики бинарной классификации: pAUC при TPR >= 0.8 (метрика ISIC 2024), PR-AUC, ROC-AUC, F1, Sensitivity."""
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve, recall_score,
                             roc_auc_score, roc_curve)


def pauc_above_tpr(y_true, y_score, min_tpr: float = 0.80) -> float:
    """Площадь под ROC-кривой в области TPR >= min_tpr. Максимум = 1 - min_tpr (0.2), случайный ответ ~0.02.

    Реализация эквивалентна официальной метрике соревнования: метки и оценки
    переворачиваются, и считается обычный pAUC по FPR <= 1 - min_tpr.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    if len(np.unique(y_true)) < 2:
        raise ValueError("В y_true должны быть оба класса")
    max_fpr = 1.0 - min_tpr
    fpr, tpr, _ = roc_curve(1 - y_true, -y_score)
    stop = np.searchsorted(fpr, max_fpr, side="left")
    tpr_at_max = np.interp(max_fpr, fpr[stop - 1 : stop + 1], tpr[stop - 1 : stop + 1])
    fpr = np.append(fpr[:stop], max_fpr)
    tpr = np.append(tpr[:stop], tpr_at_max)
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(trapz_fn(tpr, fpr))


def pr_auc(y_true, y_score) -> float:
    return float(average_precision_score(y_true, y_score))


def evaluate(y_true, y_score) -> dict[str, float]:
    return {"pauc": pauc_above_tpr(y_true, y_score), "pr_auc": pr_auc(y_true, y_score)}


# ---- метрики для сравнения бейзлайнов: ROC-AUC, F1, Sensitivity -------------------------------
# Negatives в кэше картинок прорежены, поэтому у них есть вес (= 1 / доля отобранных). Веса
# восстанавливают реальную распространённость класса: без них F1/precision были бы завышены.
def best_f1_threshold(y_true, y_score, sample_weight=None) -> float:
    """Порог, максимизирующий (взвешенный) F1. На CV подбирается по OOF-оценкам, а не на holdout."""
    p, r, thr = precision_recall_curve(y_true, y_score, sample_weight=sample_weight)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))])


def sensitivity_at_specificity(y_true, y_score, specificity: float, sample_weight=None) -> float:
    neg = np.asarray(y_true) == 0
    w = np.ones(len(neg)) if sample_weight is None else np.asarray(sample_weight)
    s = np.asarray(y_score, dtype=float)
    order = np.argsort(s[neg])
    cw = np.cumsum(w[neg][order]) / w[neg].sum()
    thr = s[neg][order][min(np.searchsorted(cw, specificity), neg.sum() - 1)]
    return float(((s[~neg] > thr)).mean())


def report(y_true, y_score, threshold: float | None = None, sample_weight=None) -> dict[str, float]:
    """pAUC соревнования (главная), ROC-AUC, PR-AUC, Sens@Spec90/95, F1 и Sensitivity. threshold=None -> порог лучшего F1 на этих же данных."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    thr = best_f1_threshold(y_true, y_score, sample_weight) if threshold is None else threshold
    pred = (y_score >= thr).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score, sample_weight=sample_weight)),
        "f1": float(f1_score(y_true, pred, sample_weight=sample_weight, zero_division=0)),
        "sensitivity": float(recall_score(y_true, pred, sample_weight=sample_weight, zero_division=0)),
        "sens@spec90": sensitivity_at_specificity(y_true, y_score, 0.90, sample_weight),
        "sens@spec95": sensitivity_at_specificity(y_true, y_score, 0.95, sample_weight),
        "pauc": pauc_above_tpr(y_true, y_score),
        "pr_auc": pr_auc(y_true, y_score),
        "threshold": float(thr),
    }
