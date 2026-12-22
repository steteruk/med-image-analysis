"""Оценка моделей: метрики по CV-фолдам с общим порогом, бутстреп по пациентам, парные разности, вердикт."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..common.metrics import best_f1_threshold, pauc_above_tpr, pr_auc, report

PAIRED_METRICS = {"pauc": pauc_above_tpr, "roc_auc": roc_auc_score, "pr_auc": pr_auc}


def fold_metrics(y, fold, score, thr: float | None = None):
    """Метрики `report` по каждому CV-фолду (fold >= 0). Порог F1 один на все фолды: по всем OOF-оценкам, если не задан.
    Возвращает (DataFrame с индексом fold, порог)."""
    y, fold, score = np.asarray(y), np.asarray(fold), np.asarray(score)
    cv = fold >= 0
    thr = best_f1_threshold(y[cv], score[cv]) if thr is None else thr
    rows = [report(y[fold == k], score[fold == k], thr) | {"fold": int(k)} for k in np.unique(fold[cv])]
    return pd.DataFrame(rows).set_index("fold"), thr


def patient_bootstrap(patients, y, n_boot: int = 400, seed: int = 0, min_pos: int = 5) -> list[np.ndarray]:
    """Бутстреп-выборки (индексы строк): пациенты тянутся с возвращением целиком. Выборки, где мало positives, отбрасываются."""
    groups = list(pd.Series(np.arange(len(y))).groupby(np.asarray(patients)).apply(np.array))
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(n_boot)]
    return [d for d in draws if np.asarray(y)[d].sum() >= min_pos]


def metrics_with_ci(y, scores: dict, thresholds: dict, draws, log=print) -> pd.DataFrame:
    """Метрики `report` на всех данных и 95 % интервалы по бутстрепу: строки variant, metric, value, ci_low, ci_high."""
    y, rows = np.asarray(y), []
    for v, s in scores.items():
        pt = report(y, s, thresholds[v])
        bs = pd.DataFrame([report(y[d], s[d], thresholds[v]) for d in draws])
        for m, val in pt.items():
            lo, hi = np.percentile(bs[m], [2.5, 97.5]) if m != "threshold" else (np.nan, np.nan)
            rows.append({"variant": v, "metric": m, "value": val, "ci_low": lo, "ci_high": hi})
        log(f"тест {v}: pAUC {pt['pauc']:.3f} ROC-AUC {pt['roc_auc']:.3f}")
    return pd.DataFrame(rows)


def paired_deltas(y, scores: dict, pairs, draws) -> pd.DataFrame:
    """Разность метрик (pAUC, ROC-AUC, PR-AUC) для пар (a, b) с 95 % интервалом по тем же бутстреп-выборкам."""
    y, out = np.asarray(y), []
    for a, b in pairs:
        if a == b:
            continue
        for m, f in PAIRED_METRICS.items():
            d = np.array([f(y[i], scores[a][i]) - f(y[i], scores[b][i]) for i in draws])
            out.append({"a": a, "b": b, "metric": m, "delta": f(y, scores[a]) - f(y, scores[b]),
                        "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5)})
    return pd.DataFrame(out)


def verdict(delta: float, ci_low: float) -> str:
    """Δ > 0 и интервал не содержит 0 — «подтверждено»; Δ > 0, но интервал содержит 0 — «возможно»; иначе «не подтверждено»."""
    return "подтверждено" if delta > 0 and ci_low > 0 else "возможно" if delta > 0 else "не подтверждено"


def cv_fold_table(y, fold, scores: dict) -> pd.DataFrame:
    """pAUC (среднее и std по фолдам) и ROC-AUC (среднее) для каждого варианта оценок, только CV-строки."""
    y, fold = np.asarray(y), np.asarray(fold)
    rows = {}
    for v, s in scores.items():
        s = np.asarray(s)
        pa = [pauc_above_tpr(y[fold == k], s[fold == k]) for k in range(int(fold.max()) + 1)]
        ra = [roc_auc_score(y[fold == k], s[fold == k]) for k in range(int(fold.max()) + 1)]
        rows[v] = {"pAUC": np.mean(pa), "std": np.std(pa, ddof=1), "ROC-AUC": np.mean(ra)}
    return pd.DataFrame(rows).T


def fold_pauc(y, fold, score) -> np.ndarray:
    """pAUC по каждому фолду (для парных сравнений вариантов по фолдам)."""
    y, fold, score = np.asarray(y), np.asarray(fold), np.asarray(score)
    return np.array([pauc_above_tpr(y[fold == k], score[fold == k]) for k in np.unique(fold)])
