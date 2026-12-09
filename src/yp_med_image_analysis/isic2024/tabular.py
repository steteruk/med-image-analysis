"""Табличные бейзлайны ISIC 2024 (LightGBM): чистые признаки + признаки «относительно других родинок пациента»."""
import numpy as np
import pandas as pd

from .data import GROUP, TARGET, feature_columns

CATEGORICAL = ["sex", "anatom_site_general", "tbp_tile_type", "tbp_lv_location", "tbp_lv_location_simple"]
# Признаки, для которых считаем отклонение от остальных родинок пациента (идея из EDA).
REL_COLS = ["clin_size_long_diam_mm", "tbp_lv_areaMM2", "tbp_lv_minorAxisMM", "tbp_lv_norm_border",
            "tbp_lv_norm_color", "tbp_lv_color_std_mean", "tbp_lv_deltaLBnorm", "tbp_lv_symm_2axis",
            "tbp_lv_eccentricity", "tbp_lv_nevi_confidence", "tbp_lv_L", "tbp_lv_A", "tbp_lv_B", "tbp_lv_H"]


RANK_COLS = ["clin_size_long_diam_mm", "tbp_lv_norm_color", "tbp_lv_deltaLBnorm", "tbp_lv_nevi_confidence"]


def make_features(df: pd.DataFrame, relative: bool, extra: bool = False) -> pd.DataFrame:
    X = df[feature_columns(df)].copy()
    X = X.drop(columns=[GROUP])  # patient_id как признак не берём: в тесте другие пациенты
    for c in CATEGORICAL:
        if c in X:
            X[c] = X[c].astype("category")
    if relative:
        g = df.groupby(GROUP)
        for c in REL_COLS:
            # z-score внутри пациента; статистики считаем по всем снимкам пациента (target не используется)
            X[f"{c}_pz"] = (df[c] - g[c].transform("mean")) / g[c].transform("std").replace(0, np.nan)
    if extra:  # ещё признаки «среди родинок пациента»: сколько у него снимков и ранг по ключевым характеристикам
        g = df.groupby(GROUP)
        X["patient_n_lesions"] = g[GROUP].transform("size")
        for c in RANK_COLS:
            X[f"{c}_prank"] = g[c].rank(pct=True)
    return X


def lgbm_params(seed: int = 0, n_jobs: int = 3) -> dict:
    return dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, random_state=seed, n_jobs=n_jobs,
                verbose=-1)


def sample_train(idx: np.ndarray, y: np.ndarray, neg_frac: float, rng) -> np.ndarray:
    """Все positives + доля negatives (андерсэмплинг). Валидация всегда на полном фолде."""
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    return np.concatenate([pos, rng.choice(neg, int(len(neg) * neg_frac), replace=False)])


def cv_oof(X: pd.DataFrame, y: np.ndarray, fold: np.ndarray, params: dict, neg_frac: float = 0.1, seed: int = 0):
    """Оценки LightGBM по CV-фолдам обучающей части (тест, fold == -1, не используется). Возвращает массив OOF-оценок
    длины len(y) (на тесте NaN) и список обученных fold-моделей."""
    from lightgbm import LGBMClassifier

    rng = np.random.default_rng(seed)
    oof = np.full(len(y), np.nan)
    models = []
    for k in range(int(fold.max()) + 1):
        tr = sample_train(np.flatnonzero((fold != k) & (fold != -1)), y, neg_frac, rng)
        va = np.flatnonzero(fold == k)
        m = LGBMClassifier(**params).fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        models.append(m)
    return oof, models


def make_feature_set(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Именованные наборы признаков: raw (39 исходных), rel (+ z-score внутри пациента), rel_extra (+ число родинок и ранги)."""
    return make_features(df, relative=name != "raw", extra=name == "rel_extra")


def tabular_candidates(tab_dir) -> dict[str, tuple[str, float, dict]]:
    """Кандидаты таблицы из результатов tabular_search.py: имя -> (набор признаков, доля negatives, параметры LightGBM).
    base — по умолчанию; data — лучший набор данных из поиска; tuned — победитель поиска гиперпараметров."""
    import json
    from pathlib import Path

    tab_dir = Path(tab_dir)
    best = json.loads((tab_dir / "best_config.json").read_text())
    data = pd.read_csv(tab_dir / "search_data.csv").sort_values("pauc", ascending=False).iloc[0]
    return {"lgbm_base": ("raw", 0.1, {}), "lgbm_data": (data.features, float(data.neg_frac), {}),
            "lgbm_tuned": (best["features"], best["neg_frac"], best["params"])}


def seed_scores(X: pd.DataFrame, y: np.ndarray, fold: np.ndarray, params: dict, neg_frac: float, seeds: int = 4,
                n_jobs: int = 6, test_idx: np.ndarray | None = None):
    """OOF-оценки (среднее по seed; на тесте NaN) и, если заданы test_idx, оценки теста (среднее по fold-моделям и seed)."""
    oof = np.zeros(len(y))
    tst = None if test_idx is None else np.zeros(len(test_idx))
    for s in range(seeds):
        o, models = cv_oof(X, y, fold, lgbm_params(seed=s, n_jobs=n_jobs) | params, neg_frac, seed=s)
        oof += o / seeds
        if test_idx is not None:
            tst += np.mean([m.predict_proba(X.iloc[test_idx])[:, 1] for m in models], axis=0) / seeds
    return oof, tst
