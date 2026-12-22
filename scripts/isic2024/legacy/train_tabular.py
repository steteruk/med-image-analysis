"""    uv run python scripts/isic2024/train_tabular.py --features raw|rel

LightGBM по таблице: 5 fold-моделей на обучающей части (80 %), каждая предсказывает свой фолд и общий тест (20 %).
Итог: oof_lgbm_<вариант>.csv, test_lgbm_<вариант>.csv (среднее вероятностей 5 моделей), metrics_lgbm_<вариант>.csv.
"""
import argparse

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from yp_med_image_analysis.common.metrics import best_f1_threshold, report
from yp_med_image_analysis.isic2024.cv import load_splits
from yp_med_image_analysis.isic2024.data import ID, REPORTS_DIR, TARGET, load_metadata
from yp_med_image_analysis.isic2024.tabular import lgbm_params, make_features, sample_train

ap = argparse.ArgumentParser()
ap.add_argument("--features", choices=["raw", "rel"], required=True)
ap.add_argument("--neg-frac", type=float, default=0.1)
ap.add_argument("--n-jobs", type=int, default=3)
a = ap.parse_args()

df = load_metadata()
sp = load_splits()
assert (sp[ID].to_numpy() == df[ID].to_numpy()).all()
fold = sp.fold.to_numpy()
y = df[TARGET].to_numpy()
X = make_features(df, relative=a.features == "rel")
print(f"признаков: {X.shape[1]}", flush=True)
rng = np.random.default_rng(0)
te = np.flatnonzero(fold == -1)
parts, tests = [], []
for k in range(5):
    tr = sample_train(np.flatnonzero((fold != k) & (fold != -1)), y, a.neg_frac, rng)
    va = np.flatnonzero(fold == k)
    m = LGBMClassifier(**lgbm_params(n_jobs=a.n_jobs)).fit(X.iloc[tr], y[tr])
    s = m.predict_proba(X.iloc[va])[:, 1]
    tests.append(m.predict_proba(X.iloc[te])[:, 1])
    parts.append(pd.DataFrame({"isic_id": df[ID].iloc[va].to_numpy(), "fold": k, "score": s, "target": y[va]}))
    print(f"fold {k}: " + " ".join(f"{n}={v:.3f}" for n, v in report(y[va], s).items()), flush=True)
oof = pd.concat(parts)
name = f"lgbm_{a.features}"
oof.to_csv(REPORTS_DIR / f"oof_{name}.csv", index=False)
pd.DataFrame({"isic_id": df[ID].iloc[te].to_numpy(), "score": np.mean(tests, axis=0), "target": y[te]}).to_csv(
    REPORTS_DIR / f"test_{name}.csv", index=False)
thr = best_f1_threshold(oof.target, oof.score)
res = pd.DataFrame([report(p.target, p.score, thr) | {"fold": int(p.fold.iloc[0])} for p in parts]).set_index("fold")
print(res.round(3)); print("mean:\n", res.mean().round(3), "\nstd:\n", res.std().round(3))
res.to_csv(REPORTS_DIR / f"metrics_{name}.csv")
