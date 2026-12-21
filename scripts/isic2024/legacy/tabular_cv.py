"""    nice -n 19 uv run python scripts/isic2024/tabular_cv.py --features raw|rel [--neg-frac 0.1 --tag _x --params '{"n_estimators":100}']

LightGBM по таблице на 5 CV-фолдах обучающей части (80 %). Тест НЕ используется.
Итог: oof_lgbm_<features><tag>.csv, metrics_lgbm_<features><tag>.csv (метрики по фолдам, единый порог лучшего F1 по OOF).
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from yp_med_image_analysis.common.metrics import best_f1_threshold, report
from yp_med_image_analysis.isic2024.cv import load_splits
from yp_med_image_analysis.isic2024.data import ID, REPORTS_DIR, TARGET, load_metadata
from yp_med_image_analysis.isic2024.tabular import cv_oof, lgbm_params, make_features

ap = argparse.ArgumentParser()
ap.add_argument("--features", choices=["raw", "rel"], default="raw")
ap.add_argument("--neg-frac", type=float, default=0.1)
ap.add_argument("--n-jobs", type=int, default=2)
ap.add_argument("--params", default="{}", help="JSON с переопределениями параметров LightGBM")
ap.add_argument("--tag", default="")
a = ap.parse_args()

df, sp = load_metadata(), load_splits()
assert (sp[ID].to_numpy() == df[ID].to_numpy()).all()
fold, y = sp.fold.to_numpy(), df[TARGET].to_numpy()
X = make_features(df, relative=a.features == "rel")
params = lgbm_params(n_jobs=a.n_jobs) | json.loads(a.params)
t0 = time.time()
score, _ = cv_oof(X, y, fold, params, a.neg_frac)
print(f"признаков {X.shape[1]}, 5 фолдов за {time.time()-t0:.0f} с", flush=True)
cv = fold != -1
oof = pd.DataFrame({"isic_id": df[ID][cv].to_numpy(), "fold": fold[cv], "score": score[cv], "target": y[cv]})
name = f"lgbm_{a.features}{a.tag}"
oof.to_csv(REPORTS_DIR / f"oof_{name}.csv", index=False)
thr = best_f1_threshold(oof.target, oof.score)
parts = [oof[oof.fold == k] for k in range(5)]
res = pd.DataFrame([report(p.target, p.score, thr) | {"fold": k} for k, p in enumerate(parts)]).set_index("fold")
res.to_csv(REPORTS_DIR / f"metrics_{name}.csv")
print(res.round(3)); print("mean:\n", res.mean().round(3), "\nstd:\n", res.std().round(3))
