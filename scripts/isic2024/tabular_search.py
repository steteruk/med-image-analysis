"""    nice -n 19 uv run python scripts/isic2024/tabular_search.py

Улучшение табличной модели (LightGBM) на CV обучающей части (80 %); тест НЕ используется.
  1) «работа с данными»: набор признаков (raw / rel / rel+extra) и доля negatives при обучении, остальное по умолчанию;
  2) «гиперпараметры»: случайный поиск на лучшем наборе данных, топ-5 перепроверяются на 3 других seed.
Выбор везде по средней по фолдам pAUC (главная метрика). Всё сохраняется в reports/isic2024/tabular/.
"""
import json
import time

import numpy as np
import pandas as pd

from yp_med_image_analysis.common.metrics import pauc_above_tpr, roc_auc_score
from yp_med_image_analysis.isic2024.cv import load_splits
from yp_med_image_analysis.isic2024.data import ID, REPORTS_DIR, TARGET, load_metadata
from yp_med_image_analysis.isic2024.tabular import cv_oof, lgbm_params, make_feature_set

OUT = REPORTS_DIR / "tabular"; OUT.mkdir(exist_ok=True)
df, sp = load_metadata(), load_splits()
assert (sp[ID].to_numpy() == df[ID].to_numpy()).all()
fold, y = sp.fold.to_numpy(), df[TARGET].to_numpy()
FEATS = {f: make_feature_set(df, f) for f in ("raw", "rel", "rel_extra")}


def score(X, params, neg_frac, seed=0):
    oof, _ = cv_oof(X, y, fold, params, neg_frac, seed)
    pa = [pauc_above_tpr(y[fold == k], oof[fold == k]) for k in range(5)]
    ra = [roc_auc_score(y[fold == k], oof[fold == k]) for k in range(5)]
    return {"pauc": np.mean(pa), "pauc_std": np.std(pa, ddof=1), "roc_auc": np.mean(ra)}


t0 = time.time()
rows = []
for f in FEATS:
    for nf in (0.03, 0.1, 0.3, 1.0):
        rows.append({"features": f, "neg_frac": nf} | score(FEATS[f], lgbm_params(n_jobs=2), nf))
        print(rows[-1], f"t={time.time()-t0:.0f}s", flush=True)
data = pd.DataFrame(rows); data.to_csv(OUT / "search_data.csv", index=False)
best = data.sort_values("pauc", ascending=False).iloc[0]
feats, nf = best.features, float(best.neg_frac)
print("лучшие данные:", feats, nf, flush=True)

rng = np.random.default_rng(123)
rows = []
for i in range(60):
    p = dict(n_estimators=int(rng.choice([100, 200, 400, 800])), learning_rate=float(np.exp(rng.uniform(np.log(0.01), np.log(0.1)))),
             num_leaves=int(rng.choice([7, 15, 31, 63])), min_child_samples=int(rng.choice([20, 50, 100, 200])),
             subsample=float(rng.uniform(0.6, 1.0)), colsample_bytree=float(rng.uniform(0.3, 0.9)),
             reg_lambda=float(np.exp(rng.uniform(np.log(0.1), np.log(30)))), reg_alpha=float(rng.choice([0, 0.1, 1.0])))
    rows.append({"i": i, "params": json.dumps(p)} | score(FEATS[feats], lgbm_params(n_jobs=2) | p, nf))
    print(i, round(rows[-1]["pauc"], 4), f"t={time.time()-t0:.0f}s", flush=True)
hyper = pd.DataFrame(rows).sort_values("pauc", ascending=False); hyper.to_csv(OUT / "search_hyper.csv", index=False)

top = hyper.head(5).copy()
re = []
for _, r in top.iterrows():
    p = json.loads(r.params)
    sc = [score(FEATS[feats], lgbm_params(seed=s, n_jobs=2) | p, nf, seed=s)["pauc"] for s in (1, 2, 3)]
    re.append(np.mean([r.pauc, *sc]))
top["pauc_4seeds"] = re; top.to_csv(OUT / "search_top5_reseed.csv", index=False)
win = top.sort_values("pauc_4seeds", ascending=False).iloc[0]
(OUT / "best_config.json").write_text(json.dumps({"features": feats, "neg_frac": nf, "params": json.loads(win.params),
                                                  "pauc_4seeds": win.pauc_4seeds}, indent=1))
print("победитель:", win.params, "pAUC по 4 seed:", round(win.pauc_4seeds, 4), f"всего {time.time()-t0:.0f} с")
