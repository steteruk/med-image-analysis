"""Проверка «обученное объединение лучше blend?» на другом сплите (по умолчанию exp3_seed11).

    ISIC_EXPERIMENT=exp3_seed11 uv run python scripts/isic2024/confirm_stack.py --stage cv|test

ПРАВИЛА ЗАФИКСИРОВАНЫ ДО РЕЗУЛЬТАТОВ (2026-12-09):
- Никакого выбора конфигураций: картинка = --img (по умолчанию Swin-T с lr/2), таблица = конфиг лучшего прогона эксперимента
  --config-from (по умолчанию exp2_seed7, tabular/best_config.json), все параметры прежние.
- Кандидаты объединения: blend (ранги 0.5/0.5), stack-LGBM (таблица + оценка сети), stack-LR (логистическая регрессия на 2 входах).
- Вердикт по каждому stack относительно blend по Δ pAUC на тесте (бутстреп по пациентам, 95 % ДИ):
  «подтверждено» — Δ > 0 и ДИ не содержит 0; «возможно» — Δ > 0, но ДИ содержит 0; «не подтверждено» — Δ <= 0.
- Вариант B (строгий вложенный stack, ~3 ч GPU) нужен, только если подтверждён stack-LGBM, но не stack-LR.
"""
import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

from yp_med_image_analysis.common.metrics import best_f1_threshold
from yp_med_image_analysis.isic2024.cv import load_splits
from yp_med_image_analysis.isic2024.data import GROUP, ID, REPORTS_DIR as R, REPORTS_STUDY, TARGET, load_metadata
from yp_med_image_analysis.isic2024.evaluate import cv_fold_table, fold_pauc, metrics_with_ci, paired_deltas, patient_bootstrap, verdict
from yp_med_image_analysis.isic2024.fusion import blend_cv, blend_test, lr_stack
from yp_med_image_analysis.isic2024.tabular import make_feature_set, seed_scores

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["cv", "test"], required=True)
ap.add_argument("--img", default="swin_t_224_lr05")
ap.add_argument("--config-from", default="exp2_seed7")
ap.add_argument("--boot", type=int, default=400)
a = ap.parse_args()
log = lambda s: print(s, flush=True)

best = json.loads((REPORTS_STUDY / a.config_from / "tabular" / "best_config.json").read_text())
df, sp = load_metadata(), load_splits()
assert (sp[ID].to_numpy() == df[ID].to_numpy()).all()
fold, y, pat, ids = sp.fold.to_numpy(), df[TARGET].to_numpy(), df[GROUP].to_numpy(), df[ID].to_numpy()
cv, te = np.flatnonzero(fold != -1), np.flatnonzero(fold == -1)
test = a.stage == "test"
X = make_feature_set(df, best["features"])
scores = lambda Xs: seed_scores(Xs, y, fold, best["params"], best["neg_frac"], test_idx=te if test else None)

img_oof = pd.read_csv(R / f"oof_{a.img}.csv").set_index(ID).score.reindex(ids).to_numpy()
img_te = pd.read_csv(R / f"test_{a.img}.csv").set_index(ID).score.reindex(ids[te]).to_numpy() if test else None
img_full = img_oof.copy()
if test:
    img_full[te] = img_te
tab_oof, tab_te = scores(X)
stk_oof, stk_te = scores(X.assign(img=img_full))
lr_cv, W, lr_te = lr_stack(tab_oof[cv], img_oof[cv], y[cv], fold[cv], tab_te, img_te)
S = {"img": img_oof, "tab": tab_oof, "blend": np.full(len(y), np.nan), "stack_lgbm": stk_oof, "stack_lr": np.full(len(y), np.nan)}
S["blend"][cv] = blend_cv(tab_oof[cv], img_oof[cv], fold[cv]); S["stack_lr"][cv] = lr_cv

cvt = cv_fold_table(y[cv], fold[cv], {v: s[cv] for v, s in S.items()})
log("CV, среднее по 5 фолдам:\n" + cvt.round(4).to_string())
log("веса stack-LR (z): таблица %.2f, сеть %.2f" % tuple(W.mean(0)))
for v in ("stack_lgbm", "stack_lr"):
    d = fold_pauc(y[cv], fold[cv], S[v][cv]) - fold_pauc(y[cv], fold[cv], S["blend"][cv])
    log(f"{v} − blend по фолдам: {d.round(4)}, среднее {d.mean():+.4f}, выше в {(d > 0).sum()} из 5")
cvt.to_csv(R / "confirm_cv.csv")
for v in S:
    pd.DataFrame({ID: ids[cv], "fold": fold[cv], "target": y[cv], "score": S[v][cv]}).to_csv(R / f"confirm_oof_{v}.csv", index=False)

if test:
    with open(R / "test_access.log", "a") as fh:
        fh.write(f"{dt.datetime.now().isoformat(timespec='seconds')} confirm_stack --stage test\n")
    T = {"img": img_te, "tab": tab_te, "blend": blend_test(tab_te, img_te), "stack_lgbm": stk_te, "stack_lr": lr_te}
    THR = {v: best_f1_threshold(y[cv], S[v][cv]) for v in T}
    draws = patient_bootstrap(pat[te], y[te], a.boot)
    metrics_with_ci(y[te], T, THR, draws, log).to_csv(R / "confirm_test_metrics.csv", index=False)
    pairs = [("stack_lr", "blend"), ("stack_lgbm", "blend"), ("stack_lr", "stack_lgbm"), ("blend", "tab"), ("stack_lr", "tab"),
             ("stack_lgbm", "tab"), ("blend", "img")]
    D = paired_deltas(y[te], T, pairs, draws); D.to_csv(R / "confirm_test_deltas.csv", index=False)
    for v in ("stack_lr", "stack_lgbm"):
        r = D[(D.a == v) & (D.b == "blend") & (D.metric == "pauc")].iloc[0]
        log(f"ВЕРДИКТ {v} − blend: Δ pAUC {r.delta:+.4f} [{r.ci_low:+.4f}; {r.ci_high:+.4f}] → {verdict(r.delta, r.ci_low)}")
    log("готово")
