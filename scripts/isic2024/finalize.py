"""Финал эксперимента: выбор лучшей таблицы и лучшей картинки, объединение, итог на тесте.

    uv run python scripts/isic2024/finalize.py --stage select   # ТОЛЬКО CV: выбор по правилам из isic2024/select.py
    uv run python scripts/isic2024/predict_test.py --run <имя>  # для каждого имени из selection.json["test_runs"]
    uv run python scripts/isic2024/finalize.py --stage test     # тест открывается один раз, журнал test_access.log

Эксперимент задаётся переменной ISIC_EXPERIMENT (по умолчанию exp2_seed7). Результаты — в reports/isic2024/<эксперимент>/:
selection.json, oof_lgbm_*, metrics_lgbm_*, oof_fuse, metrics_fuse_*, test_scores, test_metrics, boot_test_deltas.
Логика — в isic2024/{tabular,fusion,evaluate,select}.py.
"""
import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

from yp_med_image_analysis.common.metrics import best_f1_threshold
from yp_med_image_analysis.isic2024.cv import load_splits
from yp_med_image_analysis.isic2024.data import GROUP, ID, REPORTS_DIR as R, TARGET, load_metadata
from yp_med_image_analysis.isic2024.evaluate import fold_metrics, metrics_with_ci, paired_deltas, patient_bootstrap
from yp_med_image_analysis.isic2024.fusion import blend_cv, blend_test
from yp_med_image_analysis.isic2024.select import STACK_MARGIN, cv_table, select_max_pauc
from yp_med_image_analysis.isic2024.tabular import make_feature_set, seed_scores, tabular_candidates

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["select", "test"], required=True)
ap.add_argument("--seeds", type=int, default=4)
ap.add_argument("--boot", type=int, default=400)
a = ap.parse_args()
log = lambda s: print(s, flush=True)

df, sp = load_metadata(), load_splits()
assert (sp[ID].to_numpy() == df[ID].to_numpy()).all()
fold, y, pat, ids = sp.fold.to_numpy(), df[TARGET].to_numpy(), df[GROUP].to_numpy(), df[ID].to_numpy()
cv, te = np.flatnonzero(fold != -1), np.flatnonzero(fold == -1)
IMG_MODELS = ["resnet50", "effnetv2s", "swin_t"]
IMG_RUNS = {m: [f"{m}_224", f"{m}_224_aug", f"{m}_224_lr05"] for m in IMG_MODELS}
TAB = tabular_candidates(R / "tabular")
_X = {}


def tab_scores(cand, with_test, extra=None):
    """OOF (среднее по seed) и тест таблицы; cand — имя кандидата или кортеж (признаки, доля negatives, параметры). extra — оценка сети."""
    f, nf, p = TAB[cand] if isinstance(cand, str) else cand
    X = _X.setdefault(f, make_feature_set(df, f))
    if extra is not None:
        X = X.assign(img=extra)
    return seed_scores(X, y, fold, p, nf, a.seeds, test_idx=te if with_test else None)


def img_oof(run):
    return pd.read_csv(R / f"oof_{run}.csv").set_index(ID).score.reindex(ids).to_numpy().copy()  # NaN на тесте


oof_fuse_cols = lambda: pd.read_csv(R / "oof_fuse.csv")
sel = {}
if a.stage == "select":
    # ---- картинки ----------------------------------------------------------------------------------------
    all_runs = [r for m in IMG_MODELS for r in IMG_RUNS[m]]
    sel["image_cv"] = cv_table(all_runs).round(4).to_dict("index")
    sel["image_best_per_model"] = {m: select_max_pauc(IMG_RUNS[m]) for m in IMG_MODELS}
    sel["image_best"] = select_max_pauc(all_runs)
    log(f"картинки: лучший вариант по моделям {sel['image_best_per_model']}; лучшая вообще: {sel['image_best']}")
    # ---- таблица -----------------------------------------------------------------------------------------
    for name in TAB:
        oof, _ = tab_scores(name, False)
        pd.DataFrame({ID: ids[cv], "fold": fold[cv], "score": oof[cv], "target": y[cv]}).to_csv(R / f"oof_{name}.csv", index=False)
        m, _ = fold_metrics(y, fold, oof)
        m.to_csv(R / f"metrics_{name}.csv")
        log(f"{name}: pAUC {m.pauc.mean():.4f}")
    sel["tab_cv"] = cv_table(list(TAB)).round(4).to_dict("index")
    sel["tab_best"] = select_max_pauc(list(TAB))
    # ---- объединение (CV) --------------------------------------------------------------------------------
    img = img_oof(sel["image_best"])
    tab_o = pd.read_csv(R / f"oof_{sel['tab_best']}.csv").set_index(ID).score.reindex(ids).to_numpy()
    blend = np.full(len(y), np.nan); blend[cv] = blend_cv(tab_o[cv], img[cv], fold[cv])
    stack, _ = tab_scores(sel["tab_best"], False, extra=img)
    S = {"img": img, "tab": tab_o, "blend": blend, "stack": stack}
    pd.DataFrame({ID: ids[cv], "fold": fold[cv], "target": y[cv], **{k: v[cv] for k, v in S.items()}}).to_csv(R / "oof_fuse.csv", index=False)
    for k, v in S.items():
        fold_metrics(y, fold, v)[0].to_csv(R / f"metrics_fuse_{k}.csv")
    fc = cv_table([f"fuse_{k}" for k in S])
    sel["fusion_cv"] = fc.round(4).to_dict("index")
    gain = fc.loc["fuse_stack", "pauc_mean"] - fc.loc["fuse_blend", "pauc_mean"]
    sel["fusion_best"] = "stack" if gain > STACK_MARGIN else "blend"
    log(f"таблица: {sel['tab_best']}; объединение: {sel['fusion_best']} (stack − blend = {gain:+.4f} pAUC)")
    sel["test_runs"] = sorted({r for m in IMG_MODELS for r in (IMG_RUNS[m][0], sel["image_best_per_model"][m])} | {sel["image_best"]})
    sel["selected_at"] = dt.datetime.now().isoformat(timespec="seconds")
    (R / "selection.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1))
    log("тест нужен для запусков predict_test.py: " + " ".join(sel["test_runs"]))

else:
    sel = json.loads((R / "selection.json").read_text())
    with open(R / "test_access.log", "a") as fh:
        fh.write(f"{dt.datetime.now().isoformat(timespec='seconds')} finalize --stage test (выбор от {sel['selected_at']})\n")
    T, THR = {}, {}  # оценки теста и пороги F1 (по CV OOF)
    for run in sel["test_runs"]:
        T[run] = pd.read_csv(R / f"test_{run}.csv").set_index(ID).score.reindex(ids[te]).to_numpy()
        THR[run] = best_f1_threshold(y[cv], img_oof(run)[cv])
    for name in ("lgbm_base", sel["tab_best"]):
        if name not in T:
            oof, T[name] = tab_scores(name, True)
            THR[name] = best_f1_threshold(y[cv], oof[cv])
    img_best, tab_best = sel["image_best"], sel["tab_best"]
    img_full = img_oof(img_best); img_full[te] = T[img_best]
    T["blend"] = blend_test(T[tab_best], T[img_best])
    _, T["stack"] = tab_scores(tab_best, True, extra=img_full)
    of = oof_fuse_cols()
    THR["blend"], THR["stack"] = best_f1_threshold(y[cv], of["blend"]), best_f1_threshold(y[cv], of["stack"])
    pd.DataFrame({ID: ids[te], "target": y[te], **T}).to_csv(R / "test_scores.csv", index=False)

    draws = patient_bootstrap(pat[te], y[te], a.boot)
    metrics_with_ci(y[te], T, THR, draws, log).to_csv(R / "test_metrics.csv", index=False)
    pairs = [(sel["image_best_per_model"][m], IMG_RUNS[m][0]) for m in IMG_MODELS] + [(tab_best, "lgbm_base"), ("blend", tab_best),
             ("stack", tab_best), ("blend", img_best), ("stack", img_best), ("stack", "blend")]
    paired_deltas(y[te], T, pairs, draws).to_csv(R / "boot_test_deltas.csv", index=False)
    log("готово")
