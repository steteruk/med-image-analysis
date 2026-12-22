"""Аудит табличной модели (LightGBM, чистые признаки): утечки, переобучение, на чём держится качество.

    uv run python scripts/isic2024/audit_tabular.py

Все проверки на CV-строках (80 %), кроме раздела K (диагностика теста — после финальной оценки, выбор моделей не меняет).
Результаты: reports/isic2024/audit/*.csv и вывод в консоль.
"""
import json
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from yp_med_image_analysis.common.cv import HOLDOUT
from yp_med_image_analysis.common.metrics import pauc_above_tpr
from yp_med_image_analysis.isic2024.cv import check_no_leak, load_splits
from yp_med_image_analysis.isic2024.data import GROUP, ID, RAW_DIR, REPORTS_DIR, TARGET, load_metadata
from yp_med_image_analysis.isic2024.tabular import lgbm_params, make_features, sample_train

OUT = REPORTS_DIR / "audit"; OUT.mkdir(exist_ok=True)
NJ = 6
t0 = time.time()
def log(s=""): print(s, flush=True)

df = load_metadata(); sp = load_splits()
assert (sp[ID].to_numpy() == df[ID].to_numpy()).all()
fold, y, pat = sp.fold.to_numpy(), df[TARGET].to_numpy(), df[GROUP].to_numpy()
X = make_features(df, relative=False)
cv_idx = np.flatnonzero(fold != HOLDOUT); te_idx = np.flatnonzero(fold == HOLDOUT)
src = (df.attribution.fillna("?").str.split(",").str[0].str.replace("Department of Dermatology", "Hospital Clínic")
       .str.replace("Memorial Sloan Kettering Cancer Center", "MSKCC").str.replace("University Hospital of Basel", "Basel").str.slice(0, 24)).to_numpy()

def fit(cols, tr, seed=0, neg_frac=0.1, n_est=None, y_tr=None):
    rng = np.random.default_rng(seed)
    tr = sample_train(tr, y, neg_frac, rng) if neg_frac < 1 else tr
    p = lgbm_params(seed, NJ)
    if n_est: p["n_estimators"] = n_est
    return LGBMClassifier(**p).fit(X.iloc[tr][cols], (y if y_tr is None else y_tr)[tr]), tr

auc = lambda yy, s: roc_auc_score(yy, s)
tr_of = lambda k: np.flatnonzero((fold != k) & (fold != HOLDOUT))
va_of = lambda k: np.flatnonzero(fold == k)
ALL = list(X.columns)

# ---------- A. признаки и доступность в тесте соревнования -----------------------------------------
tcols = pd.read_csv(RAW_DIR / "test-metadata.csv").columns
log("A. Признаков: %d; отсутствуют в test-metadata.csv соревнования: %s" % (len(ALL), [c for c in ALL if c not in tcols]))

# ---------- B. структурные проверки утечки ---------------------------------------------------------
check_no_leak(df, pd.Series(fold, index=df.index))
p_cv, p_te = set(pat[cv_idx]), set(pat[te_idx])
h = pd.util.hash_pandas_object(df[ALL].assign(sex=df.sex.astype(str)), index=False)
g = pd.DataFrame({"h": h.to_numpy(), "fold": fold, "t": y}).groupby("h").agg(n=("t", "size"), nf=("fold", "nunique"), tmax=("t", "max"), tmin=("t", "min"))
log(f"B. пациентов в тесте и в CV одновременно: {len(p_cv & p_te)}; пациентов в нескольких фолдах: 0 (проверено)")
log(f"   строк с полностью совпадающим вектором признаков (дубликаты): {int((g.n[g.n > 1]).sum())}; из них в разных фолдах: {int(g.n[(g.n > 1) & (g.nf > 1)].sum())}")
lid = df.lesion_id.notna(); log(f"   lesion_id встречается в нескольких фолдах: {int((pd.DataFrame({'l': df.lesion_id[lid], 'f': fold[lid]}).groupby('l').f.nunique() > 1).sum())} из {df.lesion_id[lid].nunique()}")

# ---------- C. разрыв обучение / валидация ---------------------------------------------------------
rows = []
for k in range(5):
    m, trs = fit(ALL, tr_of(k)); full_tr = tr_of(k); va = va_of(k)
    rows.append({"fold": k, "AUC на обучающей выборке (подвыборка)": auc(y[trs], m.predict_proba(X.iloc[trs])[:, 1]),
                 "AUC на всех строках обучающих фолдов": auc(y[full_tr], m.predict_proba(X.iloc[full_tr])[:, 1]),
                 "AUC на валидации (новые пациенты)": auc(y[va], m.predict_proba(X.iloc[va])[:, 1]),
                 "pAUC на обучающих фолдах": pauc_above_tpr(y[full_tr], m.predict_proba(X.iloc[full_tr])[:, 1]),
                 "pAUC на валидации": pauc_above_tpr(y[va], m.predict_proba(X.iloc[va])[:, 1])})
C = pd.DataFrame(rows).set_index("fold"); C.to_csv(OUT / "C_train_vs_val.csv"); log("\nC. Обучение vs валидация (среднее по фолдам):\n" + C.mean().round(3).to_string())

# ---------- D. кривые: число деревьев и объём данных -----------------------------------------------
ks = [25, 50, 100, 200, 400, 800, 1200]; D1 = {k_: [] for k_ in ks}
for k in range(5):
    m, trs = fit(ALL, tr_of(k), n_est=1200); va = va_of(k)
    for it in ks:
        D1[it].append((auc(y[trs], m.predict_proba(X.iloc[trs], num_iteration=it)[:, 1]), auc(y[va], m.predict_proba(X.iloc[va], num_iteration=it)[:, 1]),
                       pauc_above_tpr(y[va], m.predict_proba(X.iloc[va], num_iteration=it)[:, 1])))
D1 = pd.DataFrame({it: np.mean(v, axis=0) for it, v in D1.items()}, index=["AUC обучение", "AUC валидация", "pAUC валидация"]).T.rename_axis("деревьев")
D1.to_csv(OUT / "D1_trees.csv"); log("\nD1. Число деревьев (в основном эксперименте 400):\n" + D1.round(3).to_string())
rows = []
for nf in [0.02, 0.05, 0.1, 0.3, 0.6]:
    r = []
    for k in range(5):
        m, trs = fit(ALL, tr_of(k), neg_frac=nf); va = va_of(k); s = m.predict_proba(X.iloc[va])[:, 1]; r.append((auc(y[va], s), pauc_above_tpr(y[va], s)))
    rows.append({"доля benign в обучении": nf, "AUC валидации": np.mean([a for a, _ in r]), "pAUC валидации": np.mean([b for _, b in r])})
D2 = pd.DataFrame(rows).set_index("доля benign в обучении"); D2.to_csv(OUT / "D2_negfrac.csv"); log("\nD2. Объём данных (доля benign из обучающих фолдов):\n" + D2.round(3).to_string())

# ---------- E. перемешанные метки (4 повтора) ------------------------------------------------------
rng = np.random.default_rng(0); allr = []
for rep in range(4):
    r = []
    for k in range(5):
        trf = tr_of(k); yp = y.copy(); yp[trf] = rng.permutation(y[trf])
        m, _ = fit(ALL, trf, seed=rep, y_tr=yp); va = va_of(k); r.append(auc(y[va], m.predict_proba(X.iloc[va])[:, 1]))
    allr.append(r)
allr = np.array(allr)
log(f"\nE. AUC на валидации при ПЕРЕМЕШАННЫХ метках обучения, 4 повтора × 5 фолдов = 20 значений:")
log(f"   среднее {allr.mean():.3f}, std одиночного значения {allr.std():.3f}, min {allr.min():.3f}, max {allr.max():.3f}; среднее по 5 фолдам в каждом повторе: {np.round(allr.mean(axis=1), 3).tolist()}")
np.savetxt(OUT / "E_permuted_labels_auc.csv", allr, delimiter=",")

# ---------- F. важность признаков ------------------------------------------------------------------
gain = np.zeros(len(ALL)); perm = np.zeros(len(ALL)); rng = np.random.default_rng(1)
for k in range(5):
    m, _ = fit(ALL, tr_of(k)); gain += m.booster_.feature_importance("gain") / m.booster_.feature_importance("gain").sum() / 5
    va = va_of(k); Xv = X.iloc[va].copy(); base = auc(y[va], m.predict_proba(Xv)[:, 1])
    for j, c in enumerate(ALL):
        keep = Xv[c].copy(); Xv[c] = pd.Series(rng.permutation(keep.to_numpy()), index=keep.index).astype(keep.dtype); perm[j] += (base - auc(y[va], m.predict_proba(Xv)[:, 1])) / 5; Xv[c] = keep
F = pd.DataFrame({"доля gain": gain, "падение AUC при перемешивании": perm}, index=ALL).sort_values("доля gain", ascending=False); F.to_csv(OUT / "F_importance.csv")
log("\nF. Важность признаков (топ-12):\n" + F.head(12).round(4).to_string())

# ---------- G. абляции по группам признаков --------------------------------------------------------
G = {"контекст (возраст, пол, зона тела)": ["age_approx", "sex", "anatom_site_general", "tbp_lv_location", "tbp_lv_location_simple"],
     "координаты на теле (x, y, z)": ["tbp_lv_x", "tbp_lv_y", "tbp_lv_z"],
     "тип снимка (tbp_tile_type, прокси источника)": ["tbp_tile_type"],
     "размер в мм": ["clin_size_long_diam_mm", "tbp_lv_areaMM2", "tbp_lv_perimeterMM", "tbp_lv_minorAxisMM", "tbp_lv_area_perim_ratio"],
     "цвет внутри": ["tbp_lv_A", "tbp_lv_B", "tbp_lv_C", "tbp_lv_H", "tbp_lv_L", "tbp_lv_color_std_mean", "tbp_lv_stdL", "tbp_lv_norm_color", "tbp_lv_radial_color_std_max"],
     "контраст с окружением": ["tbp_lv_Aext", "tbp_lv_Bext", "tbp_lv_Cext", "tbp_lv_Hext", "tbp_lv_Lext", "tbp_lv_deltaA", "tbp_lv_deltaB", "tbp_lv_deltaL", "tbp_lv_deltaLB", "tbp_lv_deltaLBnorm", "tbp_lv_stdLExt"],
     "форма и граница": ["tbp_lv_eccentricity", "tbp_lv_norm_border", "tbp_lv_symm_2axis", "tbp_lv_symm_2axis_angle"],
     "оценка нейросети Canfield (nevi_confidence)": ["tbp_lv_nevi_confidence"]}
assert sorted(sum(G.values(), [])) == sorted(ALL)
def cv_score(cols):
    r = []
    for k in range(5):
        m, _ = fit(cols, tr_of(k)); va = va_of(k); s = m.predict_proba(X.iloc[va][cols])[:, 1]; r.append((auc(y[va], s), pauc_above_tpr(y[va], s)))
    r = np.array(r); return r[:, 0].mean(), r[:, 0].std(), r[:, 1].mean(), r[:, 1].std()
rows = [{"вариант": "все 39 признаков", **dict(zip(["AUC", "AUC std", "pAUC", "pAUC std"], cv_score(ALL)))}]
for name, cols in G.items():
    rows.append({"вариант": f"БЕЗ: {name}", **dict(zip(["AUC", "AUC std", "pAUC", "pAUC std"], cv_score([c for c in ALL if c not in cols])))})
for name, cols in G.items():
    rows.append({"вариант": f"ТОЛЬКО: {name}", **dict(zip(["AUC", "AUC std", "pAUC", "pAUC std"], cv_score(cols)))})
Gd = pd.DataFrame(rows).set_index("вариант"); Gd.to_csv(OUT / "G_ablation.csv"); log("\nG. Абляции (CV, среднее по фолдам):\n" + Gd.round(3).to_string())

# ---------- H. обобщение на клинику, не виденную при обучении --------------------------------------
oof = pd.read_csv(REPORTS_DIR / "oof_lgbm_raw.csv").set_index(ID)
rows = []
for s_ in pd.Series(src[cv_idx]).value_counts().index:
    te_s = cv_idx[src[cv_idx] == s_]; tr_s = cv_idx[src[cv_idx] != s_]
    if y[te_s].sum() < 10: continue
    res = {"клиника": s_, "malignant": int(y[te_s].sum()), "строк": len(te_s)}
    for name, cols in [("все признаки", ALL), ("без tile_type и x,y,z", [c for c in ALL if c not in ("tbp_tile_type", "tbp_lv_x", "tbp_lv_y", "tbp_lv_z")])]:
        m, _ = fit(cols, tr_s); sc = m.predict_proba(X.iloc[te_s][cols])[:, 1]; res[f"AUC: клиника НЕ в обучении, {name}"] = auc(y[te_s], sc)
    res["AUC: обычный CV (клиника в обучении другими пациентами)"] = auc(y[te_s], oof.loc[df[ID].iloc[te_s], "score"].to_numpy())
    rows.append(res)
H = pd.DataFrame(rows).set_index("клиника"); H.to_csv(OUT / "H_leave_source_out.csv"); log("\nH. Leave-one-clinic-out:\n" + H.round(3).to_string())

# ---------- I. внутри пациента vs между пациентами -------------------------------------------------
o = oof.join(df.set_index(ID)[[GROUP]]); o["p_mean"] = o.groupby(GROUP).score.transform("mean")
conc = tot = 0.0
for _, d in o.groupby(GROUP):
    pos, neg = d.score[d.target == 1].to_numpy(), d.score[d.target == 0].to_numpy()
    if len(pos) and len(neg):
        diff = pos[:, None] - neg[None, :]; conc += (diff > 0).sum() + 0.5 * (diff == 0).sum(); tot += diff.size
both = o.groupby(GROUP).target.agg(lambda t: (t == 1).any() and (t == 0).any()).sum()
log(f"\nI. AUC по всем строкам: {auc(o.target, o.score):.3f}")
log(f"   AUC только внутри пациента (пары «злокач.–доброкач.» одного пациента; пациентов с обоими классами {both}): {conc / tot:.3f}")
log(f"   AUC, если каждой родинке дать СРЕДНЮЮ оценку её пациента (только уровень пациента): {auc(o.target, o.p_mean):.3f}")

# ---------- J. состав источников: CV vs тест -------------------------------------------------------
J = pd.DataFrame({"строк в CV, %": pd.Series(src[cv_idx]).value_counts(normalize=True) * 100, "строк в тесте, %": pd.Series(src[te_idx]).value_counts(normalize=True) * 100,
                  "malignant в CV, ‰": pd.Series(y[cv_idx]).groupby(src[cv_idx]).mean() * 1000, "malignant в тесте, ‰": pd.Series(y[te_idx]).groupby(src[te_idx]).mean() * 1000}).round(2)
J.to_csv(OUT / "J_sources.csv"); log("\nJ. Состав источников:\n" + J.to_string())

# ---------- K. тест: одна fold-модель vs ансамбль из 5 (диагностика) ---------------------------------
rng = np.random.default_rng(0); sc_te = []; one = []; oofa = []
for k in range(5):
    tr = sample_train(tr_of(k), y, 0.1, rng); m = LGBMClassifier(**lgbm_params(0, NJ)).fit(X.iloc[tr], y[tr])
    s = m.predict_proba(X.iloc[te_idx])[:, 1]; sc_te.append(s); one.append((auc(y[te_idx], s), pauc_above_tpr(y[te_idx], s)))
    va = va_of(k); oofa.append(auc(y[va], m.predict_proba(X.iloc[va])[:, 1]))
ens = np.mean(sc_te, axis=0)
log(f"\nK. AUC на ТЕСТЕ: отдельные fold-модели {np.round([a for a, _ in one], 3).tolist()} (среднее {np.mean([a for a, _ in one]):.3f}); ансамбль из 5: {auc(y[te_idx], ens):.3f}")
log(f"   pAUC на тесте: отдельные {np.round([b for _, b in one], 3).tolist()} (среднее {np.mean([b for _, b in one]):.3f}); ансамбль: {pauc_above_tpr(y[te_idx], ens):.3f}")
log(f"   для сравнения AUC на CV-валидации тех же моделей: среднее {np.mean(oofa):.3f}")
log(f"\nготово за {(time.time() - t0) / 60:.1f} мин")
