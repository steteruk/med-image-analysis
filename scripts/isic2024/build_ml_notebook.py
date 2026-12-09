"""    uv run python scripts/isic2024/build_ml_notebook.py && \\
       uv run jupyter nbconvert --to notebook --execute --inplace notebooks/isic2024/ML.ipynb

Собирает notebooks/isic2024/ML.ipynb: код ячеек написан ниже, текст выводов лежит в notebooks/isic2024/ML_conclusions.md.
Числа в таблицах и графиках берутся из reports/ при выполнении ноутбука; числа в тексте выводов — вручную, после просмотра результатов.
"""
import sys
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(dedent(s).strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(dedent(s).strip()))

md("""
# ISIC 2024: метрика, первые модели, улучшение, выводы

**Задача.** По снимку и данным родинки оценить риск злокачественности. В данных 401 059 снимков, злокачественных 393 (≈ 1 на 1000).
Модель ставит каждой родинке оценку риска; врач смотрит самые подозрительные в первую очередь. Учебное исследование, в соревновании не участвуем.

**Что делаем (ровно по заданию)**
1. **Выбираем метрику.** Главная: **pAUC** (метрика соревнования). Дополнительные: ROC-AUC, PR-AUC, Sens@Spec95, F1, Sensitivity.
2. **Обучаем первые модели.** Картинки: ResNet-50, EfficientNetV2-S, Swin-T (224 px). Таблица: LightGBM.
3. **Немного улучшаем** каждую: «работа с данными» и подбор гиперпараметров. Один и тот же рецепт для всех трёх сетей.
4. **Выбираем лучшую картиночную и лучшую табличную конфигурацию по CV и объединяем их.**
5. **Выводы** и самооценка.

**Протокол.** Разбиение по пациентам: 80 % (5 фолдов CV) на обучение и выбор, 20 % — тест. Все решения принимаются только по CV, правила выбора записаны до получения результатов
(`isic2024/select.py`). Тест открывается один раз в конце; каждое обращение к нему пишется в журнал `test_access.log` (в конце ноутбука).
""")

code("""
import os, json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from sklearn.metrics import roc_auc_score, roc_curve

from yp_med_image_analysis.common.metrics import pauc_above_tpr, pr_auc
from yp_med_image_analysis.isic2024.data import REPORTS_DIR

R = REPORTS_DIR  # эксперимент exp2_seed7 (основной); проверка на новом сплите — exp3_seed11
# палитра из проверенной ранее (CVD ΔE >= 8): цвет = сущность, у каждой точки/линии есть подпись или таблица рядом
COL = dict(tab="#257de0", swin="#f47230", effv2="#00b894", resnet="#f2a600", blend="#6a4ce2", stack="#008a17", gray="#9a9a9a")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 110,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2})
sgn = lambda v, nd=3: ("0." + "0" * nd) if abs(v) < 0.5 * 10 ** -nd else f"{v:+.{nd}f}"

SEL = json.load(open(R / "selection.json"))
NET = {"resnet50": ("ResNet-50", "resnet"), "effnetv2s": ("EfficientNetV2-S", "effv2"), "swin_t": ("Swin-T", "swin")}
VAR = {"": "по умолчанию", "_aug": "сильная аугментация", "_lr05": "lr в 2 раза меньше"}
runs = lambda m: [f"{m}_224{v}" for v in VAR]
def label(run):
    if run.startswith("lgbm"): return {"lgbm_base": "LightGBM по умолчанию", "lgbm_data": "LightGBM + данные", "lgbm_tuned": "LightGBM + данные + гиперпараметры"}[run]
    m = next(m for m in NET if run.startswith(m)); v = run.split("_224")[1]
    return f"{NET[m][0]} ({VAR[v]})"
def color(run):
    return COL["tab"] if run.startswith("lgbm") else COL[NET[next(m for m in NET if run.startswith(m))][1]]
def met(run): return pd.read_csv(R / f"metrics_{run}.csv", index_col=0)
def ms(run, col, nd=3): m = met(run)[col]; return f"{m.mean():.{nd}f} ± {m.std():.{nd}f}"
COLS = {"pauc": "pAUC", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "sens@spec95": "Sens@Spec95", "f1": "F1", "sensitivity": "Sensitivity"}
def cv_table(rs):
    return pd.DataFrame({label(r): {COLS[c]: ms(r, c) for c in COLS} for r in rs}).T
""")

md("## 1. Метрика")
code("""
split = pd.read_csv(R / "split_report.csv", index_col=0)      # fold -> rows, groups, positives, positives_%
n, pos = int(split.rows.sum()), int(split.positives.sum())
y = np.zeros(n, dtype=int); y[:pos] = 1                       # метки с той же распространённостью; оценки случайные, порядок не важен
rng = np.random.default_rng(0)
rand_s, const_s = rng.random(n), np.zeros(n)
rows = {
 "Всегда «доброкачественная» (константа)": {"accuracy": 1 - y.mean(), "ROC-AUC": 0.5, "PR-AUC": pr_auc(y, const_s), "pAUC": pauc_above_tpr(y, const_s)},
 "Случайные оценки": {"accuracy": np.nan, "ROC-AUC": roc_auc_score(y, rand_s), "PR-AUC": pr_auc(y, rand_s), "pAUC": pauc_above_tpr(y, rand_s)},
}
display(pd.DataFrame(rows).T.round(4))
""")
md("""
**Почему такие метрики.** Злокачественных ≈ 0,1 %, поэтому **accuracy бесполезна**: «всегда доброкачественная» даёт 99,9 %. Нужны метрики качества *ранжирования* и редкого класса:

- **pAUC (главная)** — площадь под ROC-кривой только там, где поймано **не менее 80 %** злокачественных. Максимум 0,2, случайный ответ ≈ 0,02. Выбрана главной, потому что для скрининга важно не пропускать злокачественные и при этом не завалить врача ложными тревогами. Это метрика соревнования, ей можно сравнивать с известными решениями.
- **ROC-AUC** — вероятность, что случайная злокачественная получила оценку выше случайной доброкачественной (0,5 — монетка, 1 — идеал). Устойчива, но «щедра» к хвосту, который врачу не нужен.
- **PR-AUC** — площадь под кривой precision-recall. При распространённости 0,1 % случайный ответ даёт ≈ 0,001; показывает, сколько ложных тревог на каждую найденную злокачественную.
- **Sens@Spec95** — доля найденных злокачественных, если допустить 5 % ложных тревог среди доброкачественных. Понятна врачу.
- **F1 и Sensitivity** — при пороге. Порог подбирается на CV (максимум F1 по всем OOF-оценкам) и **без изменений** применяется к тесту. При такой редкости класса F1 низкая у любой модели (precision не поднимается выше ≈ 0,1–0,2), это свойство задачи.

Усреднение: метрики считаются **отдельно по каждому из 5 фолдов**, дальше показываем среднее ± std по фолдам.
""")

md("## 2. Данные и протокол")
code("""
rep = split.rename(index={-1: "ТЕСТ (20 %)"})
rep.columns = ["снимков", "пациентов", "malignant", "доля malignant, %"]
rep.index = [str(i) if not str(i).isdigit() else f"CV-фолд {i}" for i in rep.index]
display(rep)
""")
md("""
Пациент целиком попадает в один фолд (или в тест), стратификация по target. В каждом CV-фолде ≈ 62–67 злокачественных, в тесте 78: **любая метрика на отдельном фолде заметно шумит**,
поэтому ниже мы показываем все 5 фолдов, а различия, меньшие этого разброса, считаем случайными.

Признаки таблицы: 39 колонок метаданных без утечек (`lesion_id`, `iddx_*`, `mel_*`, `tbp_lv_dnn_lesion_confidence` и т. п. исключены, `patient_id` не признак). Картинки: кроп снимка, 224×224 px, предобученные веса ImageNet.
Обучающая выборка сетей: каждую эпоху все malignant + 20× случайных benign, 20 эпох.
""")

md("## 3. Первые модели (кросс-валидация, без настройки)")
code("""
BASE = ["resnet50_224", "effnetv2s_224", "swin_t_224", "lgbm_base"]
display(cv_table(BASE))
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.2), sharey=True)
for ax, c, t in [(axes[0], "roc_auc", "ROC-AUC"), (axes[1], "pauc", "pAUC (макс. 0,2)")]:
    for i, r in enumerate(BASE):
        v = met(r)[c].to_numpy()
        ax.scatter(v, i + np.linspace(-0.14, 0.14, 5), s=26, color=color(r), alpha=0.5, lw=0, zorder=2)
        ax.scatter([v.mean()], [i], s=105, marker="D", color=color(r), zorder=3)
        ax.text(1.01, i, f"{v.mean():.3f}", transform=ax.get_yaxis_transform(), va="center")
    ax.set_title(t); ax.set_yticks(range(len(BASE))); ax.set_yticklabels([label(r) for r in BASE]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
axes[1].tick_params(left=False, labelleft=False)
fig.suptitle("Первые модели по фолдам CV: точки — 5 фолдов, ромб — среднее", x=0.01, ha="left", fontsize=10, color=INK2)
plt.tight_layout(); plt.subplots_adjust(wspace=0.12); plt.show()
""")
md("""
Точки одной модели разбросаны на ≈ ±0,02 по ROC-AUC и ±0,02 по pAUC: это шум из-за малого числа злокачественных в фолде. Таблица (LightGBM) и сети стартуют на заметно разном уровне.
""")

md("## 4. Улучшение моделей")
md("### 4.1 Таблица: данные и гиперпараметры")
code("""
sd = pd.read_csv(R / "tabular" / "search_data.csv"); sh = pd.read_csv(R / "tabular" / "search_hyper.csv"); top = pd.read_csv(R / "tabular" / "search_top5_reseed.csv")
FN = {"raw": "39 исходных признаков", "rel": "+ z-score внутри пациента", "rel_extra": "+ z-score + число родинок и ранг в пациенте"}
FC = {"raw": COL["gray"], "rel": COL["tab"], "rel_extra": COL["stack"]}
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6))
ax = axes[0]
for f, g in sd.groupby("features", sort=False):
    ax.plot(g.neg_frac, g.pauc, marker="o", color=FC[f], label=FN[f])
ax.set_xscale("log"); ax.set_xlabel("доля benign, взятых для обучения"); ax.set_ylabel("pAUC на CV"); ax.set_title("Работа с данными"); ax.legend(fontsize=8, loc="lower left")
ax = axes[1]
ax.hist(sh.pauc, bins=14, color=COL["tab"], alpha=0.8)
ref = sd[(sd.features == sd.sort_values("pauc").iloc[-1].features) & (sd.neg_frac == sd.sort_values("pauc").iloc[-1].neg_frac)].pauc.iloc[0]
ax.axvline(ref, color=INK, ls="--"); ax.text(ref, ax.get_ylim()[1] * 0.95, " лучшие данные,\\n параметры по умолчанию", fontsize=8, va="top")
ax.set_xlabel("pAUC на CV"); ax.set_ylabel("число конфигураций"); ax.set_title("60 случайных конфигураций гиперпараметров")
plt.tight_layout(); plt.show()
display(Markdown("**Топ-5 конфигураций, перепроверка на 3 других seed:**"))
display(top[["i", "pauc", "pauc_4seeds"]].rename(columns={"i": "№", "pauc": "pAUC (seed 0)", "pauc_4seeds": "pAUC (среднее 4 seed)"}).round(4))
""")
code("""
TABC = ["lgbm_base", "lgbm_data", "lgbm_tuned"]
display(cv_table(TABC))
""")
md("""
Набор из 39 признаков и z-score «внутри пациента» почти не отличаются друг от друга; заметный шаг даёт добавление **числа родинок у пациента и ранга родинки среди его родинок** по ключевым признакам.
Подбор гиперпараметров (60 конфигураций) почти ничего не добавил: все конфигурации лежат в узком диапазоне, лучшая отличается от «данных + параметры по умолчанию» в пределах шума.
Три кандидата пересчитаны на одних и тех же 4 seed (среднее предсказаний 4 моделей), таблица выше.
""")

md("### 4.2 Сети: один рецепт для трёх моделей")
md("""
Для каждой сети по одному изменению за раз, остальное как в первых моделях:
- **сильная аугментация** («работа с данными»): поворот на любой угол, масштаб ±15 %, сдвиг ±6 %, цветовой баланс ±8 % по каналам;
- **lr в 2 раза меньше** («гиперпараметры»).
""")
code("""
allr = [r for m in NET for r in runs(m)]
tbl = pd.DataFrame({label(r): {c: ms(r, k) for k, c in COLS.items()} for r in allr}).T
display(tbl)
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), sharey=True)
for ax, m in zip(axes, NET):
    base = met(f"{m}_224").pauc.to_numpy()
    for j, v in enumerate(["_aug", "_lr05"]):
        d = met(f"{m}_224{v}").pauc.to_numpy() - base
        ax.scatter(np.full(5, j) + np.linspace(-0.12, 0.12, 5), d, s=28, color=COL[NET[m][1]], alpha=0.55, lw=0, zorder=2)
        ax.scatter([j], [d.mean()], s=110, marker="D", color=COL[NET[m][1]], zorder=3)
        ax.text(j, 0.031, f"{sgn(d.mean())}\\nлучше в {int((d > 0).sum())} из 5 фолдов", ha="center", va="top", fontsize=9)
    ax.axhline(0, color=INK2, lw=1); ax.set_xticks([0, 1]); ax.set_xticklabels(["сильная\\nаугментация", "lr в 2 раза\\nменьше"]); ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.022, 0.032); ax.set_title(NET[m][0]); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Δ pAUC относительно варианта по умолчанию\\n(по фолдам, парно)")
plt.tight_layout(); plt.show()
""")

md("### 4.3 «До → после» по CV")
code("""
BEST = SEL["image_best_per_model"]
pairs = [(f"{m}_224", BEST[m]) for m in NET] + [("lgbm_base", SEL["tab_best"])]
rows = []
for b, t in pairs:
    d = met(t).pauc.to_numpy() - met(b).pauc.to_numpy()
    rows.append({"модель": label(b).split(" (")[0].replace(" по умолчанию", ""), "лучший вариант по CV": label(t), "pAUC до": ms(b, "pauc"), "pAUC после": ms(t, "pauc"),
                 "Δ pAUC": sgn(d.mean()), "фолдов с улучшением": f"{int((d > 0).sum())} из 5", "ROC-AUC до": ms(b, "roc_auc"), "ROC-AUC после": ms(t, "roc_auc")})
display(pd.DataFrame(rows).set_index("модель"))
""")

md("## 5. Выбор лучших и объединение (по CV)")
code("""
sel_rows = {"Лучшая картиночная (макс. средняя pAUC из 9 конфигураций)": label(SEL["image_best"]), "Лучшая табличная (макс. средняя pAUC из 3)": label(SEL["tab_best"]),
            "Способ объединения (stack только если выше blend более чем на 0,002 pAUC)": {"blend": "blend — среднее рангов", "stack": "stack — LightGBM + оценка сети"}[SEL["fusion_best"]]}
display(pd.DataFrame({"выбрано": sel_rows}))
FV = {"img": "картинка", "tab": "таблица", "blend": "blend (среднее рангов)", "stack": "stack"}
fuse_cv = pd.DataFrame({FV[k]: {COLS[c]: ms(f"fuse_{k}", c) for c in COLS} for k in FV}).T
display(fuse_cv)
""")
code("""
of = pd.read_csv(R / "oof_fuse.csv")
fig, ax = plt.subplots(figsize=(6.2, 4.6))
VC = {"img": COL["swin"] if SEL["image_best"].startswith("swin") else color(SEL["image_best"]), "tab": COL["tab"], "blend": COL["blend"], "stack": COL["stack"]}
ax.axhspan(0.8, 1.0, color=GRID, alpha=0.5, lw=0); ax.text(0.39, 0.805, "область pAUC (TPR ≥ 0,8)", ha="right", fontsize=8, color=INK2)
for k in ["img", "tab", "blend"]:
    f, t, _ = roc_curve(of.target, of[k]); ax.plot(f, t, color=VC[k], label=FV[k])
ax.set_xlim(0, 0.4); ax.set_ylim(0.5, 1); ax.set_xlabel("доля ложных тревог (FPR)"); ax.set_ylabel("доля найденных злокачественных (TPR)")
ax.set_title("ROC (все OOF-оценки CV вместе), увеличено"); ax.legend(loc="lower right"); plt.tight_layout(); plt.show()
""")
md("""
На CV кривая «blend» не ниже таблицы и выше картинки на всём участке; при очень малой доле ложных тревог (FPR < 0,05) кривые таблицы и blend почти совпадают, выигрыш появляется дальше. Подтверждение на тесте ниже.
""")

md("## 6. Итог на тесте (открыт один раз)")
code("""
TM = pd.read_csv(R / "test_metrics.csv"); BD = pd.read_csv(R / "boot_test_deltas.csv")
def cell(v, m, nd=3):
    r = TM[(TM.variant == v) & (TM.metric == m)].iloc[0]
    return f"{r.value:.{nd}f} [{r.ci_low:.{nd}f}; {r.ci_high:.{nd}f}]"
best_tab, best_img = SEL["tab_best"], SEL["image_best"]
order = [f"{m}_224" for m in NET] + [r for r in dict.fromkeys(BEST.values()) if not r.endswith("_224")] + ["lgbm_base"] + ([best_tab] if best_tab != "lgbm_base" else []) + ["blend", "stack"]
lab2 = lambda v: {"blend": "ОБЪЕДИНЕНИЕ: blend", "stack": "ОБЪЕДИНЕНИЕ: stack"}.get(v) or label(v)
display(pd.DataFrame({lab2(v): {COLS[c]: cell(v, c) for c in COLS} for v in order}).T)
""")
code("""
sub = [v for v in order]
fig, ax = plt.subplots(figsize=(8.5, 0.46 * len(sub) + 1.3))
for i, v in enumerate(sub):
    r = TM[(TM.variant == v) & (TM.metric == "pauc")].iloc[0]; c = COL["blend"] if v == "blend" else COL["stack"] if v == "stack" else color(v)
    ax.plot([r.ci_low, r.ci_high], [i, i], color=c, lw=3, alpha=0.5, solid_capstyle="round"); ax.scatter([r.value], [i], s=70, color=c, zorder=3)
    ax.text(1.01, i, f"{r.value:.3f}", transform=ax.get_yaxis_transform(), va="center")
ax.set_yticks(range(len(sub))); ax.set_yticklabels([lab2(v) for v in sub]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("pAUC на тесте, 95 % интервал (бутстреп по пациентам)"); ax.set_title("Тест: pAUC (макс. 0,2, случайный ответ ≈ 0,02)")
plt.tight_layout(); plt.show()
""")
code("""
def delta_row(a, b, name):
    out = {"сравнение": name}
    for m in ["pauc", "roc_auc", "pr_auc"]:
        r = BD[(BD.a == a) & (BD.b == b) & (BD.metric == m)]
        if r.empty: return None
        r = r.iloc[0]; sig = "  ✓" if (r.ci_low > 0 or r.ci_high < 0) else ""
        out[COLS[m] + ": Δ [95 % ДИ]"] = f"{sgn(r.delta)} [{sgn(r.ci_low)}; {sgn(r.ci_high)}]{sig}"
    return out
dr = [delta_row(BEST[m], f"{m}_224", f"{NET[m][0]}: «{VAR[BEST[m].split('_224')[1]]}» − по умолчанию") for m in NET if BEST[m] != f"{m}_224"]
dr += [delta_row(best_tab, "lgbm_base", "LightGBM: настроенный − по умолчанию") if best_tab != "lgbm_base" else None,
       delta_row("blend", best_tab, "blend − таблица"), delta_row("blend", best_img, "blend − картинка"),
       delta_row("stack", best_tab, "stack − таблица"), delta_row("stack", best_img, "stack − картинка"), delta_row("stack", "blend", "stack − blend")]
display(Markdown("**Парные разности на тесте** (бутстреп по пациентам; ✓ — интервал не содержит 0):"))
display(pd.DataFrame([d for d in dr if d]).set_index("сравнение"))
""")

md("### 6.1 Объединение: blend против stack и итоговый выбор")
code("""
names = {"blend": "blend (среднее рангов)", "stack": "stack (LightGBM + оценка сети)"}
cmp = pd.DataFrame({("CV, среднее ± std по фолдам", names[v]): {COLS[c]: ms(f"fuse_{v}", c) for c in COLS} for v in names}
                   | {("ТЕСТ, значение [95 % ДИ]", names[v]): {COLS[c]: cell(v, c) for c in COLS} for v in names})
display(cmp)
d = BD[(BD.a == "stack") & (BD.b == "blend")].set_index("metric")
fc = pd.DataFrame({v: {c: met(f"fuse_{v}")[c].mean() for c in ["pauc"]} for v in names})
display(Markdown(f\"\"\"
**Итоговый выбор: blend** (так решает правило, записанное до результатов).
- **CV:** blend {fc.loc['pauc','blend']:.4f}, stack {fc.loc['pauc','stack']:.4f} pAUC. Разница {sgn(fc.loc['pauc','stack'] - fc.loc['pauc','blend'], 4)} меньше порога 0,002, на CV они равны, при равенстве берём проще и без утечки: **blend**.
- **Тест:** stack выше по pAUC (stack − blend = {sgn(d.loc['pauc','delta'])} [{sgn(d.loc['pauc','ci_low'])}; {sgn(d.loc['pauc','ci_high'])}]) и по ROC-AUC ({sgn(d.loc['roc_auc','delta'])} [{sgn(d.loc['roc_auc','ci_low'])}; {sgn(d.loc['roc_auc','ci_high'])}]).
- **Почему не stack.** Это стало известно только после открытия теста. Выбрать stack сейчас значило бы подогнать выбор под тест, и тест перестал бы быть честной оценкой. К тому же у stack есть мягкая утечка (оценки сети в обучающих строках получены моделями, которые видели метки соседних фолдов), и сравнение на одном тесте из 78 злокачественных — одно из восьми.
- **Что со stack.** Проверен на новом сплите, см. раздел 6.2.
\"\"\"))
""")

md("### 6.2 Проверка на новом сплите (seed 11)")
md("""
Чтобы понять, случайно ли stack выиграл у blend на первом тесте, мы повторили сравнение на **новом сплите**: seed 11, новый тест (208 пациентов, 78 злокачественных) **без единого пациента прежнего теста** (они ушли в обучение).
Конфигурации не выбирались заново: Swin-T с lr/2 и LightGBM из эксперимента 2. Кандидаты: blend, **stack-LGBM** (как раньше) и **stack-LR** (логистическая регрессия на двух входах: оценка таблицы и оценка сети; два параметра, утечка пренебрежимо мала).
Правило вердикта записано до результатов: Δ pAUC относительно blend на тесте, «подтверждено» — Δ > 0 и 95 % ДИ не содержит 0, «возможно» — Δ > 0, но ДИ содержит 0, иначе «не подтверждено».
Независимость частичная: все пациенты нового теста входили в CV эксперимента 2, по которой выбирались конфигурации.
""")
code("""
R2 = R.parent / "exp3_seed11"
cv2 = pd.read_csv(R2 / "confirm_cv.csv", index_col=0); tm2 = pd.read_csv(R2 / "confirm_test_metrics.csv"); td2 = pd.read_csv(R2 / "confirm_test_deltas.csv")
N2 = {"img": "картинка (Swin-T, lr/2)", "tab": "таблица (LightGBM)", "blend": "blend", "stack_lgbm": "stack-LGBM", "stack_lr": "stack-LR"}
c2 = lambda v, m: (lambda r: f"{r.value:.3f} [{r.ci_low:.3f}; {r.ci_high:.3f}]")(tm2[(tm2.variant == v) & (tm2.metric == m)].iloc[0])
display(pd.DataFrame({N2[v]: {"CV pAUC": f"{cv2.loc[v,'pAUC']:.3f} ± {cv2.loc[v,'std']:.3f}", "CV ROC-AUC": f"{cv2.loc[v,'ROC-AUC']:.3f}",
                              "ТЕСТ pAUC [95 % ДИ]": c2(v, "pauc"), "ТЕСТ ROC-AUC [95 % ДИ]": c2(v, "roc_auc")} for v in N2}).T)
rows = []
for a_, b_ in [("stack_lr", "blend"), ("stack_lgbm", "blend"), ("blend", "tab"), ("stack_lr", "tab"), ("stack_lgbm", "tab")]:
    r = {"сравнение": f"{N2[a_]} − {N2[b_]}"}
    for m in ["pauc", "roc_auc"]:
        x = td2[(td2.a == a_) & (td2.b == b_) & (td2.metric == m)].iloc[0]
        r[{"pauc": "pAUC", "roc_auc": "ROC-AUC"}[m] + ": Δ [95 % ДИ]"] = f"{sgn(x.delta)} [{sgn(x.ci_low)}; {sgn(x.ci_high)}]" + ("  ✓" if x.ci_low > 0 else "")
    rows.append(r)
display(Markdown("**Парные разности на новом тесте** (✓ — интервал не содержит 0):")); display(pd.DataFrame(rows).set_index("сравнение"))
v = {k: td2[(td2.a == k) & (td2.b == "blend") & (td2.metric == "pauc")].iloc[0] for k in ["stack_lr", "stack_lgbm"]}
vd = lambda r: "подтверждено" if r.delta > 0 and r.ci_low > 0 else "возможно" if r.delta > 0 else "не подтверждено"
display(Markdown(f"**Вердикт по правилу:** stack-LR − blend: Δ pAUC {sgn(v['stack_lr'].delta)} → **{vd(v['stack_lr'])}**; stack-LGBM − blend: Δ pAUC {sgn(v['stack_lgbm'].delta)} → **{vd(v['stack_lgbm'])}**."))
""")
md("""
**Что это значит.** Направление сохранилось: и на CV (stack-LR выше blend в 5 из 5 фолдов, +0,005 pAUC), и на новом тесте (+0,003 pAUC) обученное объединение не хуже blend. Но на новом тесте разница **статистически не подтверждена** (интервалы включают 0), а размер эффекта меньше, чем на первом тесте (+0,008). Честный итог: обученный stack, по-видимому, даёт небольшой выигрыш (порядка +0,003…+0,008 pAUC), но доказать его на наших данных нельзя.
Обе формы stack значимо лучше таблицы (+0,014 pAUC), а blend от таблицы на новом тесте значимо не отличается. Вариант со строгим вложенным stack не запускался: по правилу он нужен, только если подтверждён stack-LGBM, но не stack-LR, а подтверждён ни один.
""")

md("## 7. Выводы и самооценка")
md("__CONCLUSIONS__")
code("""
display(Markdown("**Журнал обращений к тесту** (`reports/isic2024/exp2_seed7/test_access.log`):"))
print((R / "test_access.log").read_text())
""")

ROOT = Path(__file__).resolve().parents[2]
OUT = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "notebooks/isic2024/ML.ipynb")
CONCL = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "notebooks/isic2024/ML_conclusions.md"
nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
concl = CONCL.read_text() if CONCL.exists() else "(выводы будут добавлены после просмотра результатов)"
for c in nb.cells:
    if c.cell_type == "markdown" and c.source == "__CONCLUSIONS__": c.source = concl
nbf.write(nb, OUT)
