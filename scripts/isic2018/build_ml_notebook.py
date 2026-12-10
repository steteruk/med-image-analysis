"""    uv run python scripts/isic2018/build_ml_notebook.py && \\
       uv run jupyter nbconvert --to notebook --execute --inplace notebooks/isic2018/ML.ipynb

Собирает notebooks/isic2018/ML.ipynb: код ячеек написан ниже, текст выводов лежит в notebooks/isic2018/ML_conclusions.md.
Ноутбук сам ничего не обучает: эксперимент проводится из консоли (make_splits.py, run_baselines.sh, run_tuning.sh,
finalize.py, run_final.sh), а ноутбук только собирает результаты из reports/isic2018/<эксперимент>/ (ISIC_EXPERIMENT).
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
# ISIC 2018, Task 1: сегментация поражений кожи — метрика, модели, подбор гиперпараметров, выводы

**Задача.** По дерматоскопическому снимку выделить область поражения (бинарная маска: поражение / фон).
Данные: [ISIC 2018 Challenge, Task 1](https://www.kaggle.com/datasets/tschandl/isic2018-challenge-task1-data-segmentation), 2594 снимка с масками.

**Что делаем**
1. **Выбираем метрику.** Главная: **Dice**. Дополнительная: **IoU**.
2. **Обучаем четыре архитектуры** (одинаковый протокол): U-Net (baseline), Attention U-Net, TransUNet (упрощённая), Swin-UNet.
3. **Подбираем гиперпараметры** у двух лучших по val архитектур (у отстающей модели подбор не меняет вывода, а запуск дорогой): learning rate в 2 раза больше и число эпох 40 вместо 20.
4. **Выбираем лучшую модель по val** по заранее записанным правилам (`isic2018/select.py`) и один раз проверяем на тесте.
5. **Выводы.**

**Протокол.** Случайное разбиение снимков 70 / 15 / 15 (train / val / test, seed 42; в Task 1 нет идентификатора пациента).
Обучение — на train, не больше 20 эпох (в варианте `_ep40` — 40); val служит для ранней остановки (5 эпох без улучшения Dice), выбора лучшей эпохи и выбора конфигурации;
test открывается один раз в конце, каждое обращение к нему пишется в журнал `test_access.log` (в конце ноутбука).

**Как воспроизвести.** Эксперимент проводится из консоли, ноутбук лишь собирает результаты из `reports/isic2018/<эксперимент>/`:
```
uv run python scripts/isic2018/make_splits.py              # сплит train/val/test
bash scripts/isic2018/run_baselines.sh                     # 4 модели, гиперпараметры по умолчанию
bash scripts/isic2018/run_tuning.sh                        # подбор lr (×2) у топ-2 моделей
bash scripts/isic2018/run_longer.sh                        # те же топ-2 модели, до 40 эпох
uv run python scripts/isic2018/finalize.py --stage select  # выбор по val (правила в isic2018/select.py)
bash scripts/isic2018/run_final.sh                         # тест (один раз) и итоговые таблицы
uv run python scripts/isic2018/build_ml_notebook.py && uv run jupyter nbconvert --to notebook --execute --inplace notebooks/isic2018/ML.ipynb
```
""")

code("""
import json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

from yp_med_image_analysis.isic2018.cv import load_splits, split_report
from yp_med_image_analysis.isic2018.data import EXPERIMENT, ID, MODELS_DIR, REPORTS_DIR, SPLIT, load_arrays
from yp_med_image_analysis.isic2018.models import MODELS, build_model, count_params
from yp_med_image_analysis.isic2018.viz import plot_batch, plot_comparison, plot_history

R = REPORTS_DIR  # эксперимент задаётся переменной ISIC_EXPERIMENT (по умолчанию exp1_seed42)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 110,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2})
sgn = lambda v, nd=3: ("0." + "0" * nd) if abs(v) < 0.5 * 10 ** -nd else f"{v:+.{nd}f}"

NET = {"unet": "U-Net", "attention_unet": "Attention U-Net", "transunet": "TransUNet (упрощённая)", "swin_unet": "Swin-UNet"}
COL = {"unet": "#257de0", "attention_unet": "#00b894", "transunet": "#f2a600", "swin_unet": "#f47230"}
VAR = {"": "по умолчанию", "_lr05": "lr в 2 раза меньше", "_lr2": "lr в 2 раза больше", "_ep40": "до 40 эпох"}
SEL = json.load(open(R / "selection.json")) if (R / "selection.json").exists() else None
M = {p.stem[len("metrics_"):]: pd.read_csv(p, keep_default_na=False).iloc[0] for p in sorted(R.glob("metrics_*.csv"))}
label = lambda run: f"{NET[M[run].model]} ({VAR.get(M[run].tag, M[run].tag)})"
color = lambda run: COL[M[run].model]
hist = lambda run: pd.read_csv(R / f"history_{run}.csv")
def have(*names):
    missing = [n for n in names if not (R / n).exists()]
    if missing:
        display(Markdown(f"⚠️ Нет файлов {', '.join('`' + n + '`' for n in missing)} в `{R}`: проведите эксперимент (команды в начале ноутбука)."))
    return not missing
print(f"эксперимент {EXPERIMENT}; обученных конфигураций: {len(M)}")
""")

md("## 1. Метрика")
md("""
Для сегментации важно, насколько предсказанная область совпадает с эталонной. Доля верных пикселей (accuracy) здесь вводит в заблуждение:
поражение занимает лишь часть кадра, и модель, которая всё называет фоном, получит высокую долю верных пикселей. Поэтому используем метрики перекрытия масок.

- **Dice (главная)** — $\\text{Dice} = \\dfrac{2\\,|X \\cap Y|}{|X| + |Y|}$, где $X$ — предсказанная маска, $Y$ — эталон. 0 — нет пересечения, 1 — полное совпадение. Самая распространённая метрика в медицинской сегментации, мягче к мелким областям, чем IoU.
- **IoU (дополнительная)** — $\\text{IoU} = \\dfrac{|X \\cap Y|}{|X \\cup Y|}$. Связана с Dice монотонно ($\\text{Dice} = 2\\,\\text{IoU}/(1+\\text{IoU})$), порядок моделей у них совпадает; IoU строже к неточным границам. Это метрика ISIC 2018 (Jaccard).
- **Loss при обучении** — `0.5 · BCE + 0.5 · (1 − Dice)` на вероятностях: BCE даёт устойчивые градиенты, Dice-часть напрямую оптимизирует перекрытие.

Метрики считаются **отдельно для каждого снимка** (порог вероятности 0,5) и усредняются по снимкам; поэтому результат не зависит от размера батча.
""")
code("""
try:
    ids, images, masks = load_arrays(256, log=print)
    area = masks.reshape(len(masks), -1).mean(1)
    triv = {"Всё — фон": {"Dice": 0.0, "IoU": 0.0},
            "Весь кадр — поражение": {"Dice": float((2 * area / (1 + area)).mean()), "IoU": float(area.mean())}}
    display(pd.DataFrame(triv).T.round(4))
    print(f"Доля кадра, занятая поражением: среднее {area.mean():.1%}, медиана {np.median(area):.1%}, от {area.min():.1%} до {area.max():.1%}")
except FileNotFoundError as e:
    print("данные не найдены, раздел пропущен:", e)
""")
md("""
Тривиальные ответы показывают нижние ориентиры: «всё — фон» даёт Dice 0, а «весь кадр — поражение» тем лучше, чем больше поражение занимает кадра.
Модель имеет смысл, только если заметно обходит оба.
""")

md("## 2. Данные и модели")
code("""
try:
    sp = load_splits()
    rep = split_report(pd.DataFrame({ID: sp[ID]}), sp[SPLIT]); rep.index = ["train", "val", "test"]; rep.columns = ["снимков", "доля, %"]
    try:  # средняя доля кадра под поражением по частям (если кэш масок из раздела 1 доступен)
        rep["средняя доля поражения, %"] = (pd.Series(area).groupby(sp[SPLIT].to_numpy()).mean() * 100).reindex(rep.index).round(1)
    except NameError:
        pass
    display(rep)
except FileNotFoundError:
    print("сплит не найден: uv run python scripts/isic2018/make_splits.py")
""")
code("""
ARCH = {"unet": ("U-Net", "Ronneberger et al., 2015", "https://arxiv.org/abs/1505.04597", "baseline"),
        "attention_unet": ("Attention U-Net", "Oktay et al., 2018", "https://arxiv.org/abs/1804.03999", "U-Net + Attention Gate на skip-связях"),
        "transunet": ("TransUNet (упрощённая)", "Chen et al., 2021", "https://arxiv.org/abs/2102.04306", "CNN-энкодер + трансформер, без skip-связей"),
        "swin_unet": ("Swin-UNet", "Cao et al., 2021", "https://arxiv.org/abs/2105.05537", "Swin-энкодер/декодер, внимание глобальное (без окон)")}
lines = ["| модель | статья | что реализовано | параметров, М | lr по умолчанию |", "|---|---|---|---|---|"]
for k, v in ARCH.items():
    lines.append(f"| {v[0]} | [{v[1]}]({v[2]}) | {v[3]} | {count_params(build_model(k, 256)[0]) / 1e6:.1f} | {MODELS[k][1]:g} |")
display(Markdown("\\n".join(lines)))
""")
md("""
Все модели берут снимок 256×256 (ImageNet-нормировка) и возвращают логит маски того же размера. Обучение с нуля, без предобученных весов.
Аугментации (только train): flip, rot90, сдвиг/масштаб/поворот, яркость/контраст. Оптимизатор AdamW, `ReduceLROnPlateau` по val Dice, ранняя остановка.
**Упрощения TransUNet и Swin-UNet** описаны в докстрингах `isic2018/models/`; это учебные версии, а не полные реализации статей.
""")

md("## 3. Первые модели (val, без настройки)")
code("""
DEFAULT = [r for r in M if M[r].tag == ""]
COLS = {"val_dice": "Val Dice", "val_iou": "Val IoU", "val_loss": "Val loss", "best_epoch": "лучшая эпоха", "epochs_run": "эпох всего",
        "params_m": "параметров, М", "minutes": "минут"}
if DEFAULT:
    display(pd.DataFrame({label(r): {c: M[r][k] for k, c in COLS.items()} for r in DEFAULT}).T.round(4))
    plot_comparison({label(r): hist(r) for r in DEFAULT}, {label(r): color(r) for r in DEFAULT}); plt.show()
else:
    have("metrics_<модель>_256.csv")
""")
code("""
for r in DEFAULT:
    plot_history(hist(r), label(r)); plt.show()
""")
md("""
Лучшая эпоха выбирается по val Dice, поэтому «Val Dice» в таблице — значение на лучшей эпохе (это немного оптимистичная оценка: val участвовал в выборе эпохи; честная оценка — на тесте ниже).
Разрыв между train и val Dice на кривых показывает переобучение; ступеньки на кривых — `ReduceLROnPlateau` (lr уменьшается вдвое после 5 эпох без улучшения).
""")

md("## 4. Подбор гиперпараметров")
md("""
Подбор проводится только у двух лучших по val Dice архитектур из первого этапа, остальное как в первых моделях:
- **`_lr2`** — learning rate в 2 раза больше (запускается по умолчанию: после первого этапа модели были недоучены, и больший lr — первый кандидат на улучшение);
- **`_lr05`** — learning rate в 2 раза меньше (только при `VARIANTS="lr2 lr05"`);
- **`_ep40`** — до 40 эпох вместо 20 (`run_longer.sh`): после первого этапа val Dice у лучших моделей ещё рос. Ранняя остановка (5 эпох без улучшения) остаётся, поэтому запуск может закончиться раньше 40-й эпохи.
""")
code("""
TUNED = [r for r in M if M[r].tag != ""]
if TUNED:
    base = {m: next((r for r in DEFAULT if M[r].model == m), None) for m in NET}
    rows = {}
    for m in NET:
        for r in [base[m]] + sorted(r for r in TUNED if M[r].model == m):
            if r is None: continue
            d = float(M[r].val_dice) - float(M[base[m]].val_dice) if base[m] else np.nan
            rows[label(r)] = {"lr": f"{float(M[r].lr):.1e}", "Val Dice": float(M[r].val_dice), "Δ Dice к варианту по умолчанию": d,
                              "Val IoU": float(M[r].val_iou), "лучшая эпоха": int(M[r].best_epoch)}
    display(pd.DataFrame(rows).T.round(4))
    runs = [r for m in NET for r in M if M[r].model == m]
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(runs) + 1.2))
    for i, r in enumerate(runs):
        ax.scatter([float(M[r].val_dice)], [i], s=60, color=color(r), zorder=3, marker="D" if M[r].tag == "" else "o")
        ax.text(1.01, i, f"{float(M[r].val_dice):.4f}", transform=ax.get_yaxis_transform(), va="center")
    ax.set_yticks(range(len(runs))); ax.set_yticklabels([label(r) for r in runs]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Val Dice (ромб — по умолчанию, круг — подбор)"); ax.set_title("Подбор learning rate"); plt.tight_layout(); plt.show()
else:
    print("варианты с подбором не найдены: bash scripts/isic2018/run_tuning.sh")
""")
md("""
Различия между вариантами нужно сравнивать с разбросом: у каждого запуска один seed и одна val-выборка (390 снимков), поэтому разница в десятые доли процента Dice — это шум, а не улучшение.
""")

md("## 5. Выбор лучшей модели (по val)")
code("""
if SEL:
    pick = {"Лучшая вообще (макс. val Dice из всех конфигураций)": label(SEL["best"])}
    pick |= {f"Лучший вариант: {NET[m]}": label(r) for m, r in SEL["best_per_model"].items()}
    display(pd.DataFrame({"выбрано": pick}))
    display(pd.DataFrame(SEL["val"]).T[["model", "tag", "val_dice", "val_iou", "best_epoch"]].sort_values("val_dice", ascending=False))
    print("на тест идут:", ", ".join(SEL["test_runs"]), "| выбор сделан", SEL["selected_at"])
else:
    have("selection.json")
""")

md("## 6. Итог на тесте (открыт один раз)")
code("""
if have("test_metrics.csv", "boot_test_deltas.csv"):
    TM = pd.read_csv(R / "test_metrics.csv"); BD = pd.read_csv(R / "boot_test_deltas.csv")
    def cell(v, m, nd=4):
        r = TM[(TM.variant == v) & (TM.metric == m)].iloc[0]
        return f"{r.value:.{nd}f} [{r.ci_low:.{nd}f}; {r.ci_high:.{nd}f}]"
    order = SEL["test_runs"]
    out = pd.DataFrame({label(v): {"Test Dice [95 % ДИ]": cell(v, "dice"), "Test IoU [95 % ДИ]": cell(v, "iou"),
                                   "Val Dice": f"{float(M[v].val_dice):.4f}"} for v in order}).T
    display(out)
    fig, ax = plt.subplots(figsize=(8.5, 0.46 * len(order) + 1.3))
    for i, v in enumerate(order):
        r = TM[(TM.variant == v) & (TM.metric == "dice")].iloc[0]
        ax.plot([r.ci_low, r.ci_high], [i, i], color=color(v), lw=3, alpha=0.5, solid_capstyle="round"); ax.scatter([r.value], [i], s=70, color=color(v), zorder=3)
        ax.scatter([float(M[v].val_dice)], [i], s=40, facecolors="none", edgecolors=INK2, zorder=2)
        ax.text(1.01, i, f"{r.value:.4f}", transform=ax.get_yaxis_transform(), va="center")
    ax.set_yticks(range(len(order))); ax.set_yticklabels([label(v) for v in order]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Dice на тесте, 95 % интервал (бутстреп по снимкам); серый кружок — val Dice"); ax.set_title("Тест: Dice")
    plt.tight_layout(); plt.show()
""")
code("""
if have("boot_test_deltas.csv"):
    rows = {}
    for (a, b), g in BD.groupby(["a", "b"], sort=False):
        out = {}
        for m, nm in (("dice", "Dice"), ("iou", "IoU")):
            r = g[g.metric == m].iloc[0]
            out[f"{nm}: Δ [95 % ДИ]"] = f"{sgn(r.delta, 4)} [{sgn(r.ci_low, 4)}; {sgn(r.ci_high, 4)}]" + ("  ✓" if r.ci_low > 0 or r.ci_high < 0 else "")
        rows[f"{label(a)} − {label(b)}"] = out
    display(Markdown("**Парные разности на тесте** (одни и те же снимки; бутстреп по снимкам; ✓ — интервал не содержит 0):"))
    display(pd.DataFrame(rows).T)
""")
code("""
# Примеры: два самых удачных и два самых неудачных снимка теста у лучшей модели (веса в git не попадают — показываем, только если они есть)
if SEL and (MODELS_DIR / SEL["best"] / "best.pt").exists() and (R / f"test_{SEL['best']}.csv").exists():
    import torch
    cfg = json.load(open(R / "runs" / SEL["best"] / "config.json"))
    model, _ = build_model(cfg["model"], cfg["size"]); model.load_state_dict(torch.load(MODELS_DIR / SEL["best"] / "best.pt", map_location="cpu")); model.eval()
    ids, images, masks = load_arrays(cfg["size"])
    t = pd.read_csv(R / f"test_{SEL['best']}.csv"); pick = pd.concat([t.nlargest(2, "dice"), t.nsmallest(2, "dice")])
    rows = [ids.index(i) for i in pick[ID]]
    from yp_med_image_analysis.isic2018.dataset import ISICSegmentationDataset
    ds = ISICSegmentationDataset(images, masks, rows)
    x = torch.stack([ds[i][0] for i in range(len(ds))]); y = torch.stack([ds[i][1] for i in range(len(ds))])
    with torch.no_grad():
        p = (torch.sigmoid(model(x)) > 0.5).float()
    plot_batch(x, y, p, n=4); plt.show()
    print("Dice этих снимков:", [round(v, 3) for v in pick.dice])
else:
    print("веса лучшей модели или test_<модель>.csv не найдены — пример пропущен")
""")

md("## 7. Выводы")
md("__CONCLUSIONS__")
code("""
if (R / "test_access.log").exists():
    display(Markdown(f"**Журнал обращений к тесту** (`reports/isic2018/{EXPERIMENT}/test_access.log`):"))
    print((R / "test_access.log").read_text())
""")

ROOT = Path(__file__).resolve().parents[2]
OUT = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "notebooks/isic2018/ML.ipynb")
CONCL = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "notebooks/isic2018/ML_conclusions.md"
nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
concl = CONCL.read_text() if CONCL.exists() else "(выводы будут добавлены после просмотра результатов)"
for c in nb.cells:
    if c.cell_type == "markdown" and c.source == "__CONCLUSIONS__": c.source = concl
nbf.write(nb, OUT)
