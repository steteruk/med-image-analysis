"""Финал эксперимента: выбор лучших конфигураций по val и итог на тесте.

    uv run python scripts/isic2018/finalize.py --stage select   # ТОЛЬКО val: выбор по правилам из isic2018/select.py
    uv run python scripts/isic2018/predict_test.py --run <имя>   # для каждого имени из selection.json["test_runs"]
    uv run python scripts/isic2018/finalize.py --stage test      # тест открывается один раз, журнал test_access.log
    uv run python scripts/isic2018/finalize.py --stage top --top 2   # печатает лучшие архитектуры по val (их lr подбирает run_tuning.sh)

Эксперимент задаётся переменной ISIC_EXPERIMENT (по умолчанию exp1_seed42). Результаты — в reports/isic2018/<эксперимент>/:
selection.json, test_metrics.csv (Dice/IoU с 95 % интервалами по снимкам), boot_test_deltas.csv (парные разности).
"""
import argparse
import datetime as dt
import json

import pandas as pd

from yp_med_image_analysis.isic2018.data import ID, REPORTS_DIR as R
from yp_med_image_analysis.isic2018.evaluate import metrics_with_ci, paired_deltas
from yp_med_image_analysis.isic2018.models import MODELS
from yp_med_image_analysis.isic2018.select import select_max_dice, top_models, val_table

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["select", "test", "top"], required=True)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--top", type=int, default=2)
a = ap.parse_args()
log = lambda s: print(s, flush=True)

if a.stage == "top":
    print(" ".join(top_models(a.top)))
elif a.stage == "select":
    names = sorted(p.stem[len("metrics_"):] for p in R.glob("metrics_*.csv"))
    if not names:
        raise SystemExit(f"нет {R}/metrics_*.csv: сначала обучите модели (train_seg.py)")
    tbl = val_table(names)
    by_model = {m: [n for n in names if tbl.model[n] == m] for m in MODELS}
    by_model = {m: r for m, r in by_model.items() if r}
    default = {m: next((n for n in r if tbl.tag[n] == ""), None) for m, r in by_model.items()}
    best_per_model = {m: select_max_dice(r) for m, r in by_model.items()}
    best = select_max_dice(names)
    sel = {"val": tbl.assign(**{c: tbl[c].astype(float) for c in ("val_dice", "val_iou")}).round(4).to_dict("index"),
           "default_run": default, "best_per_model": best_per_model, "best": best,
           "test_runs": sorted({r for r in default.values() if r} | set(best_per_model.values()) | {best}),
           "selected_at": dt.datetime.now().isoformat(timespec="seconds")}
    (R / "selection.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1))
    log(f"лучшая по val Dice: {best}; по архитектурам: {best_per_model}")
    log("тест нужен для запусков predict_test.py: " + " ".join(sel["test_runs"]))
else:
    sel = json.loads((R / "selection.json").read_text())
    with open(R / "test_access.log", "a") as fh:
        fh.write(f"{dt.datetime.now().isoformat(timespec='seconds')} finalize --stage test (выбор от {sel['selected_at']})\n")
    scores = {r: pd.read_csv(R / f"test_{r}.csv") for r in sel["test_runs"]}
    metrics_with_ci(scores, a.boot).to_csv(R / "test_metrics.csv", index=False)
    pairs = [(sel["best_per_model"][m], d) for m, d in sel["default_run"].items() if d and sel["best_per_model"][m] != d]
    pairs += [(sel["best"], b) for m, b in sel["best_per_model"].items() if b != sel["best"]]
    paired_deltas(scores, pairs, a.boot).to_csv(R / "boot_test_deltas.csv", index=False)
    for v, s in scores.items():
        log(f"{v}: test Dice {s.dice.mean():.4f}, IoU {s.iou.mean():.4f}")
    log("готово")
