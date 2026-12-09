"""    uv run python scripts/isic2024/train_cnn.py --model swin_t --size 224 [--tag _v1 --lr-mult 0.5 --strong-aug]

Обучает 5 fold-моделей на обучающей части (80 %); каждая предсказывает свой CV-фолд. ТЕСТ здесь НЕ считается:
веса фолдов сохраняются (models/isic2024/<эксперимент>/<имя>/fold<k>.pt), а тест строит predict_test.py один раз в конце эксперимента.
Результат фолда сохраняется сразу, при перезапуске готовые фолды пропускаются.
Итог: oof_<имя>.csv (оценки CV), metrics_<имя>.csv (метрики по фолдам), runs/<имя>/config.json (гиперпараметры).
"""
import argparse
import json

import pandas as pd

from yp_med_image_analysis.common.metrics import best_f1_threshold, report
from yp_med_image_analysis.isic2024.cnn import MODELS, load_index, train_fold
from yp_med_image_analysis.isic2024.data import MODELS_DIR, REPORTS_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=MODELS, required=True)
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--size", type=int, default=224)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--neg-ratio", type=int, default=20)
ap.add_argument("--lr-mult", type=float, default=1.0, help="множитель к lr модели из MODELS")
ap.add_argument("--wd", type=float, default=1e-2)
ap.add_argument("--strong-aug", action="store_true")
ap.add_argument("--tag", default="")
ap.add_argument("--max-eval", type=int, default=None, help="дымовой прогон: оценивать только первые N строк")
a = ap.parse_args()
log = lambda s: print(s, flush=True)

name = f"{a.model}_{a.size}{a.tag}"
run = REPORTS_DIR / "runs" / name
run.mkdir(parents=True, exist_ok=True)
(MODELS_DIR / name).mkdir(parents=True, exist_ok=True)
(run / "config.json").write_text(json.dumps(vars(a), ensure_ascii=False, indent=1))
idx = load_index()
for f in a.folds:
    if (run / f"fold{f}_val.csv").exists():
        log(f"fold {f}: уже посчитан, пропускаю"); continue
    val, _ = train_fold(a.model, idx, f, a.size, a.epochs, a.bs, a.neg_ratio, log=log, max_eval=a.max_eval,
                        lr_mult=a.lr_mult, wd=a.wd, strong_aug=a.strong_aug, ckpt=MODELS_DIR / name / f"fold{f}.pt")
    val.to_csv(run / f"fold{f}_val.csv", index=False)  # val пишем последним: наличие файла = фолд завершён
    if a.max_eval is None:
        r = report(val.target, val.score)
        log(f"fold {f}: " + " ".join(f"{k}={v:.3f}" for k, v in r.items()))

if all((run / f"fold{f}_val.csv").exists() for f in range(5)):
    parts = [pd.read_csv(run / f"fold{f}_val.csv") for f in range(5)]
    oof = pd.concat(parts)
    oof.to_csv(REPORTS_DIR / f"oof_{name}.csv", index=False)
    thr = best_f1_threshold(oof.target, oof.score)  # единый порог по всем OOF
    res = pd.DataFrame([report(p.target, p.score, thr) | {"fold": int(p.fold.iloc[0])} for p in parts]).set_index("fold")
    print(res.round(3)); print("mean:\n", res.mean().round(3), "\nstd:\n", res.std().round(3))
    res.to_csv(REPORTS_DIR / f"metrics_{name}.csv")
