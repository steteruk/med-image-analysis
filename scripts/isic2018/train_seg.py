"""    uv run python scripts/isic2018/train_seg.py --model swin_unet --bs 4 --amp [--tag _lr05 --lr-mult 0.5]

Обучает одну модель на train, лучшую эпоху выбирает по val Dice (ранняя остановка). TEST здесь НЕ считается:
его один раз в конце эксперимента строит predict_test.py.
Модели: unet | attention_unet | transunet | swin_unet. Имя запуска = <модель>_<size><tag> (например, unet_256_lr05).
Результаты (reports/isic2018/<эксперимент>/):
  history_<имя>.csv  — метрики по эпохам (для кривых обучения); metrics_<имя>.csv — метрики лучшей эпохи (пишется последним:
  его наличие = запуск завершён, при повторном запуске такой запуск пропускается; --restart пересчитывает заново);
  runs/<имя>/config.json — гиперпараметры. Веса: models/isic2018/<эксперимент>/<имя>/best.pt (лучшая эпоха), last.pt (продолжение).
Прерванный запуск продолжается с last.pt при тех же гиперпараметрах.
"""
import argparse
import random

import numpy as np
import pandas as pd
import torch

from yp_med_image_analysis.isic2018.cv import load_splits
from yp_med_image_analysis.isic2018.data import EXPERIMENT, ID, MODELS_DIR, REPORTS_DIR, SPLIT, TRAIN, VAL, load_arrays
from yp_med_image_analysis.isic2018.dataset import ISICSegmentationDataset, make_loader
from yp_med_image_analysis.isic2018.models import MODELS, build_model, count_params
from yp_med_image_analysis.isic2018.train import fit, summarize, write_config

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=MODELS, required=True)
ap.add_argument("--size", type=int, default=256, help="снимки уменьшаются до size×size (для swin_unet кратно 32)")
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=None, help="по умолчанию — lr модели из MODELS")
ap.add_argument("--lr-mult", type=float, default=1.0, help="множитель к lr")
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--patience", type=int, default=5, help="ранняя остановка: эпох без улучшения val Dice")
ap.add_argument("--alpha", type=float, default=0.5, help="вес BCE в BCE+Dice loss")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--amp", action="store_true", help="fp16 на GPU: заметно меньше памяти, нужно для swin_unet на 6 ГБ")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--tag", default="")
ap.add_argument("--restart", action="store_true", help="игнорировать готовый результат и last.pt")
ap.add_argument("--max-batches", type=int, default=None, help="дымовой прогон: только первые N батчей каждой эпохи")
a = ap.parse_args()
log = lambda s: print(s, flush=True)

name = f"{a.model}_{a.size}{a.tag}"
if (REPORTS_DIR / f"metrics_{name}.csv").exists() and not a.restart:
    log(f"{name}: уже посчитан, пропускаю"); raise SystemExit
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

ids, images, masks = load_arrays(a.size, log)
sp = load_splits()
assert sp[ID].tolist() == ids, "splits.csv не соответствует набору снимков: пересоздайте make_splits.py"
rows = {s: np.flatnonzero((sp[SPLIT] == s).to_numpy()) for s in (TRAIN, VAL)}
train_loader = make_loader(ISICSegmentationDataset(images, masks, rows[TRAIN], train=True), a.bs, True, a.workers, a.seed)
val_loader = make_loader(ISICSegmentationDataset(images, masks, rows[VAL]), a.bs, False, a.workers)

model, lr = build_model(a.model, a.size)
model = model.to(dev)
config = {**vars(a), "name": name, "experiment": EXPERIMENT, "lr": (a.lr if a.lr is not None else lr) * a.lr_mult}
log(f"{name}: {count_params(model) / 1e6:.1f} M параметров, lr {config['lr']:.2e}, train {len(rows[TRAIN])} / val {len(rows[VAL])}, {dev}")
write_config(REPORTS_DIR / "runs" / name / "config.json", config)

history = fit(model, train_loader, val_loader, MODELS_DIR / name, config, dev, log, a.restart, a.max_batches)
history.to_csv(REPORTS_DIR / f"history_{name}.csv", index=False)
summarize(history, config, count_params(model)).to_csv(REPORTS_DIR / f"metrics_{name}.csv", index=False)  # последним
