"""    uv run python scripts/isic2018/predict_test.py --run unet_256

TEST (15 %): открывается здесь, один раз в конце эксперимента, для заранее названных конфигураций (selection.json["test_runs"]).
Загружает best.pt из models/isic2018/<эксперимент>/<run>/, считает Dice и IoU по каждому снимку теста -> test_<run>.csv.
Каждый запуск пишется в reports/isic2018/<эксперимент>/test_access.log (аудит обращений к тесту).
"""
import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd
import torch

from yp_med_image_analysis.isic2018.cv import load_splits
from yp_med_image_analysis.isic2018.data import ID, MODELS_DIR, REPORTS_DIR, SPLIT, TEST, load_arrays
from yp_med_image_analysis.isic2018.dataset import ISICSegmentationDataset, make_loader
from yp_med_image_analysis.isic2018.evaluate import per_image_scores
from yp_med_image_analysis.isic2018.models import build_model

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--amp", action="store_true")
a = ap.parse_args()

cfg = json.loads((REPORTS_DIR / "runs" / a.run / "config.json").read_text())  # модель и размер берём из конфигурации прогона
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ids, images, masks = load_arrays(cfg["size"])
sp = load_splits()
assert sp[ID].tolist() == ids, "splits.csv не соответствует набору снимков"
te = np.flatnonzero((sp[SPLIT] == TEST).to_numpy())
model, _ = build_model(cfg["model"], cfg["size"])
model.load_state_dict(torch.load(MODELS_DIR / a.run / "best.pt", map_location="cpu"))
model = model.to(dev)
dice, iou = per_image_scores(model, make_loader(ISICSegmentationDataset(images, masks, te), a.bs, False, a.workers), dev, a.amp)
pd.DataFrame({ID: sp[ID].to_numpy()[te], "dice": dice, "iou": iou}).to_csv(REPORTS_DIR / f"test_{a.run}.csv", index=False)
with open(REPORTS_DIR / "test_access.log", "a") as fh:
    fh.write(f"{dt.datetime.now().isoformat(timespec='seconds')} seg {a.run}\n")
print(f"{a.run}: test Dice {dice.mean():.4f}, IoU {iou.mean():.4f} ({len(te)} снимков)")
