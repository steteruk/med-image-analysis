"""    uv run python scripts/isic2024/predict_test.py --run swin_t_224

ТЕСТ (20 %): открывается здесь, один раз в конце эксперимента, для заранее названных конфигураций.
Загружает 5 fold-весов из models/isic2024/<эксперимент>/<run>/, считает логиты теста и усредняет -> test_<run>.csv.
Каждый запуск пишется в reports/isic2024/<эксперимент>/test_access.log (аудит обращений к тесту).
"""
import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd
import torch

from yp_med_image_analysis.isic2024.cnn import TEST, Jpegs, build_model, eval_loader, load_index, predict_loader
from yp_med_image_analysis.isic2024.data import MODELS_DIR, REPORTS_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
a = ap.parse_args()
run = REPORTS_DIR / "runs" / a.run
cfg = json.loads((run / "config.json").read_text())  # модель и размер берём из конфигурации прогона
model_name, size = cfg["model"], cfg["size"]
idx = load_index()
te = idx.index[idx.fold == TEST].to_numpy()
ds, dev = Jpegs(idx, size), torch.device("cuda")
scores = []
for f in range(5):
    m, _ = build_model(model_name, size, pretrained=False)
    m.load_state_dict(torch.load(MODELS_DIR / a.run / f"fold{f}.pt", map_location="cpu"))
    m = m.to(dev).to(memory_format=torch.channels_last)
    scores.append(predict_loader(m, eval_loader(ds, te, 128, 5), dev)); print("fold", f, "ok", flush=True)
    del m; torch.cuda.empty_cache()
out = pd.DataFrame({"isic_id": idx.isic_id[te].to_numpy(), "score": np.mean(scores, axis=0), "target": idx.target[te].to_numpy()})
out.to_csv(REPORTS_DIR / f"test_{a.run}.csv", index=False)
with open(REPORTS_DIR / "test_access.log", "a") as fh:
    fh.write(f"{dt.datetime.now().isoformat(timespec='seconds')} cnn {a.run}\n")
