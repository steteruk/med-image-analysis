"""    uv run python scripts/isic2024/stack_logreg.py

Вариант C: простой stack — логистическая регрессия на двух входах (logit оценки таблицы, оценка сети), обученная на OOF
других фолдов и применённая к фолду. Только CV эксперимента (тест не используется). Сравнение с blend и LightGBM-stack, по фолдам.
Нужен oof_fuse.csv (finalize.py --stage select).
"""
import numpy as np
import pandas as pd

from yp_med_image_analysis.isic2024.data import REPORTS_DIR
from yp_med_image_analysis.isic2024.evaluate import cv_fold_table, fold_pauc
from yp_med_image_analysis.isic2024.fusion import lr_stack

o = pd.read_csv(REPORTS_DIR / "oof_fuse.csv")
o["logreg"], W, _ = lr_stack(o.tab.to_numpy(), o.img.to_numpy(), o.target.to_numpy(), o.fold.to_numpy())
print("веса (z-оценки): таблица %.2f ± %.2f, сеть %.2f ± %.2f" % (W.mean(0)[0], W.std(0)[0], W.mean(0)[1], W.std(0)[1]))
res = cv_fold_table(o.target, o.fold, {v: o[v] for v in ["img", "tab", "blend", "stack", "logreg"]})
print(res.round(4))
d = fold_pauc(o.target, o.fold, o.logreg) - fold_pauc(o.target, o.fold, o.blend)
print("logreg − blend по фолдам:", d.round(4), "среднее %+.4f, фолдов выше: %d из 5" % (d.mean(), (d > 0).sum()))
res.to_csv(REPORTS_DIR / "stack_logreg_cv.csv")
