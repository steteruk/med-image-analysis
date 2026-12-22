import numpy as np
import pytest
import torch

from yp_med_image_analysis.isic2018.dataset import ISICSegmentationDataset, make_loader
from yp_med_image_analysis.isic2018.evaluate import bootstrap_mean_ci, paired_bootstrap, per_image_scores
from yp_med_image_analysis.isic2018.models.unet import UNet
from yp_med_image_analysis.isic2018.train import HISTORY_COLS, fit, summarize


def _data(n=16, s=32):
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 255, (n, s, s, 3), dtype=np.uint8)
    masks = np.zeros((n, s, s), np.uint8)
    for i in range(n):
        masks[i, rng.integers(0, 10):rng.integers(15, 30), rng.integers(0, 10):rng.integers(15, 30)] = 1
        imgs[i][masks[i] == 1] = 255  # маска видна на снимке -> модель может учиться
    return imgs, masks


def _cfg(epochs):
    return {"model": "unet", "tag": "", "size": 32, "lr": 1e-3, "wd": 1e-4, "alpha": 0.5, "bs": 4, "seed": 0,
            "epochs": epochs, "patience": 10, "amp": False}


def test_fit_resume_and_summary(tmp_path):
    imgs, masks = _data()
    dev = torch.device("cpu")
    tr = make_loader(ISICSegmentationDataset(imgs, masks, range(12), train=True), 4, True, workers=0)
    va = make_loader(ISICSegmentationDataset(imgs, masks, range(12, 16)), 4, False, workers=0)

    torch.manual_seed(0)
    model = UNet(features=(8, 16))
    h2 = fit(model, tr, va, tmp_path, _cfg(2), dev, log=lambda s: None)
    assert list(h2.columns) == HISTORY_COLS and h2.epoch.tolist() == [1, 2]
    assert (tmp_path / "best.pt").exists() and (tmp_path / "last.pt").exists()
    assert h2.val_dice.between(0, 1).all()

    h3 = fit(UNet(features=(8, 16)), tr, va, tmp_path, _cfg(3), dev, log=lambda s: None)  # продолжение с эпохи 3
    assert h3.epoch.tolist() == [1, 2, 3] and h3.iloc[:2].equals(h2)
    with pytest.raises(RuntimeError, match="другими гиперпараметрами"):
        fit(UNet(features=(8, 16)), tr, va, tmp_path, {**_cfg(3), "lr": 5e-4}, dev, log=lambda s: None)
    fit(UNet(features=(8, 16)), tr, va, tmp_path, {**_cfg(3), "lr": 5e-4}, dev, log=lambda s: None, restart=True)

    s = summarize(h3, _cfg(3), 123)
    assert s.val_dice.iloc[0] == h3.val_dice.max() and s.best_epoch.iloc[0] == h3.val_dice.idxmax() + 1

    best = UNet(features=(8, 16)); best.load_state_dict(torch.load(tmp_path / "best.pt"))
    d, i = per_image_scores(best, make_loader(ISICSegmentationDataset(imgs, masks, range(12, 16)), 3, False, workers=0), dev)
    assert d.shape == i.shape == (4,) and (i <= d + 1e-6).all()


def test_early_stopping(tmp_path):
    imgs, masks = _data()
    tr = make_loader(ISICSegmentationDataset(imgs, masks, range(12)), 4, True, workers=0)
    va = make_loader(ISICSegmentationDataset(imgs, masks, range(12, 16)), 4, False, workers=0)
    cfg = {**_cfg(30), "lr": 1e-9, "patience": 2}  # lr ~0: val Dice не растёт -> остановка после patience эпох без улучшения
    h = fit(UNet(features=(8, 16)), tr, va, tmp_path, cfg, torch.device("cpu"), log=lambda s: None)
    assert len(h) < 30


def test_bootstrap_ci():
    rng = np.random.default_rng(0)
    v = rng.random(200)
    m, lo, hi = bootstrap_mean_ci(v)
    assert lo < m < hi and m == pytest.approx(v.mean())
    d, lo, hi = paired_bootstrap(v, v)
    assert d == 0 and lo == 0 and hi == 0
    d, lo, hi = paired_bootstrap(v + 0.1, v)
    assert d == pytest.approx(0.1) and lo > 0


def test_top_models_picks_best_default_runs(tmp_path, monkeypatch):
    import pandas as pd
    from yp_med_image_analysis.isic2018 import select

    monkeypatch.setattr(select, "REPORTS_DIR", tmp_path)
    rows = {"unet_256": ("unet", "", 0.80), "attention_unet_256": ("attention_unet", "", 0.85), "swin_unet_256": ("swin_unet", "", 0.70),
            "transunet_256": ("transunet", "", 0.60), "unet_256_lr05": ("unet", "_lr05", 0.99)}  # вариант с тегом не считается
    for name, (m, tag, d) in rows.items():
        pd.DataFrame([{"model": m, "tag": tag, "val_dice": d}]).to_csv(tmp_path / f"metrics_{name}.csv", index=False)
    assert select.top_models(2) == ["attention_unet", "unet"]
    assert select.top_models(1) == ["attention_unet"]
