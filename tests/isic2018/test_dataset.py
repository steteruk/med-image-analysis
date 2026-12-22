import random

import numpy as np
import torch

from yp_med_image_analysis.isic2018 import dataset
from yp_med_image_analysis.isic2018.dataset import ISICSegmentationDataset, augment, denormalize


def _pair(h=32, w=32):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), np.uint8); mask[5:15, 8:20] = 1
    return img, mask


def test_augment_keeps_shape_dtype_and_binary_mask():
    img, mask = _pair()
    for seed in range(30):
        random.seed(seed)
        i2, m2 = augment(img, mask)
        assert i2.shape == img.shape and i2.dtype == np.uint8
        assert m2.shape == mask.shape and set(np.unique(m2)) <= {0, 1}


def test_augment_identity_and_flip(monkeypatch):
    img, mask = _pair()
    monkeypatch.setattr(dataset.random, "random", lambda: 0.99)            # ни одна аугментация не срабатывает
    i2, m2 = augment(img, mask)
    assert (i2 == img).all() and (m2 == mask).all()
    seq = iter([0.0, 0.99, 0.99, 0.99, 0.99])                               # только горизонтальный флип
    monkeypatch.setattr(dataset.random, "random", lambda: next(seq))
    i3, m3 = augment(img, mask)
    assert (i3 == img[:, ::-1]).all() and (m3 == mask[:, ::-1]).all()


def test_dataset_item_and_rows_selection():
    imgs = np.stack([_pair()[0]] * 4); masks = np.stack([_pair()[1]] * 4)
    ds = ISICSegmentationDataset(imgs, masks, rows=[2, 0])
    assert len(ds) == 2
    x, y = ds[0]
    assert x.shape == (3, 32, 32) and x.dtype == torch.float32 and y.shape == (1, 32, 32) and set(y.unique().tolist()) <= {0.0, 1.0}
    # нормализация обратима: denormalize возвращает исходный снимок
    assert np.allclose(denormalize(x[None])[0] * 255, imgs[0], atol=1e-2)
