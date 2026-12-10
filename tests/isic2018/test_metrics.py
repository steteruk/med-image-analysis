import pytest
import torch

from yp_med_image_analysis.isic2018.metrics import (CombinedLoss, DiceLoss, dice_coefficient, dice_per_image, iou_per_image,
                                                    iou_score)


def _masks():
    t = torch.zeros(2, 1, 4, 4)
    t[0, :, :2] = 1          # верхняя половина
    t[1, :, :, :2] = 1       # левая половина
    return t


def test_dice_iou_known_values():
    t = _masks()
    assert dice_per_image(t, t).tolist() == pytest.approx([1, 1], abs=1e-4)
    assert iou_per_image(t, t).tolist() == pytest.approx([1, 1], abs=1e-4)
    disjoint = 1 - t
    assert dice_per_image(disjoint, t).max() < 1e-4
    # пол-пересечения: |X|=|Y|=8, |X∩Y|=4 -> Dice 0.5, IoU 1/3
    shifted = torch.zeros(1, 1, 4, 4); shifted[0, :, 1:3] = 1
    half = torch.zeros(1, 1, 4, 4); half[0, :, :2] = 1
    assert dice_per_image(shifted, half).item() == pytest.approx(0.5, abs=1e-4)
    assert iou_per_image(shifted, half).item() == pytest.approx(1 / 3, abs=1e-4)


def test_dice_iou_relation_and_empty_masks():
    a, b = _masks(), _masks().flip(0)
    d, i = dice_per_image(a, b), iou_per_image(a, b)
    assert torch.allclose(d, 2 * i / (1 + i), atol=1e-4)
    empty = torch.zeros(1, 1, 4, 4)
    assert dice_per_image(empty, empty).item() == pytest.approx(1.0)  # пусто и там, и там: сглаживание даёт 1
    assert dice_coefficient(a, a) == pytest.approx(1.0, abs=1e-4) and iou_score(a, a) == pytest.approx(1.0, abs=1e-4)


def test_per_image_does_not_depend_on_batch_size():
    a, b = _masks(), _masks().flip(0)
    whole = dice_per_image(a, b)
    split = torch.cat([dice_per_image(a[:1], b[:1]), dice_per_image(a[1:], b[1:])])
    assert torch.allclose(whole, split)


def test_losses():
    t = _masks()
    good, bad = (t * 20 - 10), (10 - t * 20)  # логиты, совпадающие / противоположные эталону
    assert DiceLoss()(torch.sigmoid(good), t) < 1e-3
    loss = CombinedLoss(alpha=0.5)
    assert loss(good, t) < loss(bad, t)
    assert torch.isfinite(loss(torch.zeros_like(t), t))
