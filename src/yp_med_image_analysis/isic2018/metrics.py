"""Метрики и функции потерь сегментации: Dice (главная), IoU (дополнительная), Dice/BCE+Dice loss.

Для оценки считаем Dice/IoU по каждому снимку отдельно (`*_per_image`) и усредняем по снимкам: результат не зависит от размера батча.
`dice_coefficient` / `iou_score` — те же формулы по всем переданным пикселям сразу (так они были в исходном ML.ipynb).
"""
import torch
import torch.nn as nn

SMOOTH = 1e-6


def _sums(pred: torch.Tensor, target: torch.Tensor):
    p, t = pred.flatten(1).float(), target.flatten(1).float()
    return (p * t).sum(1), p.sum(1), t.sum(1)


def dice_per_image(pred: torch.Tensor, target: torch.Tensor, smooth: float = SMOOTH) -> torch.Tensor:
    """Dice = 2|X∩Y| / (|X|+|Y|) для каждого снимка батча; pred/target — бинарные [B,...]. Возвращает тензор [B]."""
    inter, p, t = _sums(pred, target)
    return (2 * inter + smooth) / (p + t + smooth)


def iou_per_image(pred: torch.Tensor, target: torch.Tensor, smooth: float = SMOOTH) -> torch.Tensor:
    """IoU = |X∩Y| / |X∪Y| для каждого снимка батча. Возвращает тензор [B]."""
    inter, p, t = _sums(pred, target)
    return (inter + smooth) / (p + t - inter + smooth)


def dice_coefficient(pred: torch.Tensor, target: torch.Tensor, smooth: float = SMOOTH) -> float:
    """Dice по всем пикселям переданных тензоров сразу."""
    return float(dice_per_image(pred.reshape(1, -1), target.reshape(1, -1), smooth)[0])


def iou_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = SMOOTH) -> float:
    return float(iou_per_image(pred.reshape(1, -1), target.reshape(1, -1), smooth)[0])


class DiceLoss(nn.Module):
    """1 - Dice по всему батчу; на входе вероятности (после sigmoid)."""

    def __init__(self, smooth: float = SMOOTH):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1 - dice_per_image(pred.reshape(1, -1), target.reshape(1, -1), self.smooth)[0]


class CombinedLoss(nn.Module):
    """alpha * BCE + (1 - alpha) * Dice loss; на входе логиты."""

    def __init__(self, alpha: float = 0.5, smooth: float = SMOOTH):
        super().__init__()
        self.alpha = alpha
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.bce(logits, target) + (1 - self.alpha) * self.dice(torch.sigmoid(logits), target)
