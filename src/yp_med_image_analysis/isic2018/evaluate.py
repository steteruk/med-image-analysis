"""Оценка моделей на отложенной части: Dice/IoU по каждому снимку и бутстреп-интервалы по снимкам."""
import numpy as np
import pandas as pd
import torch

from .metrics import dice_per_image, iou_per_image
from .train import THRESHOLD


@torch.no_grad()
def per_image_scores(model, loader, dev, amp: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(dice, iou) для каждого снимка загрузчика (порядок сохраняется; loader без shuffle)."""
    model.eval()
    dice, iou = [], []
    for images, masks in loader:
        images, masks = images.to(dev), masks.to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and dev.type == "cuda"):
            logits = model(images)
        pred = (torch.sigmoid(logits.float()) > THRESHOLD).float()
        dice.append(dice_per_image(pred, masks).cpu()); iou.append(iou_per_image(pred, masks).cpu())
    return torch.cat(dice).numpy(), torch.cat(iou).numpy()


def _draws(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, (n_boot, n))


def bootstrap_mean_ci(values, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Среднее по снимкам и 95 % интервал (бутстреп: снимки тянутся с возвращением)."""
    v = np.asarray(values, dtype=float)
    m = v[_draws(len(v), n_boot, seed)].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_bootstrap(a, b, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Разность средних a − b по одним и тем же снимкам и её 95 % интервал (одни и те же бутстреп-выборки для a и b)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_mean_ci(d, n_boot, seed)


def metrics_with_ci(scores: dict[str, pd.DataFrame], n_boot: int = 1000) -> pd.DataFrame:
    """scores: имя -> DataFrame(image_id, dice, iou). Строки: variant, metric, value, ci_low, ci_high."""
    rows = []
    for name, s in scores.items():
        for metric in ("dice", "iou"):
            v, lo, hi = bootstrap_mean_ci(s[metric], n_boot)
            rows.append({"variant": name, "metric": metric, "value": v, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def paired_deltas(scores: dict[str, pd.DataFrame], pairs: list[tuple[str, str]], n_boot: int = 1000) -> pd.DataFrame:
    """Для пар (a, b): Δ = a − b по dice и iou с 95 % интервалом. Строки: a, b, metric, delta, ci_low, ci_high."""
    rows = []
    for a, b in pairs:
        assert (scores[a].image_id.to_numpy() == scores[b].image_id.to_numpy()).all()
        for metric in ("dice", "iou"):
            d, lo, hi = paired_bootstrap(scores[a][metric], scores[b][metric], n_boot)
            rows.append({"a": a, "b": b, "metric": metric, "delta": d, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)
