"""Графики для ML.ipynb: примеры (снимок / маска / предсказание), кривые обучения, сравнение моделей."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dataset import denormalize

CURVES = [("loss", "Loss"), ("dice", "Dice"), ("iou", "IoU")]


def plot_batch(images, masks, preds=None, n: int = 4, save_path=None):
    """images [B,3,H,W] (нормированные), masks/preds [B,1,H,W] -> сетка: снимок | эталон | предсказание."""
    n = min(n, len(images))
    imgs = denormalize(images[:n])
    cols = 3 if preds is not None else 2
    fig, axes = plt.subplots(n, cols, figsize=(cols * 3.2, n * 3.0), squeeze=False)
    for i in range(n):
        axes[i, 0].imshow(imgs[i]); axes[i, 0].set_title("Снимок", fontsize=10)
        axes[i, 1].imshow(masks[i].squeeze().cpu().numpy(), cmap="gray", vmin=0, vmax=1); axes[i, 1].set_title("Эталон", fontsize=10)
        if preds is not None:
            axes[i, 2].imshow(preds[i].squeeze().cpu().numpy(), cmap="gray", vmin=0, vmax=1); axes[i, 2].set_title("Предсказание", fontsize=10)
        for ax in axes[i]:
            ax.axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
    return fig


def plot_history(history: pd.DataFrame, title: str = ""):
    """Кривые одной модели: train и val по эпохам (Loss, Dice, IoU)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, (k, name) in zip(axes, CURVES):
        ax.plot(history.epoch, history[f"train_{k}"], label="train", marker="o", ms=3)
        ax.plot(history.epoch, history[f"val_{k}"], label="val", marker="s", ms=3)
        ax.set_title(name); ax.set_xlabel("эпоха"); ax.legend(); ax.grid(alpha=0.3)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    plt.tight_layout()
    return fig


def plot_comparison(histories: dict[str, pd.DataFrame], colors: dict[str, str] | None = None):
    """Val-кривые нескольких запусков на одних осях."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, (k, name) in zip(axes, CURVES):
        for run, h in histories.items():
            ax.plot(h.epoch, h[f"val_{k}"], label=run, color=(colors or {}).get(run), lw=1.8)
        ax.set_title(f"Val {name}"); ax.set_xlabel("эпоха"); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    return fig
