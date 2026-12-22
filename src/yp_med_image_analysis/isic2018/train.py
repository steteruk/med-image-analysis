"""Обучение сегментационных моделей ISIC 2018: эпохи обучения/валидации, ранняя остановка, чекпоинты с продолжением."""
import json
import os
import time
from pathlib import Path

import pandas as pd
import torch
import torch.optim as optim

from .metrics import CombinedLoss, dice_per_image, iou_per_image

HISTORY_COLS = ["epoch", "train_loss", "train_dice", "train_iou", "val_loss", "val_dice", "val_iou", "lr", "seconds"]
THRESHOLD = 0.5  # порог вероятности для бинарной маски


def run_epoch(model, loader, criterion, dev, optimizer=None, scaler=None, amp: bool = False, max_batches: int | None = None):
    """Одна эпоха; optimizer=None -> валидация (без градиентов). Возвращает (loss, dice, iou), усреднённые по снимкам."""
    train = optimizer is not None
    model.train(train)
    loss_sum = dice_sum = iou_sum = n = 0.0
    with torch.set_grad_enabled(train):
        for b, (images, masks) in enumerate(loader):
            if max_batches is not None and b >= max_batches:  # только для дымового прогона
                break
            images, masks = images.to(dev, non_blocking=True), masks.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp and dev.type == "cuda"):
                logits = model(images)
            loss = criterion(logits.float(), masks)  # loss всегда в fp32
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                else:
                    loss.backward(); optimizer.step()
            pred = (torch.sigmoid(logits.float()) > THRESHOLD).float()
            k = images.shape[0]
            loss_sum += loss.item() * k
            dice_sum += dice_per_image(pred, masks).sum().item()
            iou_sum += iou_per_image(pred, masks).sum().item()
            n += k
    return loss_sum / n, dice_sum / n, iou_sum / n


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit(model, train_loader, val_loader, ckpt_dir: Path, config: dict, dev, log=print, restart: bool = False,
        max_batches: int | None = None) -> pd.DataFrame:
    """Учит модель, возвращает историю по эпохам (DataFrame, колонки HISTORY_COLS).

    Лучшая по val Dice эпоха сохраняется в ckpt_dir/best.pt (только веса); ckpt_dir/last.pt — полное состояние для продолжения
    (раз в 5 эпох и в конце). Если last.pt есть и конфигурация совпадает, обучение продолжается с него; --restart начинает заново.
    config: lr, wd, epochs, patience, alpha, amp (+ что угодно ещё: сохраняется и сверяется при продолжении).
    """
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last, best = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    criterion = CombinedLoss(alpha=config["alpha"])
    optimizer = optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["wd"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    scaler = torch.amp.GradScaler() if config["amp"] and dev.type == "cuda" else None
    history, best_dice, no_improve, start = [], 0.0, 0, 0

    if last.exists() and not restart:
        st = torch.load(last, map_location=dev)
        same = {k: st["config"].get(k) for k in ("model", "size", "lr", "wd", "alpha", "bs", "seed")} == \
               {k: config.get(k) for k in ("model", "size", "lr", "wd", "alpha", "bs", "seed")}
        if not same:
            raise RuntimeError(f"{last} посчитан с другими гиперпараметрами; поменяйте --tag или запустите с --restart")
        model.load_state_dict(st["model"]); optimizer.load_state_dict(st["optimizer"]); scheduler.load_state_dict(st["scheduler"])
        history, best_dice, no_improve, start = st["history"], st["best_dice"], st["no_improve"], st["epoch"] + 1
        log(f"продолжаю с эпохи {start + 1} (last.pt, лучший val Dice {best_dice:.4f})")

    def save_last(epoch):
        _atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                      "epoch": epoch, "history": history, "best_dice": best_dice, "no_improve": no_improve, "config": config}, last)

    epochs, t_all = config["epochs"], time.time()
    for epoch in range(start, epochs):
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, dev, optimizer, scaler, config["amp"], max_batches)
        va = run_epoch(model, val_loader, criterion, dev, None, None, config["amp"], max_batches)
        scheduler.step(va[1])
        history.append(dict(zip(HISTORY_COLS, [epoch + 1, *tr, *va, optimizer.param_groups[0]["lr"], round(time.time() - t0, 1)])))
        is_best = va[1] > best_dice
        if is_best:
            best_dice, no_improve = va[1], 0
            _atomic_save(model.state_dict(), best)
        else:
            no_improve += 1
        log(f"ep {epoch + 1}/{epochs} train loss {tr[0]:.4f} dice {tr[1]:.4f} | val loss {va[0]:.4f} dice {va[1]:.4f} iou {va[2]:.4f}"
            f" | {time.time() - t0:.0f}s" + (" *" if is_best else ""))
        if (epoch + 1) % 5 == 0 or no_improve >= config["patience"] or epoch + 1 == epochs:
            save_last(epoch)
        if no_improve >= config["patience"]:
            log(f"ранняя остановка: нет улучшения val Dice {config['patience']} эпох подряд")
            break
    log(f"готово за {(time.time() - t_all) / 60:.1f} мин; лучший val Dice {best_dice:.4f}")
    return pd.DataFrame(history, columns=HISTORY_COLS)


def summarize(history: pd.DataFrame, config: dict, n_params: int) -> pd.DataFrame:
    """Одна строка для metrics_<имя>.csv: метрики на лучшей (по val Dice) эпохе."""
    b = history.loc[history.val_dice.idxmax()]
    return pd.DataFrame([{
        "model": config["model"], "tag": config["tag"], "val_dice": b.val_dice, "val_iou": b.val_iou, "val_loss": b.val_loss, "train_dice": b.train_dice,
        "best_epoch": int(b.epoch), "epochs_run": int(history.epoch.max()), "minutes": round(history.seconds.sum() / 60, 1),
        "params_m": round(n_params / 1e6, 1), "lr": config["lr"], "bs": config["bs"], "size": config["size"]}])


def write_config(path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=1))
