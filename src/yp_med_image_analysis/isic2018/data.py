"""ISIC 2018, Task 1 (сегментация поражений кожи): пути, поиск файлов датасета, индекс и кэш уменьшенных снимков.

Снимки ISIC 2018 большие (до ~6000×4000), а модели работают с size×size. Поэтому один раз уменьшаем все пары (снимок, маска)
до size×size и кладём в два .npy (data/processed/isic2018/cache_<size>_*.npy): дальше обучение не декодирует JPEG.
"""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..common.paths import LOGS_ROOT, MODELS_ROOT, PROCESSED_ROOT, RAW_ROOT, REPORTS_ROOT, ROOT  # noqa: F401

NAME = "isic2018"
RAW_DIR = RAW_ROOT / "task_1_2_2018"
PROCESSED_DIR = PROCESSED_ROOT / NAME
# Один эксперимент = одно имя: свой сплит, свои отчёты, веса и логи. Выбирается переменной ISIC_EXPERIMENT (как в isic2024).
EXPERIMENT = os.environ.get("ISIC_EXPERIMENT", "exp1_seed42")
REPORTS_STUDY = REPORTS_ROOT / NAME                    # отчёты всех экспериментов исследования
REPORTS_DIR = REPORTS_STUDY / EXPERIMENT               # history_/metrics_/test_<модель>.csv, selection.json, runs/<модель>/config.json
MODELS_DIR = MODELS_ROOT / NAME / EXPERIMENT           # веса: <модель>/best.pt, last.pt
LOGS_DIR = LOGS_ROOT / NAME / EXPERIMENT
SPLITS_FILE = PROCESSED_DIR / f"splits_{EXPERIMENT}.csv"

ID = "image_id"
SPLIT = "split"
TRAIN, VAL, TEST = "train", "val", "test"
MASK_SUFFIX = "_segmentation.png"


def find_dataset_dirs(base: Path | None = None) -> tuple[Path, Path]:
    """Папки *Training_Input и *Training_GroundTruth (любой вложенности, как их кладут официальный архив и Kaggle)."""
    base = base or RAW_DIR
    best_img = best_mask = None
    n_img_best = n_mask_best = 0
    for root, _dirs, files in os.walk(base):
        name = Path(root).name
        if name.endswith("Training_Input"):
            n = sum(f.lower().endswith((".jpg", ".jpeg")) for f in files)
            if n > n_img_best:
                best_img, n_img_best = Path(root), n
        elif name.endswith("Training_GroundTruth"):
            n = sum(f.lower().endswith(".png") for f in files)
            if n > n_mask_best:
                best_mask, n_mask_best = Path(root), n
    if best_img is None or best_mask is None:
        raise FileNotFoundError(
            f"В {base} нет папок *Training_Input и *Training_GroundTruth. Положите туда ISIC 2018 Task 1 "
            "(kaggle: tschandl/isic2018-challenge-task1-data-segmentation)")
    return best_img, best_mask


def load_index(base: Path | None = None) -> pd.DataFrame:
    """image_id, image_path, mask_path для всех снимков с маской; порядок = сортировка по image_id (он же порядок кэша)."""
    img_dir, mask_dir = find_dataset_dirs(base)
    rows = []
    for p in sorted(img_dir.glob("*.jp*g")):
        m = mask_dir / f"{p.stem}{MASK_SUFFIX}"
        if m.exists():
            rows.append({ID: p.stem, "image_path": str(p), "mask_path": str(m)})
    return pd.DataFrame(rows)


# ---- кэш уменьшенных снимков ------------------------------------------------------------------------------------------
def cache_paths(size: int) -> tuple[Path, Path, Path]:
    return (PROCESSED_DIR / f"cache_{size}_images.npy", PROCESSED_DIR / f"cache_{size}_masks.npy",
            PROCESSED_DIR / f"cache_{size}_ids.csv")


def _read_pair(image_path: str, mask_path: str, size: int) -> tuple[np.ndarray, np.ndarray]:
    img = cv2.cvtColor(cv2.imread(image_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    mask = (cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)  # бинаризуем в полном разрешении
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA) >= 0.5
    return img, mask.astype(np.uint8)


def build_cache(size: int, workers: int = 8, log=print) -> None:
    """Уменьшает все пары до size×size: images uint8 [N,size,size,3], masks uint8 {0,1} [N,size,size]."""
    index = load_index()
    f_img, f_mask, f_ids = cache_paths(size)
    f_img.parent.mkdir(parents=True, exist_ok=True)
    log(f"кэш {size}x{size}: {len(index)} снимков, читаю JPEG/PNG (один раз)...")
    tmp_img, tmp_mask = f_img.with_name(f_img.name + ".tmp"), f_mask.with_name(f_mask.name + ".tmp")
    images = np.lib.format.open_memmap(tmp_img, mode="w+", dtype=np.uint8, shape=(len(index), size, size, 3))
    masks = np.lib.format.open_memmap(tmp_mask, mode="w+", dtype=np.uint8, shape=(len(index), size, size))

    def work(i):
        images[i], masks[i] = _read_pair(index.image_path[i], index.mask_path[i], size)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, range(len(index))))
    images.flush(); masks.flush(); del images, masks
    os.replace(tmp_img, f_img); os.replace(tmp_mask, f_mask)
    index[[ID]].to_csv(f_ids, index=False)  # ids пишем последними: наличие файла = кэш готов
    log(f"кэш сохранён: {f_img.parent}")


def load_arrays(size: int, log=print) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(image_id, images, masks) в порядке load_index(); images/masks открыты как memmap. Кэш строится при первом обращении."""
    f_img, f_mask, f_ids = cache_paths(size)
    ids_now = load_index()[ID].tolist()
    if not (f_img.exists() and f_mask.exists() and f_ids.exists()) or pd.read_csv(f_ids)[ID].tolist() != ids_now:
        build_cache(size, log=log)
    return ids_now, np.load(f_img, mmap_mode="r"), np.load(f_mask, mmap_mode="r")
