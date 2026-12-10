"""Dataset и аугментации для сегментации ISIC 2018 (поверх кэша уменьшенных снимков из data.load_arrays).

Аугментации — те же, что были в исходном ML.ipynb (albumentations): flip, rot90, сдвиг/масштаб/поворот, яркость/контраст;
написаны на cv2/numpy, чтобы не тянуть лишнюю зависимость. Случайность — модуль `random` (PyTorch сам сидирует его в воркерах).
"""
import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

cv2.setNumThreads(0)  # параллелизм — на уровне процессов DataLoader
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255


def _shift_scale_rotate(img: np.ndarray, mask: np.ndarray, shift=0.1, scale=0.1, rotate=15.0):
    h, w = mask.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-rotate, rotate), 1 + random.uniform(-scale, scale))
    m[:, 2] += (random.uniform(-shift, shift) * w, random.uniform(-shift, shift) * h)
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    return img, mask


def augment(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """img uint8 [H,W,3], mask uint8 [H,W] -> то же. Флипы и rot90 (поражения без ориентации), ShiftScaleRotate, яркость/контраст."""
    if random.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    if random.random() < 0.5:
        img, mask = img[::-1], mask[::-1]
    if random.random() < 0.5:
        k = random.randint(0, 3)
        img, mask = np.rot90(img, k), np.rot90(mask, k)
    img, mask = np.ascontiguousarray(img), np.ascontiguousarray(mask)
    if random.random() < 0.5:
        img, mask = _shift_scale_rotate(img, mask)
    if random.random() < 0.5:
        alpha, beta = 1 + random.uniform(-0.2, 0.2), random.uniform(-0.2, 0.2) * 255
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return img, mask


class ISICSegmentationDataset(Dataset):
    """Элемент i = пара снимок/маска строки rows[i] кэша. Возвращает (float32 [3,H,W] с нормировкой ImageNet, float32 [1,H,W] {0,1})."""

    def __init__(self, images, masks, rows, train: bool = False):
        self.images, self.masks, self.rows, self.train = images, masks, np.asarray(rows), train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img, mask = np.array(self.images[r]), np.array(self.masks[r])
        if self.train:
            img, mask = augment(img, mask)
        x = ((img.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)


def denormalize(x: torch.Tensor) -> np.ndarray:
    """Нормированный батч [B,3,H,W] -> float [B,H,W,3] в 0..1 для показа."""
    img = x.detach().cpu().numpy().transpose(0, 2, 3, 1) * (STD / 255) + MEAN / 255
    return np.clip(img, 0, 1)


def make_loader(ds: Dataset, bs: int, shuffle: bool, workers: int = 4, seed: int = 0) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, generator=g, drop_last=False,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)
