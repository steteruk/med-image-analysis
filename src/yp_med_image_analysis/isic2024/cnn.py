"""Обучение картиночных бейзлайнов ISIC 2024. Картинки декодируются из исходных JPEG «на лету» в процессах DataLoader
(кропы мелкие, ~8 КБ: все 3 ГБ помещаются в кэш страниц ОЗУ), ресайз до size×size как INTER_AREA."""
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..common.cnn import MODELS, augment, build_model, predict_loader, to_input  # noqa: F401
from .cv import load_splits
from .data import ID, RAW_DIR, TARGET

cv2.setNumThreads(0)  # параллелизм — на уровне процессов DataLoader
IMG_DIR = RAW_DIR / "train-image" / "image"
TEST = -1  # метка теста в колонке fold


def load_index() -> pd.DataFrame:
    """isic_id, patient_id, target, fold (-1 = тест 20 %), порядок = порядок train-metadata.csv."""
    return load_splits()


class Jpegs(Dataset):
    """Элемент i = снимок строки i индекса (глобальный номер). Возвращает (uint8 [H,W,3], target)."""

    def __init__(self, idx: pd.DataFrame, size: int):
        self.ids, self.y, self.size = idx[ID].to_numpy(), idx[TARGET].to_numpy(), size

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        im = cv2.cvtColor(cv2.imread(str(IMG_DIR / f"{self.ids[i]}.jpg"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(cv2.resize(im, (self.size, self.size), interpolation=cv2.INTER_AREA)), int(self.y[i])


class EpochBatches:
    """Батч-сэмплер: каждую эпоху все positives + `neg_ratio`× свежих случайных negatives из ВСЕХ обучающих строк."""

    def __init__(self, pos, neg, neg_ratio, bs, seed):
        self.pos, self.neg, self.k, self.bs, self.rng = pos, neg, neg_ratio, bs, np.random.default_rng(seed)

    def __len__(self):
        return len(self.pos) * (1 + self.k) // self.bs

    def __iter__(self):
        ids = np.concatenate([self.pos, self.rng.choice(self.neg, len(self.pos) * self.k, replace=False)])
        self.rng.shuffle(ids)
        for i in range(len(self)):
            yield ids[i * self.bs : (i + 1) * self.bs].tolist()


def eval_loader(ds, rows, bs, workers):
    chunks = [rows[i : i + bs].tolist() for i in range(0, len(rows), bs)]
    return DataLoader(ds, batch_sampler=chunks, num_workers=workers, pin_memory=True, prefetch_factor=4)


def train_fold(name, idx, fold, size=224, epochs=20, bs=32, neg_ratio=20, seed=0, log=print, max_eval=None, workers=5,
               lr_mult=1.0, wd=1e-2, strong_aug=False, with_test=False, ckpt=None):
    """Учит на всех CV-фолдах кроме `fold` и возвращает (оценки fold, оценки теста или None).

    Тест (20 %) в обучении и выборе не участвует. По умолчанию он и не считается (with_test=False): веса фолда
    сохраняются в `ckpt`, а предсказания на тесте строит predict_test.py один раз, в самом конце эксперимента."""
    dev = torch.device("cuda")
    torch.manual_seed(seed); np.random.seed(seed)
    tr = idx.index[(idx.fold != fold) & (idx.fold != TEST)].to_numpy()
    va = idx.index[idx.fold == fold].to_numpy()
    te = idx.index[idx.fold == TEST].to_numpy()
    if max_eval:  # только для дымового прогона
        va, te = va[:max_eval], te[:max_eval]
    y = idx[TARGET].to_numpy()
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    ds = Jpegs(idx, size)

    model, lr = build_model(name, size)
    lr *= lr_mult
    model = model.to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sampler = EpochBatches(pos, neg, neg_ratio, bs, seed)
    steps = len(sampler)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=workers, persistent_workers=True, pin_memory=True,
                        prefetch_factor=4)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        loss_sum = 0.0
        for xb, yb in loader:
            xb = to_input(xb, dev); yb = yb.float().to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logit = model(augment(xb, strong_aug)).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logit.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            loss_sum += loss.item()
        log(f"  fold {fold} ep {ep+1}/{epochs} loss {loss_sum/steps:.4f} t={time.time()-t0:.0f}s "
            f"mem={torch.cuda.max_memory_allocated()/2**30:.1f}GB")
    del loader
    t1 = time.time()
    s_va = predict_loader(model, eval_loader(ds, va, 128, workers), dev)
    s_te = predict_loader(model, eval_loader(ds, te, 128, workers), dev) if with_test else None
    log(f"  fold {fold}: инференс {len(va)}{f'+{len(te)}' if with_test else ''} снимков за {time.time()-t1:.0f}s")
    if ckpt is not None:
        torch.save(model.state_dict(), ckpt)
    del model, opt
    torch.cuda.empty_cache()
    val = pd.DataFrame({"isic_id": idx.isic_id[va].to_numpy(), "fold": fold, "score": s_va, "target": y[va]})
    test = pd.DataFrame({"isic_id": idx.isic_id[te].to_numpy(), "score": s_te}) if with_test else None
    return val, test
