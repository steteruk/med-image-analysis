"""Строит и сохраняет сплит train/val/test (data/processed/isic2018/splits_<эксперимент>.csv; эксперимент = переменная ISIC_EXPERIMENT).

    uv run python scripts/isic2018/make_splits.py [--seed 42] [--val-frac 0.15 --test-frac 0.15]
    ISIC_EXPERIMENT=exp2_seed7 uv run python scripts/isic2018/make_splits.py --seed 7    # другой сплит = другой эксперимент
"""
import argparse

from yp_med_image_analysis.isic2018.cv import SEED, check_no_leak, make_splits, save_splits, split_report
from yp_med_image_analysis.isic2018.data import EXPERIMENT, load_index

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=SEED)
ap.add_argument("--val-frac", type=float, default=0.15)
ap.add_argument("--test-frac", type=float, default=0.15)
a = ap.parse_args()

df = load_index()
split = make_splits(df, a.seed, a.val_frac, a.test_frac)
check_no_leak(df, split)
print(f"эксперимент {EXPERIMENT}, seed {a.seed}; сохранено:", save_splits(df, split))
print(split_report(df, split))
