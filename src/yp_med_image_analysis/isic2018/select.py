"""Правила выбора — зафиксированы ДО появления результатов эксперимента.

Всё решается только по val (15 %); test (15 %) открывается один раз, после выбора.

1. Кандидаты — все обученные конфигурации: 4 архитектуры по умолчанию + варианты подбора lr (_lr05, при желании _lr2) у лучших
   TOP (по умолчанию 2) архитектур: подбирать lr у заведомо отстающей модели не имеет смысла (`top_models`, run_tuning.sh).
2. Для каждой архитектуры отдельно: «по умолчанию → лучший вариант» (по val Dice).
3. Лучшая модель вообще = максимум val Dice (на лучшей эпохе) среди всех кандидатов.
4. На test идут: все модели по умолчанию, лучший вариант каждой архитектуры, лучшая вообще.
"""
import pandas as pd

from .data import REPORTS_DIR


def val_table(names: list[str]) -> pd.DataFrame:
    """Строки metrics_<имя>.csv (метрики на лучшей по val Dice эпохе), индекс — имя запуска."""
    return pd.concat({n: pd.read_csv(REPORTS_DIR / f"metrics_{n}.csv", keep_default_na=False).iloc[0] for n in names}, axis=1).T


def select_max_dice(names: list[str]) -> str:
    return val_table(names).val_dice.astype(float).idxmax()


def top_models(k: int = 2) -> list[str]:
    """Архитектуры с наибольшим val Dice среди запусков «по умолчанию» (tag == ''); по ним run_tuning.sh подбирает lr."""
    names = [p.stem[len("metrics_"):] for p in REPORTS_DIR.glob("metrics_*.csv")]
    t = val_table(names)
    t = t[t.tag == ""].assign(val_dice=lambda d: d.val_dice.astype(float)).sort_values("val_dice", ascending=False)
    return t.model.tolist()[:k]
