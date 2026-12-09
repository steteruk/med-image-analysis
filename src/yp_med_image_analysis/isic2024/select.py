"""Правила выбора и объединения — зафиксированы 2026-12-08 ДО появления результатов эксперимента 2.

Всё решается только по CV обучающей части (80 %); тест (20 %) открывается один раз, после выбора.

1. Картинки: кандидаты — все обученные конфигурации (3 сети × {по умолчанию, _aug, _lr05}). Лучшая = максимум
   средней по 5 фолдам pAUC (при TPR >= 80 %).
2. Таблица: кандидаты — LightGBM по умолчанию (raw), лучший набор данных из поиска, победитель поиска гиперпараметров.
   Все пересчитываются на одних и тех же 4 seed; лучшая = максимум средней pAUC.
3. Объединение лучшей картинки и лучшей таблицы: blend (среднее рангов, веса 0.5/0.5) или stack (LightGBM по признакам +
   OOF-оценка сети). Берём stack, только если его средняя CV pAUC выше blend более чем на 0.002; иначе blend.
4. Для каждой из 4 моделей отдельно показываем «по умолчанию → лучший вариант (по CV)»; модели друг с другом при этом
   не отбираются, кроме шагов 1-2 (по одной лучшей на картинки и на таблицу).
"""
import pandas as pd

from .data import REPORTS_DIR

STACK_MARGIN = 0.002


def cv_table(names: list[str]) -> pd.DataFrame:
    """Средние и std метрик по фолдам для metrics_<имя>.csv."""
    rows = {}
    for n in names:
        m = pd.read_csv(REPORTS_DIR / f"metrics_{n}.csv", index_col=0)
        rows[n] = {f"{c}_{s}": getattr(m[c], s)() for c in ("pauc", "roc_auc", "pr_auc", "sens@spec95", "f1", "sensitivity")
                   for s in ("mean", "std")}
    return pd.DataFrame(rows).T


def select_max_pauc(names: list[str]) -> str:
    return cv_table(names).pauc_mean.idxmax()
