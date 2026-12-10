# ISIC 2018 (Task 1, сегментация): эксперимент из консоли

Код — `src/yp_med_image_analysis/isic2018/`, общие пути — `common/paths.py`. Скрипты здесь тонкие: разбирают аргументы и вызывают пакет.
Результаты агрегирует `notebooks/isic2018/ML.ipynb` (собирается `build_ml_notebook.py`, как `notebooks/isic2024/ML.ipynb`).

**Данные:** `data/raw/task_1_2_2018/` (папки `*Training_Input` и `*Training_GroundTruth`, любая вложенность; Kaggle
`tschandl/isic2018-challenge-task1-data-segmentation`). При первом запуске снимки один раз уменьшаются до 256×256 и кэшируются
в `data/processed/isic2018/cache_256_*.npy` (дальше обучение не декодирует JPEG).

**Эксперимент = имя:** переменная окружения `ISIC_EXPERIMENT` (по умолчанию `exp1_seed42`) выбирает сплит, папки отчётов, весов и логов.
Новый сплит: `ISIC_EXPERIMENT=exp2_seed7 uv run python scripts/isic2018/make_splits.py --seed 7`.

## Шаги

| Шаг | Команда | Что получается |
|---|---|---|
| 1. Сплит 70/15/15 | `uv run python scripts/isic2018/make_splits.py` | `data/processed/isic2018/splits_<эксп>.csv` |
| 2. Первые модели | `bash scripts/isic2018/run_baselines.sh` | 4 модели по умолчанию |
| 3. Подбор lr у лучших `TOP=2` моделей | `bash scripts/isic2018/run_tuning.sh` | вариант `_lr2` (lr в 2 раза больше; `VARIANTS="lr2 lr05"` добавит `_lr05`) |
| 3б. Больше эпох у топ-2 | `bash scripts/isic2018/run_longer.sh` | вариант `_ep40` (до 40 эпох, ранняя остановка остаётся) |
| 4. Выбор по val | `uv run python scripts/isic2018/finalize.py --stage select` | `selection.json` (правила: `isic2018/select.py`) |
| 5. Тест (один раз) | `bash scripts/isic2018/run_final.sh` | `test_<модель>.csv`, `test_metrics.csv`, `boot_test_deltas.csv`, `test_access.log` |
| 6. Отчёт | `uv run python scripts/isic2018/build_ml_notebook.py && uv run jupyter nbconvert --to notebook --execute --inplace notebooks/isic2018/ML.ipynb` | `notebooks/isic2018/ML.ipynb` |

Эпох не больше 20 (`EPOCHS=...` меняет), ранняя остановка по val Dice — 5 эпох без улучшения (`PATIENCE=...`).

Одна модель вручную: `uv run python scripts/isic2018/train_seg.py --model unet --bs 8 --amp` (модели: `unet`, `attention_unet`,
`transunet`, `swin_unet`; `--tag _x --lr-mult 0.5` — вариант с другим lr). Готовые запуски пропускаются, прерванный продолжается с `last.pt`.

## Видеопамять (замер на RTX 2060, 6 ГБ, вход 256×256)

| Модель | fp32, bs 8 | fp16 (`--amp`), bs 8 |
|---|---|---|
| U-Net | 3,6 ГБ | 1,9 ГБ |
| Attention U-Net | 4,2 ГБ | 2,2 ГБ |
| TransUNet (упрощённая) | 3,5 ГБ | 3,0 ГБ |
| Swin-UNet | не помещается | не помещается; bs 2 — 2,9 ГБ, bs 1 — 1,9 ГБ |

Поэтому `run_*.sh` по умолчанию включают fp16 и учат Swin-UNet с `SWIN_BS=2` (на большей карте — `SWIN_BS=8`). `AMP=""` возвращает fp32.

## Куда что попадает

```
data/raw/task_1_2_2018/                          # сырые данные (в git не попадают)
data/processed/isic2018/splits_<эксп>.csv        # сплит
data/processed/isic2018/cache_256_*.npy          # кэш уменьшенных снимков
reports/isic2018/<эксп>/history_/metrics_<модель>.csv, selection.json, test_metrics.csv   # маленькие результаты, коммитятся
reports/isic2018/<эксп>/runs/<модель>/config.json, test_<модель>.csv                     # по правилам .gitignore не коммитятся
models/isic2018/<эксп>/<модель>/best.pt, last.pt # веса (в git не попадают)
logs/isic2018/<эксп>/                            # логи (в git не попадают)
```

## Время (RTX 2060, fp16, оценка)

Эпоха ≈ 63 с U-Net, 61 с Attention U-Net, 42 с TransUNet, 117 с Swin-UNet (bs 2). Этап 1 при 20 эпохах ≈ 1,6 ч (с ранней остановкой меньше),
этап 2 (2 модели × 1 вариант) ≈ 0,7–1 ч, тест и отчёт — несколько минут: всего ≈ 2,5 ч.
