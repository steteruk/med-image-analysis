#!/usr/bin/env bash
# Проверка на новом сплите (exp3_seed11, тест без пациентов прежнего теста): фиксированный рецепт, без выбора конфигураций.
# Сплит создаётся заранее: ISIC_EXPERIMENT=exp3_seed11 uv run python scripts/isic2024/make_splits.py --seed 11 \
#     --avoid-test-of data/processed/isic2024/splits_exp2_seed7.csv
cd "$(dirname "$0")/../.."
EXP="${ISIC_EXPERIMENT:-exp3_seed11}"; export ISIC_EXPERIMENT="$EXP"
LOG="logs/isic2024/$EXP"; mkdir -p "$LOG"
uv run python scripts/isic2024/train_cnn.py --model swin_t --size 224 --tag _lr05 --lr-mult 0.5 > "$LOG/train_swin_t_224_lr05.log" 2>&1
uv run python scripts/isic2024/predict_test.py --run swin_t_224_lr05 > "$LOG/predict_test_swin_t_224_lr05.log" 2>&1
