#!/usr/bin/env bash
# Эксперимент 2, этап 1: первые модели (гиперпараметры по умолчанию), 5 фолдов CV, 224 px. Тест не считается.
cd "$(dirname "$0")/../.."
EXP="${ISIC_EXPERIMENT:-exp2_seed7}"; export ISIC_EXPERIMENT="$EXP"
LOG="logs/isic2024/$EXP"; mkdir -p "$LOG"
for m in resnet50 effnetv2s swin_t; do
  uv run python scripts/isic2024/train_cnn.py --model "$m" --size 224 > "$LOG/train_${m}_224.log" 2>&1
done
