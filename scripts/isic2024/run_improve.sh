#!/usr/bin/env bash
# Эксперимент 2, этап 2: улучшение каждой из трёх сетей одним и тем же рецептом, по одному изменению за раз:
#   _aug  — «работа с данными»: сильная аугментация (любой поворот, масштаб ±15 %, цветовой баланс);
#   _lr05 — «гиперпараметры»: learning rate в 2 раза меньше.
# Ждёт окончания run_baselines.sh (GPU один). Тест не считается.
cd "$(dirname "$0")/../.."
EXP="${ISIC_EXPERIMENT:-exp2_seed7}"; export ISIC_EXPERIMENT="$EXP"
LOG="logs/isic2024/$EXP"; mkdir -p "$LOG"
while pgrep -f '[r]un_baselines.sh' > /dev/null; do sleep 60; done
for m in resnet50 effnetv2s swin_t; do
  uv run python scripts/isic2024/train_cnn.py --model "$m" --size 224 --tag _aug --strong-aug > "$LOG/train_${m}_224_aug.log" 2>&1
  uv run python scripts/isic2024/train_cnn.py --model "$m" --size 224 --tag _lr05 --lr-mult 0.5 > "$LOG/train_${m}_224_lr05.log" 2>&1
done
