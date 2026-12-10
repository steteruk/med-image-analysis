#!/usr/bin/env bash
# Этап 2б: те же лучшие TOP архитектуры с большим числом эпох (по умолчанию 40, тег _ep40; остальное как в baseline: lr, батч, fp16).
# Зачем: после этапа 1 val Dice у лучших моделей рос до последней эпохи (модели недоучены). Тест не считается.
# Запускать до finalize.py --stage select и до открытия теста: число эпох — ещё один гиперпараметр, выбираемый по val.
cd "$(dirname "$0")/../.."
EXP="${ISIC_EXPERIMENT:-exp1_seed42}"; export ISIC_EXPERIMENT="$EXP"
LOG="logs/isic2018/$EXP"; mkdir -p "$LOG"
BS="${BS:-8}"; SWIN_BS="${SWIN_BS:-2}"; EPOCHS="${EPOCHS:-40}"; PATIENCE="${PATIENCE:-5}"; AMP="${AMP---amp}"; TOP="${TOP:-2}"
MODELS=$(uv run python scripts/isic2018/finalize.py --stage top --top "$TOP") || exit 1
echo "$EPOCHS эпох для: $MODELS"
for m in $MODELS; do
  bs="$BS"; [ "$m" = swin_unet ] && bs="$SWIN_BS"
  uv run python scripts/isic2018/train_seg.py --model "$m" --bs "$bs" --epochs "$EPOCHS" --patience "$PATIENCE" $AMP --tag "_ep$EPOCHS" > "$LOG/train_${m}_256_ep$EPOCHS.log" 2>&1
done
