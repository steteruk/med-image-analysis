#!/usr/bin/env bash
# Этап 1: четыре архитектуры (U-Net, Attention U-Net, TransUNet, Swin-UNet), гиперпараметры по умолчанию, 256 px. Тест не считается.
# BS=8 для трёх первых; Swin-UNet с глобальным вниманием на 6 ГБ видеопамяти влезает только при батче 2 (SWIN_BS=2), на большей карте
# поставьте SWIN_BS=8. fp16 включён по умолчанию (AMP="--amp"); AMP="" возвращает fp32 (памяти нужно ~в 2 раза больше).
cd "$(dirname "$0")/../.."
EXP="${ISIC_EXPERIMENT:-exp1_seed42}"; export ISIC_EXPERIMENT="$EXP"
LOG="logs/isic2018/$EXP"; mkdir -p "$LOG"
BS="${BS:-8}"; SWIN_BS="${SWIN_BS:-2}"; EPOCHS="${EPOCHS:-20}"; PATIENCE="${PATIENCE:-5}"; AMP="${AMP---amp}"
for m in unet attention_unet transunet swin_unet; do
  bs="$BS"; [ "$m" = swin_unet ] && bs="$SWIN_BS"
  uv run python scripts/isic2018/train_seg.py --model "$m" --bs "$bs" --epochs "$EPOCHS" --patience "$PATIENCE" $AMP > "$LOG/train_${m}_256.log" 2>&1
done
