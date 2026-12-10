#!/usr/bin/env bash
# Этап 2: подбор learning rate. Подбираем только у лучших TOP архитектур по val Dice после этапа 1 (по умолчанию 2): у отстающей
# модели подбор не меняет вывода, а один запуск стоит 0,5-1,5 часа. По умолчанию один вариант на модель:
#   lr2 — learning rate в 2 раза больше (тег _lr2; ставим, когда после этапа 1 модели недоучены: val Dice растёт до последней эпохи);
#   lr05 — в 2 раза меньше (тег _lr05). Обе: VARIANTS="lr2 lr05". Для exp1_seed42 запускалось VARIANTS="lr2".
# Ждёт окончания run_baselines.sh (GPU один). Тест не считается. Размеры батча и fp16 — как в run_baselines.sh.
cd "$(dirname "$0")/../.."
EXP="${ISIC_EXPERIMENT:-exp1_seed42}"; export ISIC_EXPERIMENT="$EXP"
LOG="logs/isic2018/$EXP"; mkdir -p "$LOG"
BS="${BS:-8}"; SWIN_BS="${SWIN_BS:-2}"; EPOCHS="${EPOCHS:-20}"; PATIENCE="${PATIENCE:-5}"; AMP="${AMP---amp}"; TOP="${TOP:-2}"; VARIANTS="${VARIANTS:-lr2}"
while pgrep -f '[r]un_baselines.sh' > /dev/null; do sleep 60; done
MODELS=$(uv run python scripts/isic2018/finalize.py --stage top --top "$TOP") || exit 1
echo "подбор lr для: $MODELS ($VARIANTS)"
for m in $MODELS; do
  bs="$BS"; [ "$m" = swin_unet ] && bs="$SWIN_BS"
  for v in $VARIANTS; do
    case "$v" in lr05) mult=0.5;; lr2) mult=2;; *) echo "неизвестный вариант $v"; exit 1;; esac
    uv run python scripts/isic2018/train_seg.py --model "$m" --bs "$bs" --epochs "$EPOCHS" --patience "$PATIENCE" $AMP --tag "_$v" --lr-mult "$mult" > "$LOG/train_${m}_256_$v.log" 2>&1
  done
done
