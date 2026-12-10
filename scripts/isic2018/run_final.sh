#!/usr/bin/env bash
# Этап 3: тест открывается один раз для заранее выбранных конфигураций (selection.json), затем итог.
# Перед этим: uv run python scripts/isic2018/finalize.py --stage select
cd "$(dirname "$0")/../.."
EXP="${ISIC_EXPERIMENT:-exp1_seed42}"; export ISIC_EXPERIMENT="$EXP"
LOG="logs/isic2018/$EXP"; mkdir -p "$LOG"; AMP="${AMP---amp}"
RUNS=$(python3 -c "import json; print(' '.join(json.load(open('reports/isic2018/$EXP/selection.json'))['test_runs']))")
SWIN_BS="${SWIN_BS:-2}"   # Swin-UNet с глобальным вниманием: батч 8 не влезает на 6 ГБ и при инференсе
for r in $RUNS; do
  bs=8; [[ "$r" == swin_unet* ]] && bs="$SWIN_BS"
  uv run python scripts/isic2018/predict_test.py --run "$r" --bs "$bs" $AMP > "$LOG/predict_test_$r.log" 2>&1
done
uv run python scripts/isic2018/finalize.py --stage test > "$LOG/finalize_test.log" 2>&1
