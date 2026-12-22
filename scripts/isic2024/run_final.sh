#!/usr/bin/env bash
# Этап 3: тест открывается один раз для заранее выбранных конфигураций (selection.json), затем итог.
cd "$(dirname "$0")/../.."
EXP="${ISIC_EXPERIMENT:-exp2_seed7}"; export ISIC_EXPERIMENT="$EXP"
LOG="logs/isic2024/$EXP"; mkdir -p "$LOG"
RUNS=$(python3 -c "import json; print(' '.join(json.load(open('reports/isic2024/$EXP/selection.json'))['test_runs']))")
for r in $RUNS; do
  uv run python scripts/isic2024/predict_test.py --run "$r" > "$LOG/predict_test_$r.log" 2>&1
done
uv run python scripts/isic2024/finalize.py --stage test > "$LOG/finalize_test.log" 2>&1
