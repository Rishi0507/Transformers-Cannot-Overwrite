#!/usr/bin/env bash
# Phase 0 retrofit pilot on one GPU: base and thinking baselines (K4), then LoRA-only vs typed gates (K1).
# Usage: bash experiments/run_retrofit_pilot.sh [model] [out_dir] [seed]
set -euo pipefail
M=${1:-Qwen/Qwen3-0.6B}
OUT=${2:-results/retrofit/qwen3-0.6b}
SEED=${3:-0}
mkdir -p "$OUT"
[ -f "$OUT/base_eval.json" ] || python experiments/pillm_eval.py --model "$M" --method base --out "$OUT/base_eval.json"
[ -f "$OUT/base_thinking_eval.json" ] || python experiments/pillm_eval.py --model "$M" --method base --thinking \
  --max-tokens 8192 --per-level 4 --max-new 4096 --out "$OUT/base_thinking_eval.json"
for m in lora gates; do
  [ -f "$OUT/${m}_s$SEED.json" ] || python experiments/retrofit_train.py --model "$M" --method $m --seed "$SEED" \
    --out "$OUT/${m}_s$SEED.json"
  [ -f "$OUT/${m}_s${SEED}_eval.json" ] || python experiments/pillm_eval.py --model "$M" --method $m \
    --weights "$OUT/${m}_s$SEED.pt" --out "$OUT/${m}_s${SEED}_eval.json"
done
