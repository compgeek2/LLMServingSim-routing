#!/bin/bash
# Convert the held-out (evaluation) programs into simulator traces for every
# arrival rate and seed. Run on the HOST with the venv active, from
# ~/cs2430/LLMServingSim:   bash scripts/traces/make_traces.sh
set -euo pipefail
LOGS=../traces/logs
OUT=workloads/final

for seed in 0 1; do
  # LATS: held-out questions 20-39 (questions 0-19 train the predictor)
  for rate in 0.1 0.2 0.4 0.8; do
    python scripts/traces/convert_traces.py --logs "$LOGS/lats_calls_*.jsonl" \
      --task-range 20 39 --rate $rate --seed $seed --out $OUT/lats_r${rate}_s${seed}.jsonl
  done
  # ShareGPT: held-out conversations 150-299 (0-149 train the predictor)
  for rate in 1 2 4 8; do
    python scripts/traces/convert_traces.py --logs "$LOGS/sharegpt_calls.jsonl" \
      --task-range 150 299 --rate $rate --seed $seed --out $OUT/sharegpt_r${rate}_s${seed}.jsonl
  done
done
ls -lh $OUT
