#!/bin/bash
# E3 traces: the same held-out programs, rates and seeds as E1, but each call
# carries predicted_len -- from the trained predictor ("pred") or the true bin
# ("oracle"). E1's EFT runs (no predictions in the trace) are the "no info" case.
# Run on the HOST with the venv active, from ~/cs2430/LLMServingSim.
set -euo pipefail
LOGS=../traces/logs
OUT=workloads/final

for seed in 0 1; do
  for kind in pred oracle; do
    P=predictor/predictions_${kind}.jsonl
    # LATS: two rates (its lengths barely vary, so a full sweep adds little)
    for rate in 0.2 0.8; do
      python scripts/traces/convert_traces.py --logs "$LOGS/lats_calls_*.jsonl" \
        --task-range 20 39 --rate $rate --seed $seed --predictions $P \
        --out $OUT/lats_r${rate}_s${seed}_${kind}.jsonl
    done
    # ShareGPT: all four rates (lengths vary, so prediction matters here)
    for rate in 1 2 4 8; do
      python scripts/traces/convert_traces.py --logs "$LOGS/sharegpt_calls.jsonl" \
        --task-range 150 299 --rate $rate --seed $seed --predictions $P \
        --out $OUT/sharegpt_r${rate}_s${seed}_${kind}.jsonl
    done
  done
done
ls $OUT | grep -c -E "_(pred|oracle)\.jsonl"
