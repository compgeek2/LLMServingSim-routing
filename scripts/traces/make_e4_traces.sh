#!/bin/bash
# E4 traces: high concurrency with mixed output lengths.
#   sharegpt_r{R}_s{S}  held-out ShareGPT conversations (150 programs)
#   mixed_r{R}_s{S}     held-out LATS (20) + ShareGPT (150) programs interleaved,
#                       so ~100-token and ~500-1000-token calls compete
# at 16 / 32 / 64 programs per second (most programs arrive within seconds),
# each with no lengths, predicted lengths (_pred) and true lengths (_oracle).
# Run on the HOST with the venv active, from ~/cs2430/LLMServingSim.
set -euo pipefail
LOGS=../traces/logs
OUT=workloads/final

for seed in 0 1; do
  for rate in 16 32 64; do
    for kind in none pred oracle; do
      if [ "$kind" = none ]; then P=""; SUF=""; else P="--predictions predictor/predictions_${kind}.jsonl"; SUF="_${kind}"; fi
      python scripts/traces/convert_traces.py --logs "$LOGS/sharegpt_calls.jsonl" \
        --heldout --rate $rate --seed $seed $P --out $OUT/sharegpt_r${rate}_s${seed}${SUF}.jsonl
      python scripts/traces/convert_traces.py --logs "$LOGS/lats_calls_*.jsonl" "$LOGS/sharegpt_calls.jsonl" \
        --heldout --rate $rate --seed $seed $P --out $OUT/mixed_r${rate}_s${seed}${SUF}.jsonl
    done
  done
done
ls $OUT | grep -c -E "^(sharegpt|mixed)_r(16|32|64)_"
