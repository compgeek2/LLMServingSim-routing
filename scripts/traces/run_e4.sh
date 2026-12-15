#!/bin/bash
# E4: high concurrency + mixed output lengths, on the 2x-straggler cluster.
# LEAST vs EFT with no / predicted / true (oracle) output lengths.
# Run INSIDE the container, from /app/LLMServingSim:
#   nohup bash scripts/traces/run_e4.sh > results/e4.log 2>&1 &
# Finished runs are skipped, so it is safe to restart. Seed 0 runs first.
PARALLEL=${PARALLEL:-6}
mkdir -p results/E4

jobs_file=$(mktemp)
for seed in 0 1; do
  for wl in sharegpt mixed; do
    for r in 16 32 64; do
      echo "${wl}_r${r}_s${seed} LEAST" >> "$jobs_file"
      echo "${wl}_r${r}_s${seed} EFT" >> "$jobs_file"
      echo "${wl}_r${r}_s${seed}_pred EFT" >> "$jobs_file"
      echo "${wl}_r${r}_s${seed}_oracle EFT" >> "$jobs_file"
    done
  done
done

run_one() {
  trace=$1; policy=$2
  out="results/E4/${trace}_sd2.0_${policy}.csv"
  [ -s "$out" ] && { echo "skip $out"; return; }
  start=$(date +%s)
  if python -m serving --cluster-config configs/cluster/straggler_4x_rtxpro6000_sd2.0.json \
       --block-size 16 --dataset "workloads/final/${trace}.jsonl" \
       --output "$out.tmp" --num-reqs 1000000 --request-routing-policy "$policy" \
       > "results/E4/${trace}_sd2.0_${policy}.log" 2>&1; then
    mv "$out.tmp" "$out"
    echo "done $out in $(( $(date +%s) - start ))s"
  else
    echo "FAILED $out (see .log)"
  fi
}
export -f run_one

echo "$(wc -l < "$jobs_file") jobs, $PARALLEL at a time, started $(date)"
xargs -P "$PARALLEL" -L 1 bash -c 'run_one $0 $1' < "$jobs_file"
echo "all finished $(date)"
rm -f "$jobs_file"
