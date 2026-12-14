#!/bin/bash
# E3: EFT with predicted vs oracle output lengths, on the 2x-straggler cluster.
# Waits for the E1/E2 sweep (run_sweep.sh) to finish first, so the two never
# compete for memory. Run INSIDE the container, from /app/LLMServingSim:
#   nohup bash scripts/traces/run_e3.sh > results/e3.log 2>&1 &
# Finished runs are skipped, so it is safe to restart.
PARALLEL=${PARALLEL:-6}
mkdir -p results/E3

while ps aux | grep -q "[r]un_sweep.sh"; do sleep 60; done
echo "E1/E2 sweep finished; starting E3 at $(date)"

jobs_file=$(mktemp)
for seed in 0 1; do
  for kind in pred oracle; do
    for r in 0.2 0.8; do echo "lats_r${r}_s${seed}_${kind}" >> "$jobs_file"; done
    for r in 1 2 4 8; do echo "sharegpt_r${r}_s${seed}_${kind}" >> "$jobs_file"; done
  done
done

run_one() {
  trace=$1
  out="results/E3/${trace}_sd2.0_EFT.csv"
  [ -s "$out" ] && { echo "skip $out"; return; }
  start=$(date +%s)
  if python -m serving --cluster-config configs/cluster/straggler_4x_rtxpro6000_sd2.0.json \
       --block-size 16 --dataset "workloads/final/${trace}.jsonl" \
       --output "$out.tmp" --num-reqs 1000000 --request-routing-policy EFT \
       > "results/E3/${trace}_sd2.0_EFT.log" 2>&1; then
    mv "$out.tmp" "$out"
    echo "done $out in $(( $(date +%s) - start ))s"
  else
    echo "FAILED $out (see .log)"
  fi
}
export -f run_one

echo "$(wc -l < "$jobs_file") jobs, $PARALLEL at a time"
xargs -P "$PARALLEL" -L 1 bash -c 'run_one $0' < "$jobs_file"
echo "all finished $(date)"
rm -f "$jobs_file"
