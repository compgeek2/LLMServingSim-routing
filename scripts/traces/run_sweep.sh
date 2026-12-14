#!/bin/bash
# Overnight sweep for E1 (routers x arrival rates) and E2 (straggler severity).
# Run INSIDE the simulator container, from /app/LLMServingSim:
#   nohup bash scripts/traces/run_sweep.sh > results/sweep.log 2>&1 &
# Finished runs are skipped, so it is safe to restart after a crash.
PARALLEL=${PARALLEL:-6}
mkdir -p results/E1 results/E2

jobs_file=$(mktemp)
for seed in 0 1; do
  # E1: all routers, every arrival rate, 2x straggler
  for p in RR LEAST AGENTIX LLMD EFT; do
    for r in 0.1 0.2 0.4 0.8; do
      echo "E1 lats_r${r}_s${seed} 2.0 $p" >> "$jobs_file"
    done
    for r in 1 2 4 8; do
      echo "E1 sharegpt_r${r}_s${seed} 2.0 $p" >> "$jobs_file"
    done
  done
  # E2: LEAST vs EFT, each slowdown, one middle rate (2.0 is shared with E1)
  for p in LEAST EFT; do
    for sd in 1.0 1.5 3.0; do
      echo "E2 lats_r0.2_s${seed} $sd $p" >> "$jobs_file"
      echo "E2 sharegpt_r2_s${seed} $sd $p" >> "$jobs_file"
    done
  done
done

run_one() {
  exp=$1; trace=$2; sd=$3; policy=$4
  out="results/$exp/${trace}_sd${sd}_${policy}.csv"
  [ -s "$out" ] && { echo "skip $out"; return; }
  start=$(date +%s)
  if python -m serving --cluster-config "configs/cluster/straggler_4x_rtxpro6000_sd${sd}.json" \
       --block-size 16 --dataset "workloads/final/${trace}.jsonl" \
       --output "$out.tmp" --num-reqs 1000000 --request-routing-policy "$policy" \
       > "results/$exp/${trace}_sd${sd}_${policy}.log" 2>&1; then
    mv "$out.tmp" "$out"
    echo "done $out in $(( $(date +%s) - start ))s"
  else
    echo "FAILED $out (see .log)"
  fi
}
export -f run_one

echo "$(wc -l < "$jobs_file") jobs, $PARALLEL at a time, started $(date)"
xargs -P "$PARALLEL" -L 1 bash -c 'run_one $0 $1 $2 $3' < "$jobs_file"
echo "all finished $(date)"
rm -f "$jobs_file"
