"""Turn simulator output CSVs into Agentix's program-level token latency.

For each program (session) in a run:
    latency_per_token = (end of its last call - its arrival) / tokens it generated
i.e. the program's end-to-end response time (including tool time) divided by
its output tokens -- Agentix's "program-level token latency" (Sec. 6.2). Our
LATS programs are sequential chains, so end-to-end time is the critical path.

Output tokens come from the trace (authoritative), joined on
(session_id, sub_request_index). Reports avg / P95 / P99 over programs per run,
then averages each setting over seeds.

Run on the HOST (venv), from ~/cs2430/LLMServingSim:
    python scripts/traces/analyze_results.py            # all results/E*/
    python scripts/traces/analyze_results.py --exp E1   # one experiment
Writes results/summary.csv.
"""
import argparse
import collections
import csv
import glob
import json
import os
import re

import numpy as np

NAME = re.compile(r"(?P<trace>.+)_sd(?P<sd>[\d.]+)_(?P<policy>[A-Z]+)\.csv$")
TRACE = re.compile(r"(?P<wl>lats|sharegpt|mixed)_r(?P<rate>[\d.]+)_s(?P<seed>\d+)(?:_(?P<kind>pred|oracle))?$")

_trace_cache = {}


def trace_tokens(trace):
    """(session_id, sub_index) -> output tokens, and session_id -> arrival_ns."""
    if trace not in _trace_cache:
        toks, arrivals = {}, {}
        with open(f"workloads/final/{trace}.jsonl") as f:
            for line in f:
                s = json.loads(line)
                arrivals[s["session_id"]] = s["arrival_time_ns"]
                for i, sub in enumerate(s["sub_requests"]):
                    toks[(s["session_id"], i)] = sub["output_toks"]
        _trace_cache[trace] = (toks, arrivals)
    return _trace_cache[trace]


def program_latencies(path, trace):
    """Per-program token latency (s/token) for one result CSV."""
    toks, arrivals = trace_tokens(trace)
    n_calls = collections.Counter(k[0] for k in toks)
    end = {}
    tokens = collections.Counter()
    calls = collections.Counter()
    events = []                      # (time, +1/-1) per call, for concurrency
    with open(path) as f:
        for row in csv.DictReader(f):
            events += [(int(row["arrival"]), 1), (int(row["end_time"]), -1)]
            sid = row["session_id"]
            if not sid:
                continue
            idx = int(row["sub_request_index"])
            end[sid] = max(end.get(sid, 0), int(row["end_time"]))
            tokens[sid] += toks[(sid, idx)]
            calls[sid] += 1
    lat = [(end[s] - arrivals[s]) / 1e9 / tokens[s] for s in end if tokens[s] > 0]
    complete = sum(calls[s] == n_calls[s] for s in end)
    # Calls in flight across the cluster: time-averaged over the run, and peak.
    events.sort()
    in_flight = peak = 0
    area = 0
    for (t, d), (t_next, _) in zip(events, events[1:] + [events[-1]]):
        in_flight += d
        peak = max(peak, in_flight)
        area += in_flight * (t_next - t)
    span = events[-1][0] - events[0][0]
    conc_avg = area / span if span else 0.0
    return np.array(lat), len(end), complete, len(arrivals), conc_avg, peak


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default="E*", help="E1, E2, E3 or E* (default: all)")
    args = p.parse_args()

    rows = []
    # results/v1_fifo/ holds the first EFT version (placeholder rates, FIFO
    # wait); its runs are labelled EFT_v1 so they can be compared (ablation).
    paths = [(p, "") for p in glob.glob(f"results/{args.exp}/*.csv")]
    paths += [(p, "_v1") for p in glob.glob(f"results/v1_fifo/{args.exp}/*.csv")]
    for path, tag in sorted(paths):
        m = NAME.search(os.path.basename(path))
        t = TRACE.match(m["trace"]) if m else None
        if not t:
            continue
        lat, n_prog, n_complete, n_expected, conc_avg, conc_peak = program_latencies(path, m["trace"])
        rows.append({
            "exp": path.split(os.sep)[-2], "workload": t["wl"], "rate": float(t["rate"]),
            "seed": int(t["seed"]), "slowdown": float(m["sd"]), "policy": m["policy"] + tag,
            "length_info": t["kind"] or "none",
            "programs": n_prog, "complete": n_complete, "expected": n_expected,
            "avg": lat.mean(), "p95": np.percentile(lat, 95), "p99": np.percentile(lat, 99),
            "conc_avg": conc_avg, "conc_peak": conc_peak,
        })

    if not rows:
        print("No finished result CSVs yet.")
        return
    keys = list(rows[0])
    with open("results/summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # Average over seeds and print one line per setting.
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["exp"], r["workload"], r["slowdown"], r["length_info"], r["rate"], r["policy"])].append(r)
    print(f"{'exp':3} {'workload':8} {'sd':>4} {'len':6} {'rate':>5} {'policy':8} "
          f"{'seeds':>5} {'avg':>8} {'p95':>8} {'p99':>8} {'conc':>6} {'peak':>5}  programs done/expected")
    for k in sorted(groups):
        g = groups[k]
        avg, p95, p99, conc, peak = (np.mean([r[x] for r in g])
                                     for x in ("avg", "p95", "p99", "conc_avg", "conc_peak"))
        done = "/".join(f"{r['complete']}/{r['expected']}" for r in g)
        print(f"{k[0]:3} {k[1]:8} {k[2]:4.1f} {k[3]:6} {k[4]:5g} {k[5]:8} {len(g):5d} "
              f"{avg:8.4f} {p95:8.4f} {p99:8.4f} {conc:6.1f} {peak:5.0f}  {done}")
    print("\nLatency in seconds per generated token (lower is better). "
          "conc = calls in flight across the cluster (time-averaged), "
          "peak = maximum. Full table: results/summary.csv")


if __name__ == "__main__":
    main()
