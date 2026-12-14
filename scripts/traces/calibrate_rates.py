"""Calibrate EFT's cost-model constants from finished simulator runs.

Uses the no-straggler runs (E2, slowdown 1.0, LEAST) on 4x RTXPRO6000, so every
GPU runs at full speed. Measures:

  PREFILL_RATE   prompt tokens per second during prefill:
                 input_toks / (TTFT - queuing_delay) on each ShareGPT
                 conversation's FIRST call (nothing cached yet), median.
  TPOT_BASE_S    a  } time per output token on a GPU running n calls at once,
  TPOT_PER_SEQ_S b  } fitted as TPOT = a + b * n (least squares), where n is
                     the number of calls on the same GPU mid-way through this
                     call's decode (continuous batching: calls decode together)

Run on the HOST (venv), from ~/cs2430/LLMServingSim:
    python scripts/traces/calibrate_rates.py
"""
import csv
import glob

import numpy as np


def load(paths):
    rows = []
    for path in paths:
        with open(path) as f:
            for r in csv.DictReader(f):
                rows.append({
                    "inst": r["instance id"], "inp": int(r["input"]), "out": int(r["output"]),
                    "arr": int(r["arrival"]), "end": int(r["end_time"]),
                    "q": int(r["queuing_delay"]), "ttft": int(r["TTFT"]),
                    "tpot": float(r["TPOT"]), "sub": r["sub_request_index"],
                    "file": path,
                })
    return rows


def main():
    paths = sorted(glob.glob("results/E2/*_sd1.0_LEAST.csv"))
    rows = load(paths)
    print(f"Using {len(paths)} no-straggler runs, {len(rows)} calls:")
    for p in paths:
        print("  ", p)

    # Prefill rate: first call of each ShareGPT conversation (no cached prefix).
    pre = [r["inp"] / ((r["ttft"] - r["q"]) / 1e9) for r in rows
           if "sharegpt" in r["file"] and r["sub"] == "0" and r["inp"] >= 256
           and r["ttft"] - r["q"] > 0]
    prefill_rate = float(np.median(pre))

    # TPOT vs concurrency on the same instance, per run file.
    xs, ys = [], []
    by_file = {}
    for r in rows:
        by_file.setdefault((r["file"], r["inst"]), []).append(r)
    for calls in by_file.values():
        starts = np.array([c["arr"] for c in calls])
        ends = np.array([c["end"] for c in calls])
        for c in calls:
            if c["out"] < 8 or c["tpot"] <= 0:
                continue
            mid = c["arr"] + c["ttft"] + (c["end"] - c["arr"] - c["ttft"]) // 2
            n = int(np.sum((starts <= mid) & (ends > mid)))       # includes itself
            xs.append(n)
            ys.append(c["tpot"] / 1e9)
    xs, ys = np.array(xs, float), np.array(ys)
    b, a = np.polyfit(xs, ys, 1)
    r2 = 1 - np.sum((ys - (a + b * xs)) ** 2) / np.sum((ys - ys.mean()) ** 2)

    print(f"\nPREFILL_RATE   = {prefill_rate:,.0f} tokens/s   "
          f"(median of {len(pre)} first-turn ShareGPT prefills; placeholder was 20,000)")
    print(f"TPOT_BASE_S    = {a:.5f} s/token  (a)")
    print(f"TPOT_PER_SEQ_S = {b:.6f} s/token per extra active call  (b)")
    print(f"   fit over {len(xs)} calls, R^2 = {r2:.2f}; "
          f"active calls per GPU ranged {int(xs.min())}-{int(xs.max())}, median {int(np.median(xs))}")
    print(f"   median TPOT = {np.median(ys)*1000:.1f} ms "
          f"(= {1/np.median(ys):.0f} tokens/s; placeholder DECODE_RATE was 50 tokens/s)")


if __name__ == "__main__":
    main()
