"""Convert logged LLM calls (LATS / ShareGPT) into LLMServingSim session traces.

One program (a LATS HotpotQA question or a ShareGPT conversation) becomes one
LLMServingSim session; its calls become the session's sub_requests, in the
order they ran. Programs arrive as a Poisson process at --rate programs/s,
like Agentix's evaluation.

Per sub-request:
  input_toks / input_tok_ids   the exact prompt tokens (Llama chat template),
                               so the simulator's prefix cache sees real
                               shared prefixes between a program's calls
  output_toks / output_tok_ids the generated answer. LATS asks for n=5 answers
                               per call; vLLM decodes them in parallel and the
                               call finishes with its longest answer, so we use
                               the longest one (a stated simplification: the
                               simulator's sessions are chains, not fan-outs)
  tool_duration_ns             gap between the previous call's end and this
                               call's start (Wikipedia lookups + agent logic)
  predicted_bin                optional, from --predictions (length predictor)

Usage (host venv with transformers; no GPU needed):
  python convert_traces.py --logs '../traces/logs/lats_calls_*.jsonl' \
      --task-range 0 39 --rate 0.5 --seed 0 --out workloads/final/lats_r0.5_s0.jsonl
"""
import argparse
import collections
import glob
import json
import os
import random

from transformers import AutoTokenizer

# Last task_id of each workload's predictor-training split (train_predictor.py).
HELDOUT_AFTER = {"lats": 19, "sharegpt": 149}


def as_id_list(ids):
    """apply_chat_template returns a list or a dict-like, depending on version."""
    return list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)


def load_calls(patterns):
    """Read every logged call, remembering (file, line) to join predictions."""
    calls = []
    for path in sorted({p for pat in patterns for p in glob.glob(pat)}):
        with open(path) as f:
            for line_no, line in enumerate(f):
                rec = json.loads(line)
                rec["_key"] = (os.path.basename(path), line_no)
                calls.append(rec)
    return calls


def load_predictions(path):
    """predictions.jsonl lines: {"file", "line", "bin", "pred_len"}"""
    preds = {}
    if path:
        with open(path) as f:
            for line in f:
                p = json.loads(line)
                preds[(p["file"], p["line"])] = (int(p["bin"]), int(p["pred_len"]))
    return preds


def build_sub_requests(calls, tok, preds):
    """Turn one program's calls (already in time order) into sub_requests."""
    subs, prev_end = [], None
    for c in calls:
        ids = as_id_list(tok.apply_chat_template(
            c["messages"], add_generation_prompt=True, tokenize=True))
        outs = [tok.encode(o, add_special_tokens=False) for o in c["outputs"]]
        longest = max(outs, key=len) if outs else []
        gap_s = 0.0 if prev_end is None else max(0.0, c["t_start"] - prev_end)
        sub = {
            "input_toks": len(ids),
            "output_toks": max(1, len(longest)),
            "tool_duration_ns": int(gap_s * 1e9),
            "input_tok_ids": ids,
            "output_tok_ids": longest,
            "n": c.get("n", 1),
        }
        if c["_key"] in preds:
            # predicted_len = the bin's representative length, EFT's decode guess
            sub["predicted_bin"], sub["predicted_len"] = preds[c["_key"]]
        subs.append(sub)
        prev_end = c["t_end"]
    return subs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logs", nargs="+", required=True, help="call-log files or globs")
    p.add_argument("--task-range", nargs=2, type=int, metavar=("FIRST", "LAST"),
                   help="keep only programs with FIRST <= task_id <= LAST (train/eval split)")
    p.add_argument("--heldout", action="store_true",
                   help="keep only held-out programs (LATS task_id >= 20, ShareGPT >= 150); "
                        "use instead of --task-range when mixing workloads")
    p.add_argument("--rate", type=float, required=True, help="program arrivals per second")
    p.add_argument("--seed", type=int, default=0, help="program order and arrival times")
    p.add_argument("--predictions", help="optional predictions.jsonl from the predictor")
    p.add_argument("--tokenizer", default=os.path.expanduser("~/cs2430/llama-tokenizer"))
    p.add_argument("--out", required=True)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    preds = load_predictions(args.predictions)

    # Group calls into programs: (workload, task_id) -> calls in time order.
    programs = collections.defaultdict(list)
    for c in load_calls(args.logs):
        tid = c["task_id"]
        if args.heldout and tid <= HELDOUT_AFTER[c["workload"]]:
            continue
        if args.task_range and not (args.task_range[0] <= tid <= args.task_range[1]):
            continue
        programs[(c["workload"], tid)].append(c)
    for calls in programs.values():
        calls.sort(key=lambda c: c["t_start"])

    # Each program appears once (no resampling, so no artificial cache hits
    # between copies); order is shuffled, arrivals are Poisson.
    rng = random.Random(args.seed)
    keys = sorted(programs)
    rng.shuffle(keys)
    t = 0.0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n_calls = 0
    with open(args.out, "w") as out:
        for workload, tid in keys:
            t += rng.expovariate(args.rate)
            subs = build_sub_requests(programs[(workload, tid)], tok, preds)
            n_calls += len(subs)
            out.write(json.dumps({
                "session_id": f"{workload}-{tid}",
                "arrival_time_ns": int(t * 1e9),
                "sub_requests": subs,
            }) + "\n")
    print(f"Wrote {len(keys)} programs ({n_calls} calls) at {args.rate} programs/s "
          f"to {args.out}; {len(preds)} predictions loaded")


if __name__ == "__main__":
    main()
