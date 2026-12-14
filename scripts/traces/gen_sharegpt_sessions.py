"""Replay ShareGPT conversations turn by turn against a running vLLM server
and log every LLM call as one JSON line.

Each conversation is one program (task_id). The prompt for turn k is the
conversation so far -- including Llama's OWN earlier replies -- plus the k-th
user message, so every prompt and output length comes from Llama itself.

The log format matches the LATS call log (workload, task_id, messages,
prompt_tokens, outputs, timestamps), so one converter handles both workloads.

Usage (on the GPU machine, with `vllm serve ... --served-model-name gpt-3.5-turbo`
already running on port 8000):
    python gen_sharegpt_sessions.py --num-convs 300 \
        --out /workspace/logs/sharegpt_calls.jsonl
"""
import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from datasets import load_dataset


def user_turns(conv):
    """Return the user messages of one ShareGPT conversation, in order.

    The original assistant replies are dropped: Llama writes its own.
    Handles both ShareGPT layouts ({"from","value"} and {"role","content"}).
    """
    turns = []
    for m in conv:
        role = m.get("from", m.get("role"))
        text = m.get("value", m.get("content", "")) or ""
        if role in ("human", "user") and text.strip():
            turns.append(text)
    return turns


def run_conversation(task_id, turns, args, log_lock, log_f):
    """Play one conversation against the server, one turn after another."""
    messages = []
    for k, user_msg in enumerate(turns[: args.max_turns]):
        messages.append({"role": "user", "content": user_msg})
        body = {
            "model": args.served_name,
            "messages": messages,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
        }
        t_start = time.time()
        r = requests.post(args.url, json=body, timeout=600)
        t_end = time.time()
        if r.status_code != 200:
            # Usually the conversation outgrew the context window; stop here.
            break
        res = r.json()
        choice = res["choices"][0]
        reply = choice["message"]["content"] or ""
        record = {
            "workload": "sharegpt",
            "task_id": task_id,                 # conversation = program
            "turn": k,                          # position in the conversation
            "t_start": t_start, "t_end": t_end,
            "messages": list(messages),         # full prompt (for the predictor)
            "n": 1,
            "max_tokens": args.max_tokens,
            "prompt_tokens": res["usage"]["prompt_tokens"],
            "completion_tokens_total": res["usage"]["completion_tokens"],
            "outputs": [reply],
            "finish_reasons": [choice.get("finish_reason")],
        }
        with log_lock:
            log_f.write(json.dumps(record) + "\n")
            log_f.flush()
        # Llama's own reply becomes part of the next turn's history.
        messages.append({"role": "assistant", "content": reply})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="shibing624/sharegpt_gpt4",
                   help="HF dataset of ShareGPT conversations")
    p.add_argument("--num-convs", type=int, default=300)
    p.add_argument("--max-turns", type=int, default=10,
                   help="cap on turns replayed per conversation")
    p.add_argument("--max-tokens", type=int, default=2048,
                   help="cap on each reply's length")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--concurrency", type=int, default=32,
                   help="conversations in flight at once")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--url", default="http://localhost:8000/v1/chat/completions")
    p.add_argument("--served-name", default="gpt-3.5-turbo")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    ds = load_dataset(args.source, split="train")
    key = "conversations" if "conversations" in ds.column_names else ds.column_names[0]
    convs = [user_turns(row[key]) for row in ds]
    convs = [t for t in convs if t]             # keep conversations with a user turn
    random.Random(args.seed).shuffle(convs)
    convs = convs[: args.num_convs]
    print(f"Replaying {len(convs)} conversations from {args.source} (field '{key}')")

    log_lock = threading.Lock()
    with open(args.out, "a") as log_f, ThreadPoolExecutor(args.concurrency) as pool:
        for task_id, turns in enumerate(convs):
            pool.submit(run_conversation, task_id, turns, args, log_lock, log_f)
    print("Done:", args.out)


if __name__ == "__main__":
    main()
