"""Extract one hidden-state vector per logged LLM call, for the length predictor.

For every record in the call logs (LATS and ShareGPT):
  1. Rebuild the exact prompt Llama saw, using the model's chat template.
  2. Run ONLY the prefill (one forward pass, no generation).
  3. Save the final layer's hidden state at the last prompt token.
  4. Count each output's length in Llama tokens (the predictor's labels).

Outputs (in --out-dir):
  hidden.npy  float16 array [num_calls, hidden_size], row i = call i
  meta.jsonl  one line per row: source file, workload, task_id, prompt
              length, and output lengths (one per sample when n > 1)
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/workspace/Llama-3.1-8B-Instruct")
    p.add_argument("--logs", nargs="+", required=True,
                   help="call-log files or globs, e.g. '/workspace/logs/lats_calls_*.jsonl'")
    p.add_argument("--out-dir", default="/workspace/hidden")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    # AutoModel = the transformer without the LM head: enough for hidden states.
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda").eval()

    files = sorted({f for pattern in args.logs for f in glob.glob(pattern)})
    vectors, n_mismatch = [], 0
    with open(os.path.join(args.out_dir, "meta.jsonl"), "w") as meta_f:
        for path in files:
            with open(path) as f:
                for line_no, line in enumerate(f):
                    rec = json.loads(line)
                    # Same chat template vLLM applied when serving the call.
                    ids = tok.apply_chat_template(
                        rec["messages"], add_generation_prompt=True, return_tensors="pt")
                    if not torch.is_tensor(ids):          # newer versions return a dict
                        ids = ids["input_ids"]
                    ids = ids.to("cuda")
                    with torch.no_grad():
                        out = model(input_ids=ids)
                    # Final-layer hidden state at the last prompt token.
                    vectors.append(out.last_hidden_state[0, -1].float().cpu().numpy().astype(np.float16))

                    prompt_len = ids.shape[1]
                    if prompt_len != rec["prompt_tokens"]:
                        n_mismatch += 1                   # sanity check vs vLLM's count
                    output_lens = [len(tok.encode(o, add_special_tokens=False))
                                   for o in rec["outputs"]]
                    meta_f.write(json.dumps({
                        "row": len(vectors) - 1,
                        "file": os.path.basename(path), "line": line_no,
                        "workload": rec["workload"], "task_id": rec["task_id"],
                        "turn": rec.get("turn"), "n": rec.get("n", 1),
                        "t_start": rec["t_start"], "t_end": rec["t_end"],
                        "prompt_tokens": prompt_len,
                        "prompt_tokens_vllm": rec["prompt_tokens"],
                        "output_lens": output_lens,
                        "max_tokens": rec.get("max_tokens"),
                        "finish_reasons": rec.get("finish_reasons"),
                    }) + "\n")
                    if len(vectors) % 500 == 0:
                        print(f"{len(vectors)} calls done")

    np.save(os.path.join(args.out_dir, "hidden.npy"), np.stack(vectors))
    print(f"Saved {len(vectors)} vectors from {len(files)} files to {args.out_dir}")
    print(f"Prompt-length mismatches vs vLLM: {n_mismatch} of {len(vectors)}")


if __name__ == "__main__":
    main()
