"""Train the output-length predictor (TF's design) and write its predictions.

Input: hidden.npy + meta.jsonl from extract_hidden.py (one row per logged call:
the final-layer hidden state at the last prompt token, and the true output
lengths in Llama tokens).

  label    = the call's output length, bucketed into coarse bins. For LATS
             calls with n=5 answers we use the longest answer, matching the
             converter (the call finishes with its longest answer).
  split    = BY PROGRAM: LATS questions 0-19 and ShareGPT conversations 0-149
             train; LATS 20-39 and ShareGPT 150-299 are held out for evaluation
             and for every simulation experiment.
  model    = standardize features, then multinomial logistic regression.

Outputs (in --out-dir):
  predictions_pred.jsonl    held-out calls: {"file","line","bin","pred_len"}
  predictions_oracle.jsonl  same calls with the TRUE bin (E3's oracle case)
  bins.json                 bin edges and each bin's representative length
  report.txt                accuracy, majority-class baseline, confusion matrix

pred_len = the median true length of that bin's TRAINING calls: the number of
tokens EFT plugs in as its decode guess when the call is predicted in that bin.

Usage (host venv):  python train_predictor.py --hidden-dir ../traces/hidden
"""
import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

TRAIN_LAST = {"lats": 19, "sharegpt": 149}      # last task_id in the training split


def to_bin(length, edges):
    """Index of the bin containing length; edges are the upper bounds."""
    for i, e in enumerate(edges):
        if length < e:
            return i
    return len(edges)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden-dir", default="../traces/hidden")
    p.add_argument("--edges", type=int, nargs="+", default=[64, 256, 768],
                   help="bin upper bounds in tokens: [0,64) [64,256) [256,768) [768,inf)")
    p.add_argument("--out-dir", default="predictor")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    X = np.load(os.path.join(args.hidden_dir, "hidden.npy")).astype(np.float32)
    meta = [json.loads(l) for l in open(os.path.join(args.hidden_dir, "meta.jsonl"))]
    lengths = np.array([max(m["output_lens"]) if m["output_lens"] else 0 for m in meta])
    y = np.array([to_bin(n, args.edges) for n in lengths])
    is_train = np.array([m["task_id"] <= TRAIN_LAST[m["workload"]] for m in meta])
    workload = np.array([m["workload"] for m in meta])
    n_bins = len(args.edges) + 1

    # Look at the label distribution before trusting any bins.
    lines = ["Output-length bins (upper bounds): " + str(args.edges)]
    for w in ("lats", "sharegpt"):
        for split, mask in (("train", is_train), ("eval", ~is_train)):
            sel = (workload == w) & mask
            counts = np.bincount(y[sel], minlength=n_bins)
            lines.append(f"  {w:9s} {split:5s} n={sel.sum():5d}  per bin: {counts.tolist()}  "
                         f"median len={int(np.median(lengths[sel])) if sel.any() else 0}")

    scaler = StandardScaler().fit(X[is_train])
    clf = LogisticRegression(max_iter=3000, C=0.1)
    clf.fit(scaler.transform(X[is_train]), y[is_train])
    y_pred = clf.predict(scaler.transform(X[~is_train]))
    y_true = y[~is_train]

    # Representative length per bin, from training calls only.
    rep = []
    for b in range(n_bins):
        in_bin = lengths[is_train & (y == b)]
        rep.append(int(np.median(in_bin)) if len(in_bin) else (args.edges + [args.edges[-1] * 2])[b])

    majority = np.bincount(y[is_train], minlength=n_bins).argmax()
    lines.append(f"\nHeld-out accuracy: {accuracy_score(y_true, y_pred):.3f}   "
                 f"(always guessing the most common bin: {np.mean(y_true == majority):.3f})")
    for w in ("lats", "sharegpt"):
        sel = workload[~is_train] == w
        if sel.any():
            lines.append(f"  {w:9s} accuracy: {accuracy_score(y_true[sel], y_pred[sel]):.3f}")
    lines.append("Confusion matrix (rows = true bin, columns = predicted bin):")
    lines.append(str(confusion_matrix(y_true, y_pred, labels=list(range(n_bins)))))
    lines.append(f"Representative length per bin (tokens): {rep}")
    report = "\n".join(lines)
    print(report)
    open(os.path.join(args.out_dir, "report.txt"), "w").write(report + "\n")

    json.dump({"edges": args.edges, "pred_len": rep},
              open(os.path.join(args.out_dir, "bins.json"), "w"), indent=2)
    held_out = [m for m, t in zip(meta, is_train) if not t]
    for name, bins in (("pred", y_pred), ("oracle", y_true)):
        with open(os.path.join(args.out_dir, f"predictions_{name}.jsonl"), "w") as f:
            for m, b in zip(held_out, bins):
                f.write(json.dumps({"file": m["file"], "line": m["line"],
                                    "bin": int(b), "pred_len": rep[int(b)]}) + "\n")
    print(f"Wrote predictions for {len(held_out)} held-out calls to {args.out_dir}/")


if __name__ == "__main__":
    main()
