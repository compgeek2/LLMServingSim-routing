# Speed-aware routing of agentic LLM calls with stragglers

Final project for CS2430. This branch (`clean-start`) is
[LLMServingSim](https://github.com/casys-kaist/LLMServingSim) (MIT license) plus
our changes. It studies how to route LLM calls from agentic programs across GPUs
when one GPU is a **straggler** (same GPU type, running slower), comparing:

| Router | Policy name | Idea |
|---|---|---|
| Round robin | `RR` | simulator's built-in cyclic assignment |
| Least-loaded | `LEAST` | fewest outstanding calls |
| Agentix | `AGENTIX` | program-level locality: calls with prompts > 2048 tokens stick to their program's GPU, shorter ones go to the least-used GPU |
| llm-d | `LLMD` | prefix-cache-aware routing |
| **EFT (ours)** | `EFT` | **earliest finish time**: estimates each GPU's finish time for the call from its speed, prefill backlog, cached prefix and batch size, and picks the minimum |

The evaluation follows Agentix's multi-engine experiment (ShareGPT + LATS, four
Llama-3.1-8B replicas, Poisson program arrivals, program-level token latency).

Main result (2x straggler, mean of 2 seeds): EFT has ~9% lower average and
13-19% (LATS) / ~40% (ShareGPT) lower P95/P99 program-level token latency than
least-loaded, and its advantage grows with the straggler's slowdown. At high
concurrency (33-42 calls in flight on average, peaking at 140-170), EFT still
cuts P95 latency by 37-43% and P99 by 25-45% vs least-loaded; predicted or even true output
lengths do not change its results. Full numbers:
[`results/figures/tables.md`](results/figures/tables.md).

---

## 1. What we changed

### Simulator (`serving/`)

| File | Change |
|---|---|
| `serving/core/project_routers.py` | The five routers (`RR` wrapper, `LEAST`, `AGENTIX`, `LLMD`, `EFT`). EFT's cost model and its calibrated constants (`PREFILL_RATE`, `TPOT_BASE_S`, `TPOT_PER_SEQ_S`) live here. |
| `serving/core/router.py` | Hooks the routers into LLMServingSim's routing step (`SimGPUView`): per-GPU speed (`mem_bw / slowdown`), prefill backlog, read-only KV-cache prefix lookup, `predicted_len` passthrough, and a request-to-session map. |
| `serving/core/trace_generator.py` | Per-instance **straggler slowdown**: `TraceCtx.slowdown`, applied in `_emit_layer` (`latency_ns *= slowdown`) so every layer's compute time on that instance is scaled; memory and cache are unchanged. |
| `serving/__main__.py` | `--request-routing-policy` accepts the new routers; `_resolve_slowdown()` reads `"slowdown"` per instance from the cluster config and passes it to the trace generator and the router. |
| `serving/core/scheduler.py` | Output CSV gains `session_id` and `sub_request_index` columns (needed for program-level latency). |
| `configs/cluster/straggler_4x_rtxpro6000_sd{1.0,1.5,2.0,3.0}.json` | 4x RTXPRO6000 running Llama-3.1-8B; instance 3 has `"slowdown"` 1.0 / 1.5 / 2.0 / 3.0. |

**EFT's estimate** for sending a call to GPU *i* (speed already includes the slowdown):

```
prefill_s = (prompt tokens waiting to prefill on i + uncached prompt tokens of this call) / PREFILL_RATE / speed_i
decode_s  = decode_guess * (TPOT_BASE_S + TPOT_PER_SEQ_S * (active calls on i + 1)) / speed_i
finish_i  = prefill_s + decode_s          -> pick the smallest; ties: fewer active calls
```

`decode_guess` is the call's `predicted_len` from the length predictor when the
trace has one, otherwise the mean output length of the program's earlier calls.
The constants are measured from the simulator by
`scripts/traces/calibrate_rates.py` (R^2 = 0.82). An earlier version (EFT v1:
placeholder rates, FIFO wait) is kept as an ablation.

### Pipeline (`scripts/traces/`)

| Step | Script | Runs on |
|---|---|---|
| Log every LLM call of LATS (HotpotQA) | `lats_logging.patch` (applied to the LATS repo) | GPU machine |
| Replay ShareGPT conversations turn by turn, logging calls | `gen_sharegpt_sessions.py` | GPU machine |
| Hidden state at the last prompt token after prefill | `extract_hidden.py` | GPU machine |
| Train the length predictor (by-program split) | `train_predictor.py` | laptop (CPU) |
| Call logs -> LLMServingSim session traces | `convert_traces.py`, `make_traces.sh`, `make_e3_traces.sh`, `make_e4_traces.sh` | laptop |
| Straggler configs for E2 | `make_e2_configs.py` | laptop |
| Run the experiments | `run_sweep.sh` (E1, E2), `run_e3.sh` (E3), `run_e4.sh` (E4) | simulator container |
| Calibrate EFT's constants | `calibrate_rates.py` | laptop |
| Metric, tables, figures | `analyze_results.py`, `make_figures.py` | laptop |

---

## 2. Environments

You need up to three environments. **To reproduce from our released traces you
only need B and C** (skip section 3).

**A. GPU machine** (trace collection only). We used one RTX PRO 6000 (96 GB) on
Runpod with the PyTorch template and a 60 GB volume at `/workspace`; about
1 hour of GPU time.

```bash
pip install -U vllm huggingface_hub datasets
hf download unsloth/Llama-3.1-8B-Instruct --local-dir /workspace/Llama-3.1-8B-Instruct
```

(The weights are an ungated public copy of Meta's Llama-3.1-8B-Instruct, bf16.)

**B. Simulator container.** Install and compile LLMServingSim with Docker as in
[README_LLMServingSim.md](README_LLMServingSim.md) (`scripts/compile.sh`, Docker Desktop running). All
`python -m serving ...` commands run inside the container from the repo root.

**C. Host Python** (laptop, no GPU), from the repo root:

```bash
python3 -m venv ~/cs2430/venv && source ~/cs2430/venv/bin/activate
pip install transformers huggingface_hub numpy scikit-learn jinja2 matplotlib
hf download unsloth/Llama-3.1-8B-Instruct tokenizer.json tokenizer_config.json \
    special_tokens_map.json config.json --local-dir ~/cs2430/llama-tokenizer
```

---

## 3. Collect traces (GPU machine) — optional if you use the release

```bash
# Serve Llama under the name LATS expects; leave memory for hidden-state extraction
nohup vllm serve /workspace/Llama-3.1-8B-Instruct --served-model-name gpt-3.5-turbo \
  --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.6 --port 8000 \
  > /workspace/vllm.log 2>&1 &

# LATS with call logging (its old code needs openai==0.27.7, so a separate venv)
git clone https://github.com/lapisrocks/LanguageAgentTreeSearch.git
cd LanguageAgentTreeSearch && git apply /path/to/scripts/traces/lats_logging.patch && cd hotpot
python -m venv /workspace/lats-venv
/workspace/lats-venv/bin/pip install "openai==0.27.7" backoff transformers requests beautifulsoup4 numpy gym
mkdir -p /workspace/logs
for s in 0 5 10 15 20 25 30 35; do e=$((s+5)); OPENAI_API_BASE=http://localhost:8000/v1 OPENAI_API_KEY=dummy LATS_CALL_LOG=/workspace/logs/lats_calls_${s}_${e}.jsonl nohup /workspace/lats-venv/bin/python run.py --backend gpt-3.5-turbo --algorithm lats --task_start_index $s --task_end_index $e --n_generate_sample 5 --n_evaluate_sample 1 --prompt_sample cot --temperature 1.0 --iterations 30 --log logs/full_${s}.log > /workspace/logs/lats_run_${s}.out 2>&1 & done

# ShareGPT: 300 conversations replayed against the same server (ShareGPT V3 file)
python /path/to/scripts/traces/gen_sharegpt_sessions.py --num-convs 300 --out /workspace/logs/sharegpt_calls.jsonl

# After both finish: hidden states for every logged call (~15 min)
python /path/to/scripts/traces/extract_hidden.py --logs '/workspace/logs/lats_calls_*.jsonl' \
    /workspace/logs/sharegpt_calls.jsonl --out-dir /workspace/hidden
```

Outputs: `logs/lats_calls_*.jsonl` (5,820 calls, 40 questions),
`logs/sharegpt_calls.jsonl` (1,004 calls, 300 conversations),
`hidden/hidden.npy` + `hidden/meta.jsonl` (6,824 rows; prompt lengths match
vLLM's exactly). Copy `logs/` and `hidden/` to `~/cs2430/traces/` on the laptop.

**Released data:** the same files are attached to this repo's GitHub Release
(`traces_and_hidden.tar.gz`, [download](https://github.com/compgeek2/LLMServingSim-routing/releases/download/v1.0/traces_and_hidden.tar.gz)). Unpack with `mkdir -p ~/cs2430/traces && tar xzf traces_and_hidden.tar.gz -C ~/cs2430/traces`.

---

## 4. Reproduce the experiments

Paths assume the repo at `~/cs2430/LLMServingSim` and the traces at `~/cs2430/traces`.

```bash
# --- host (venv) ---
python scripts/traces/train_predictor.py --hidden-dir ../traces/hidden --out-dir predictor
python scripts/traces/make_e2_configs.py
bash scripts/traces/make_traces.sh         # E1/E2 traces: held-out programs, 4 rates x 2 seeds
bash scripts/traces/make_e3_traces.sh      # E3 traces with predicted / oracle lengths
bash scripts/traces/make_e4_traces.sh      # E4 traces (36 files)

# --- simulator container ---
mkdir -p results
nohup bash scripts/traces/run_sweep.sh > results/sweep.log 2>&1 &   # E1 + E2: 104 runs
nohup bash scripts/traces/run_e3.sh    > results/e3.log    2>&1 &   # E3: 24 runs, starts after the sweep
nohup bash scripts/traces/run_e4.sh    > results/e4.log    2>&1 &   # E4: 48 runs, ~3 h

# --- host (venv), when both logs end with "all finished" ---
python scripts/traces/analyze_results.py   # -> results/summary.csv
python scripts/traces/make_figures.py      # -> results/figures/*.png, tables.md
```

Runtime on an 8-core laptop with 6 runs in parallel: roughly 6-8 hours for the
sweep and 2-3 hours for E3 (EFT and llm-d are the slowest routers to simulate).
Both runners skip finished runs, so they can be restarted after an interruption.
Keep the machine from sleeping.

**Experiments** (all on held-out programs: LATS questions 20-39, ShareGPT
conversations 150-299; 2 seeds):

| | Varies | Cluster |
|---|---|---|
| E1 | 5 routers x 4 arrival rates (LATS 0.1-0.8, ShareGPT 1-8 programs/s) | 2x straggler |
| E2 | LEAST vs EFT x slowdown 1.0 / 1.5 / 2.0 / 3.0 | rate LATS 0.2, ShareGPT 2 |
| E3 | EFT with no / predicted / oracle output lengths | 2x straggler |
| E4 | LEAST vs EFT with no / predicted / true lengths x 16, 32, 64 programs/s, on ShareGPT and a Mixed workload (held-out LATS + ShareGPT programs interleaved) | 2x straggler |

**Metric** (`analyze_results.py`): per program, (end of its last call - its
arrival) / tokens it generated, as in Agentix; reported as avg / P95 / P99 over
programs and averaged over seeds. It also reports concurrency (calls in
flight: time-averaged and peak).

**Re-calibrate EFT** (optional): after the E2 runs exist,
`python scripts/traces/calibrate_rates.py` prints `PREFILL_RATE`, `TPOT_BASE_S`
and `TPOT_PER_SEQ_S` from the no-straggler LEAST runs; they go at the top of
`serving/core/project_routers.py`.

---

## 5. Design choices and limitations

- **One GPU type, one straggler (25%)**: speed is the only difference between
  GPUs, so routing gains can be attributed to speed-awareness. RTXPRO6000 was
  chosen because on 24 GB RTX4090s the KV cache (~4 GB after weights) evicted
  agent sessions before reuse, which made cache-aware routing worse than
  least-loaded.
- **LATS n=5 calls**: LATS samples 5 answers per call; LLMServingSim sessions
  are chains, so each call is one request whose output is the longest sample.
  This under-counts decode work and keeps simulated load light.
- **Load**: E1-E3 run at light load (about 16 calls in flight). E4 raises it
  to 33-42 on average (peaks 140-170) with mixed output lengths; EFT's
  advantage holds there.
- **EFT knows the true slowdown** (`mem_bw / slowdown`); a real router would
  estimate it from measured per-GPU latency, with delay and noise.
- **Length predictor**: 61% held-out accuracy on ShareGPT (55% always guessing
  the most common bin); LATS outputs are capped at 100 tokens so almost all
  fall in one bin. At the tested load, predicted and even oracle lengths do not
  change EFT's results, because EFT routes around the straggler and the fast
  GPUs are identical.
- **Length prediction does not help routing here**: the 2x speed gap dominates
  the batching slowdown on busy fast GPUs, so the straggler is never the better
  choice, and among identical fast GPUs a length guess scales every option
  equally. Length information is more likely to help request ordering within a
  GPU (e.g. shortest-job-first), which we leave to future work.
- **ShareGPT source**: `sharegpt_V3_format.jsonl` from `shibing624/sharegpt_gpt4`
  (mean 3.35 turns, capped at 10), shorter than Agentix's ShareGPT programs.

---

## Citation and credits

This project builds on **LLMServingSim** (MIT license; see `LICENSE` and
[README_LLMServingSim.md](README_LLMServingSim.md), which lists all their papers):

```bibtex
@INPROCEEDINGS{11527300,
    author={Cho, Jaehong and Choi, Hyunmin and Heo, Guseul and Park, Jongse},
    booktitle={2026 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)},
    title={{LLMServingSim 2.0: A Unified Simulator for Heterogeneous and Disaggregated LLM Serving Infrastructure}},
    year={2026},
    pages={1-14},
    doi={10.1109/ISPASS69572.2026.00012}
}
```

Our evaluation follows **Agentix**'s multi-engine experiment, and the `AGENTIX`
router implements its load balancer:

```bibtex
@inproceedings{luo2026agentix,
    author={Luo, Michael and Shi, Xiaoxiang and Cai, Colin and Zhang, Tianjun and Wong, Justin and Wang, Yichuan and Wang, Chi and Huang, Yanping and Chen, Zhifeng and Gonzalez, Joseph E. and Stoica, Ion},
    title={{Agentix: An Efficient Serving Engine for LLM Agents as General Programs}},
    booktitle={23rd USENIX Symposium on Networked Systems Design and Implementation (NSDI 26)},
    year={2026},
    url={https://www.usenix.org/conference/nsdi26/presentation/luo}
}
```

Workloads and models:
- **LATS** (Language Agent Tree Search), run on HotpotQA from
  https://github.com/lapisrocks/LanguageAgentTreeSearch with our logging patch.
- **ShareGPT** conversations from the `shibing624/sharegpt_gpt4` Hugging Face
  dataset (`sharegpt_V3_format.jsonl`).
- **Llama-3.1-8B-Instruct** (Meta), via the public re-upload `unsloth/Llama-3.1-8B-Instruct`.
- The `LLMD` router follows the prefix-cache-aware routing idea of llm-d.
