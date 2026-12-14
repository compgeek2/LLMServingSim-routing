"""Routing policies (Person 2), ported from the midterm simulator's routers.py.

The five routers below are the midterm code, unchanged except for the import
line: they still see only a Call and a list of GPUViews, and pick() still
returns one of the GPUs it was given. What changed is who builds those objects:
router.py fills them in from LLMServingSim's live state (see SimGPUView there),
so the routers don't need to know anything about the simulator.

What each field means in LLMServingSim (all decided in router.py):
  Call.program_id      agentic session id (None for a standalone request)
  Call.context_tokens  prompt tokens of this call (input_toks)
  Call.prev_gpu_id     instance that ran this session's previous call
  Call.decode_guess    estimated output tokens (the trace's predicted_len if present,
                       else the average of the session's finished calls)
  Call.prompt_token_ids  prompt token ids, for EFT's KV-cache lookup (None if absent)
  GPUView.speed        effective memory bandwidth (mem_bw / slowdown) / fastest GPU's
"""
from dataclasses import dataclass
from typing import List, Optional

# ---------------------------------------------------------------------------
# interface.py equivalents
# ---------------------------------------------------------------------------
# EFT's cost model, on a speed-1.0 GPU (the fastest one in the cluster).
# Calibrated with scripts/traces/calibrate_rates.py from no-straggler
# simulator runs (Llama-3.1-8B, RTXPRO6000); the TPOT fit has R^2 = 0.82.
PREFILL_RATE = 21149.0      # prompt tokens/s during prefill
TPOT_BASE_S = 0.01132       # s per output token on a GPU with 1 active call
TPOT_PER_SEQ_S = 0.000176   # extra s per output token per additional active call


@dataclass
class Call:
    program_id: Optional[str]
    context_tokens: int
    prev_gpu_id: Optional[int]
    decode_guess: float
    prompt_token_ids: Optional[list] = None   # only EFT reads this


class GPUView:
    """What a router may look at for one GPU. router.py provides the real one."""
    id: int
    speed: float

    def outstanding_calls(self) -> int: ...
    def tokens_in_flight(self) -> int: ...
    def cached(self, program_id) -> int: ...
    def prefill_backlog(self) -> int: ...
    def cached_prompt_tokens(self, call: "Call") -> int: ...


# ---------------------------------------------------------------------------
# The routers (midterm code)
# ---------------------------------------------------------------------------

class RoundRobin:
    """Send calls to GPU 0, 1, 2, ..., then wrap around. Ignores load and cache."""
    name = "round_robin"

    def __init__(self):
        self.next_index = 0                         # position in the GPU list for the next call

    def pick(self, call: Call, gpus: List[GPUView], now: float) -> GPUView:
        gpu = gpus[self.next_index % len(gpus)]     # % wraps back to 0 after the last GPU
        self.next_index += 1                        # move on for the next call
        return gpu


class LeastLoaded:
    """Send each call to the GPU with the fewest calls waiting + running."""
    name = "least_loaded"

    def pick(self, call: Call, gpus: List[GPUView], now: float) -> GPUView:
        # min() returns the first GPU with the smallest count, so ties go to the lowest list position
        return min(gpus, key=lambda gpu: gpu.outstanding_calls())


class Agentix:
    """Agentix (NSDI '26): short calls go anywhere, long calls stay pinned to the program's engine."""
    name = "agentix"
    SHORT_CALL_TOKENS = 2048                        # at or below this, the prompt is cheap to recompute

    def __init__(self):
        self.fallback = LeastLoaded()               # reuse LeastLoaded for "fewest outstanding calls"

    def pick(self, call: Call, gpus: List[GPUView], now: float) -> GPUView:
        # Short call, or first call of a program (no previous GPU): balance load
        if call.context_tokens <= self.SHORT_CALL_TOKENS or call.prev_gpu_id is None:
            return self.fallback.pick(call, gpus, now)
        # Long call: go back to the GPU that ran this program's previous call
        for gpu in gpus:
            if gpu.id == call.prev_gpu_id:
                return gpu
        return self.fallback.pick(call, gpus, now)  # safety net: previous GPU not in the list


class LLMD:
    """llm-d default, "sticky until saturated": stay where the cache is unless that GPU is too busy."""
    name = "llm_d"

    def __init__(self, token_limit: int):
        self.limit = token_limit                       # tokens_in_flight() at which a GPU counts as saturated

    def pick(self, call: Call, gpus: List[GPUView], now: float) -> GPUView:
        # The GPU holding the most of this program's cache
        best_cache = max(gpus, key=lambda gpu: gpu.cached(call.program_id))
        # Sticky: stay if it really has cache AND it is not saturated
        if best_cache.cached(call.program_id) > 0 and best_cache.tokens_in_flight() < self.limit:
            return best_cache
        # Otherwise: the GPU with the least queued work, measured in tokens
        return min(gpus, key=lambda gpu: gpu.tokens_in_flight())


class Ours:
    """Speed-aware estimated finish time: pick the GPU where this call should finish soonest."""
    name = "ours"

    def estimate(self, call: Call, gpu: GPUView, now: float) -> float:
        backlog = gpu.prefill_backlog()                                   # prompt tokens queued ahead of us (prefills run one after another)
        hit = gpu.cached_prompt_tokens(call)                              # this prompt's tokens already in the GPU's KV cache
        active = gpu.outstanding_calls()                                  # running + waiting calls
        prefill = (backlog + max(0, call.context_tokens - hit)) / PREFILL_RATE
        tpot = TPOT_BASE_S + TPOT_PER_SEQ_S * (active + 1)                # decode slows as more calls share the GPU (+1 = us)
        decode = call.decode_guess * tpot                                 # an estimate; true decode length is never used
        return (prefill + decode) / gpu.speed                             # slow GPU (speed < 1) takes longer

    def pick(self, call: Call, gpus: List[GPUView], now: float) -> GPUView:
        # Soonest estimated finish; ties go to fewer active calls, then lower index
        return min(gpus, key=lambda gpu: (self.estimate(call, gpu, now),
                                          gpu.outstanding_calls(), gpu.id))
