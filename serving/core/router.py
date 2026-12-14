import bisect
import json
import random
from types import SimpleNamespace
from .logger import get_logger
from . import project_routers as PR
from .kv_cache_manager import request_block_hashes

# ---------------------------------------------------------------------------
# Settings for the project routers (LEAST / AGENTIX / LLMD / EFT)
# ---------------------------------------------------------------------------
# EFT's decode_guess for a session's first call, before any call has finished.
DEFAULT_DECODE_GUESS = 300
# llm-d's saturation threshold in tokens_in_flight() (midterm value; re-tune).
LLMD_TOKEN_LIMIT = 4096


class SimGPUView(PR.GPUView):
    """One instance, seen the way the midterm routers expect (interface.GPUView).

    id      position in the scheduler list
    speed   effective bandwidth (mem_bw / per-instance slowdown) relative to
            the fastest instance's (fastest = 1.0), so a straggler reads slower
    """

    def __init__(self, router, idx, sched, speed, hash_memo=None):
        self._r, self.id, self._s, self.speed = router, idx, sched, speed
        # block_size -> this call's prompt block hashes, shared by the views
        # built for one routing decision so the prompt is hashed once.
        self._hash_memo = {} if hash_memo is None else hash_memo

    def _outstanding(self):
        return list(self._s.waiting) + list(self._s.running)

    def outstanding_calls(self):
        return len(self._s.waiting) + len(self._s.running)

    def tokens_in_flight(self):
        # Prompt + tokens generated so far, for every call waiting or running here.
        return sum(q.num_tokens_reached for q in self._outstanding())

    def cached(self, program_id):
        # The router's own record of this session's context on this instance.
        # Set when a call is routed here, grown when it finishes. Never evicted.
        if program_id is None:
            return 0
        return self._r._session_cache.get(program_id, {}).get(self.id, 0)

    def prefill_backlog(self):
        # Tokens still to prefill for calls WAITING here. A fresh call owes its
        # whole prompt; a preempted one owes the sequence it has to recompute.
        return sum(max(q.num_tokens_reached - q.num_computed_tokens, 0)
                   for q in self._s.waiting)

    def cached_prompt_tokens(self, call):
        # This call's prompt tokens already resident in this instance's NPU KV
        # cache, found the way the scheduler's get_computed_blocks() finds them:
        # the same chained block hashes, looked up with the pool's read-only
        # get_cached_block() and stopping at the first miss. Nothing is
        # touched, allocated or evicted. Falls back to the router's own
        # (never-evicting) record when the call carries no token ids.
        kv = getattr(self._s, "kv", None)
        if not call.prompt_token_ids or kv is None:
            return min(self.cached(call.program_id), call.context_tokens)
        if not kv.enable_caching:
            return 0                       # the scheduler will not look either
        bs = kv.block_size
        hashes = self._hash_memo.get(bs)
        if hashes is None:
            probe = SimpleNamespace(block_hashes=None, input_hash_ids=call.prompt_token_ids,
                                    output_hash_ids=None)
            hashes = self._hash_memo[bs] = request_block_hashes(probe, bs)
        # vLLM caps a hit at prompt - 1 tokens (one must be computed for logits)
        max_blocks = max(call.context_tokens - 1, 0) // bs
        hit_blocks = 0
        for h in hashes[:max_blocks]:
            if kv.npu_pool.get_cached_block(h) is None:
                break
            hit_blocks += 1
        return hit_blocks * bs



class Router:
    def __init__(
            self,
            num_instances,
            schedulers, req_num,
            routing_policy="RR",
            seed=42
    ):
        self.schedulers = schedulers
        self.num_instances = num_instances
        self.prefill_schedulers = [s for s in schedulers if s.pd_type != "decode"]
        self.prefill_instances = len(self.prefill_schedulers)
        self.decode_schedulers = [s for s in schedulers if s.pd_type == "decode"]
        self.decode_instances = len(self.decode_schedulers)
        self.req_num = req_num
        self.routing_policy = routing_policy.upper()
        self.seed = seed
        self._rnd = random.Random(seed) if seed is not None else random
        self.prefill_rr_counter = 0
        self.decode_rr_counter = 0

        # Pending requests (loaded but not yet routed)
        self._pending_requests = []
        self._pending_idx = 0
        self._enable_prefix_caching = False
        self._is_init = True

        # Agentic session dependency tracking
        self._deferred_sessions = {}     # session_id -> session state dict
        self._request_to_session = {}    # request_id -> (session_id, sub_request_index)
        # Same mapping, never popped, so the per-request output CSV can report it.
        self.request_sessions = {}       # request_id -> (session_id, sub_request_index)
        self._next_request_id = 0        # monotonic counter for unique request IDs

        if self.routing_policy == "RR":
            self._select_instance = self._rr_select
        elif self.routing_policy == "RAND":
            self._select_instance = self._rand_select
        elif self.routing_policy == "LOAD":
            self._select_instance = self._least_load_select
        elif self.routing_policy == "CUSTOM":
            self._select_instance = self._custom_select
        elif self.routing_policy in ("LEAST", "AGENTIX", "LLMD", "EFT"):
            self._select_instance = None   # routed by _project_select instead
        else:
            raise ValueError(f"Unknown routing_policy '{routing_policy}'. "
                             "Supported: RR, RAND, LOAD, CUSTOM, LEAST, AGENTIX, LLMD, EFT")

        # Project routers (midterm code, see project_routers.py)
        self._project_policy = {
            "LEAST": PR.LeastLoaded,
            "AGENTIX": PR.Agentix,
            "LLMD": lambda: PR.LLMD(LLMD_TOKEN_LIMIT),
            "EFT": PR.Ours,
        }.get(self.routing_policy, lambda: None)()
        self._now_ns = 0
        self._session_last = {}     # session_id -> instance of its previous call
        self._session_cache = {}    # session_id -> {instance: cached context tokens}
        self._session_outs = {}     # session_id -> output lengths of its finished calls
        self._all_outs_sum, self._all_outs_n = 0, 0
        self._routed = {}           # request id -> (session_id, instance, input_toks, output_len)
        self.logger = get_logger(self.__class__)

    # -----------------------------------------------------------------------
    # Instance selection policies
    # -----------------------------------------------------------------------

    def _get_counter(self, role):
        return self.decode_rr_counter if role == "decode" else self.prefill_rr_counter

    def _set_counter(self, role, value):
        if role == "decode":
            self.decode_rr_counter = value
        else:
            self.prefill_rr_counter = value

    def _rr_select(self, schedulers, role):
        num_instances = len(schedulers)
        idx = self._get_counter(role) % num_instances
        self._set_counter(role, idx + 1)
        return idx

    def _rand_select(self, schedulers, role):
        return self._rnd.randrange(len(schedulers))

    def _least_load_select(self, schedulers, role):
        """vLLM-style least-loaded routing, normalized by instance capacity."""
        best_idx = 0
        best_score = float('inf')
        num_instances = len(schedulers)
        start = self._get_counter(role) % num_instances
        for offset in range(num_instances):
            idx = (start + offset) % num_instances
            sched = schedulers[idx]
            waiting = len(sched.waiting)
            running = len(sched.running)
            raw_score = waiting * 4 + running
            capacity = getattr(sched, "max_num_seqs", 0)
            score = raw_score
            if capacity not in (0, float('inf')):
                score = raw_score / capacity
            if score < best_score:
                best_score = score
                best_idx = idx
        self._set_counter(role, (best_idx + 1) % num_instances)
        return best_idx

    def _custom_select(self, schedulers, role):
        raise NotImplementedError("Implement custom routing policy.")

    # -----------------------------------------------------------------------
    # Project routers: build the midterm Call / GPUView objects and ask them
    # -----------------------------------------------------------------------

    def _decode_guess(self, req_data):
        """EFT's estimate of this call's output tokens: the trace's predicted_len
        when the call carries one; otherwise the average output length of this
        session's finished calls; for a first call, the average over all
        finished calls so far (DEFAULT_DECODE_GUESS until anything has finished)."""
        if "predicted_len" in req_data:
            return req_data["predicted_len"]
        outs = self._session_outs.get(req_data.get("session_id"), [])
        if outs:
            return sum(outs) / len(outs)
        if self._all_outs_n:
            return self._all_outs_sum / self._all_outs_n
        return float(DEFAULT_DECODE_GUESS)

    def _project_select(self, schedulers, req_data):
        eff = [s.mem_bw / getattr(s, "slowdown", 1.0) for s in schedulers]
        fastest = max(eff)
        hash_memo = {}
        gpus = [SimGPUView(self, i, s, eff[i] / fastest, hash_memo)
                for i, s in enumerate(schedulers)]
        sid = req_data.get("session_id")
        call = PR.Call(program_id=sid,
                       context_tokens=req_data["input_toks"],
                       prev_gpu_id=self._session_last.get(sid) if sid else None,
                       decode_guess=self._decode_guess(req_data),
                       prompt_token_ids=req_data.get("input_hash_ids"))
        idx = self._project_policy.pick(call, gpus, self._now_ns / 1e9).id

        # Remember what the routers will need later
        rid = req_data["index"]
        output_len = req_data["output_toks"] - req_data["input_toks"]  # output_toks is cumulative
        self._routed[rid] = (sid, idx, req_data["input_toks"], output_len)
        if sid is not None:
            self._session_last[sid] = idx
            cache = self._session_cache.setdefault(sid, {})
            cache[idx] = max(cache.get(idx, 0), req_data["input_toks"])
        return idx

    def _record_finish(self, request_id):
        """A call finished: its output length is now known to the router."""
        info = self._routed.pop(request_id, None)
        if info is None:
            return
        sid, idx, inp, out = info
        self._all_outs_sum += out
        self._all_outs_n += 1
        if sid is not None:
            self._session_outs.setdefault(sid, []).append(out)
            cache = self._session_cache.setdefault(sid, {})
            cache[idx] = max(cache.get(idx, 0), inp + out)   # context now includes the reply

    # -----------------------------------------------------------------------
    # Request loading and real-time routing
    # -----------------------------------------------------------------------

    def load_requests(self, path, enable_prefix_caching=False, is_init=True):
        """Load requests from dataset into pending queue (not yet routed).

        Supports two JSONL formats:
        - Flat: {"input_toks", "output_toks", "arrival_time_ns", ...}
        - Agentic session: {"session_id", "arrival_time_ns", "sub_requests": [...]}

        For agentic sessions, only the first sub-request is added to the
        pending queue. Subsequent sub-requests are released dynamically
        via notify_request_completed() when predecessors finish.
        """
        path = f'../{path}'
        self._enable_prefix_caching = enable_prefix_caching
        self._is_init = is_init
        loaded_lines = 0

        with open(path) as f:
            for line in f:
                if self.req_num > 0 and loaded_lines >= self.req_num:
                    break
                row = json.loads(line)
                if 'sub_requests' in row:
                    self._load_agentic_session(row, enable_prefix_caching)
                else:
                    self._load_flat_request(row, enable_prefix_caching)
                loaded_lines += 1

        # Sort pending requests by arrival time (agentic first sub-requests
        # may interleave with flat requests)
        self._pending_requests.sort(key=lambda r: r['arrival_time_ns'])

        self.logger.info("Loaded %d requests into pending queue "
                         "(%d agentic sessions deferred)",
                         len(self._pending_requests),
                         len(self._deferred_sessions))

    def _load_flat_request(self, row, enable_prefix_caching):
        """Load a single flat request into pending queue."""
        req_id = self._next_request_id
        self._next_request_id += 1
        req_data = {
            'index': req_id,
            'input_toks': int(row['input_toks']),
            'output_toks': int(row['input_toks'] + row['output_toks']),
            'arrival_time_ns': int(row['arrival_time_ns']),
        }
        if 'predicted_len' in row:
            req_data['predicted_len'] = float(row['predicted_len'])
        if enable_prefix_caching:
            req_data['input_hash_ids'] = row.get('input_tok_ids', [])
            req_data['output_hash_ids'] = row.get('output_tok_ids', [])
        self._pending_requests.append(req_data)

    def _load_agentic_session(self, row, enable_prefix_caching):
        """Load an agentic session: first sub-request to pending, rest deferred."""
        sub_reqs = row['sub_requests']
        if not sub_reqs:
            return 0
        session_id = row.get('session_id', f'session_{self._next_request_id}')
        base_id = self._next_request_id
        self._next_request_id += len(sub_reqs)
        arrival_ns = int(row['arrival_time_ns'])

        # Store session state for dependency chain
        self._deferred_sessions[session_id] = {
            'sub_requests': sub_reqs,
            'next_index': 1,  # index 0 is being queued now
            'id_base': base_id,
        }

        # Queue the first sub-request
        first = sub_reqs[0]
        req_data = {
            'index': base_id,
            'input_toks': int(first['input_toks']),
            'output_toks': int(first['input_toks'] + first['output_toks']),
            'arrival_time_ns': arrival_ns,
            'session_id': session_id,
            'sub_request_index': 0,
        }
        if 'predicted_len' in first:
            req_data['predicted_len'] = float(first['predicted_len'])
        if enable_prefix_caching:
            req_data['input_hash_ids'] = first.get('input_tok_ids', [])
            req_data['output_hash_ids'] = first.get('output_tok_ids', [])
        self._pending_requests.append(req_data)
        self._request_to_session[base_id] = (session_id, 0)
        self.request_sessions[base_id] = (session_id, 0)

        return len(sub_reqs)

    def route_arrived_requests(self, current_time_ns):
        """Route requests that have arrived by current_time_ns to instances.

        Called at the start of each iteration in the main simulation loop.
        Returns the number of newly routed requests.
        """
        routed = 0
        self._now_ns = current_time_ns
        while self._pending_idx < len(self._pending_requests):
            req_data = self._pending_requests[self._pending_idx]
            if req_data['arrival_time_ns'] > current_time_ns:
                break

            if self._project_policy is not None:
                instance_id = self._project_select(self.prefill_schedulers, req_data)
            else:
                instance_id = self._select_instance(self.prefill_schedulers, "prefill")
            sched = self.prefill_schedulers[instance_id]

            if sched.enable_prefix_caching:
                sched.add_request([
                    req_data['index'], sched.model,
                    req_data['input_toks'], req_data['output_toks'],
                    req_data['arrival_time_ns'], sched.instance_id,
                    req_data.get('input_hash_ids', []), req_data.get('output_hash_ids', []),
                ], is_init=self._is_init)
            else:
                sched.add_request([
                    req_data['index'], sched.model,
                    req_data['input_toks'], req_data['output_toks'],
                    req_data['arrival_time_ns'], sched.instance_id,
                ], is_init=self._is_init)

            self._pending_idx += 1
            routed += 1

        return routed

    def has_pending_requests(self):
        """Check if there are unrouted requests remaining."""
        return self._pending_idx < len(self._pending_requests)

    def get_first_arrival_time(self):
        """Return the first request's arrival time in ns, or 1 if no requests."""
        if self._pending_requests:
            return max(1, self._pending_requests[0]['arrival_time_ns'])
        return 1

    # -----------------------------------------------------------------------
    # Agentic dependency chain management
    # -----------------------------------------------------------------------

    def notify_request_completed(self, request_id, completion_time_ns):
        """Called when a request finishes. Releases the next sub-request in
        the session chain after the tool_call duration elapses.

        For flat requests (not in a session), this is a no-op.
        """
        self._record_finish(request_id)
        session_info = self._request_to_session.pop(request_id, None)
        if session_info is None:
            return
        session_id, completed_idx = session_info
        session = self._deferred_sessions.get(session_id)
        if session is None:
            return

        sub_reqs = session['sub_requests']
        next_idx = session['next_index']
        base_id = session['id_base']

        # Get tool duration from the completed sub-request
        tool_duration_ns = int(sub_reqs[completed_idx].get('tool_duration_ns', 0))
        release_time_ns = completion_time_ns + tool_duration_ns

        if next_idx < len(sub_reqs):
            # Release next sub-request
            next_sub = sub_reqs[next_idx]
            next_id = base_id + next_idx
            req_data = {
                'index': next_id,
                'input_toks': int(next_sub['input_toks']),
                'output_toks': int(next_sub['input_toks'] + next_sub['output_toks']),
                'arrival_time_ns': release_time_ns,
                'session_id': session_id,
                'sub_request_index': next_idx,
            }
            if 'predicted_len' in next_sub:
                req_data['predicted_len'] = float(next_sub['predicted_len'])
            if self._enable_prefix_caching:
                req_data['input_hash_ids'] = next_sub.get('input_tok_ids', [])
                req_data['output_hash_ids'] = next_sub.get('output_tok_ids', [])
            # Insert in sorted position after _pending_idx
            self._insert_pending_sorted(req_data)
            self._request_to_session[next_id] = (session_id, next_idx)
            self.request_sessions[next_id] = (session_id, next_idx)
            session['next_index'] = next_idx + 1
        else:
            # Session complete — all sub-requests have been released
            del self._deferred_sessions[session_id]

    def _insert_pending_sorted(self, req_data):
        """Insert a request into _pending_requests maintaining arrival-time
        sort order for the not-yet-consumed portion (from _pending_idx onward)."""
        arrival = req_data['arrival_time_ns']
        # Binary search in the unconsumed portion
        lo = self._pending_idx
        hi = len(self._pending_requests)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._pending_requests[mid]['arrival_time_ns'] <= arrival:
                lo = mid + 1
            else:
                hi = mid
        self._pending_requests.insert(lo, req_data)

    def has_deferred_sessions(self):
        """Check if there are agentic sessions with unreleased sub-requests."""
        return bool(self._deferred_sessions)

    def get_next_pending_arrival(self):
        """Return the next pending request's arrival time, or None."""
        if self._pending_idx < len(self._pending_requests):
            return self._pending_requests[self._pending_idx]['arrival_time_ns']
        return None

    # -----------------------------------------------------------------------
    # Legacy: upfront routing (kept for backward compat)
    # -----------------------------------------------------------------------

    def generate(self, path, enable_prefix_caching=False, is_init=True):
        """Load and immediately route all requests (legacy behavior)."""
        self.load_requests(path, enable_prefix_caching, is_init)
        # Route all at once (arrival time ignored)
        self.route_arrived_requests(float('inf'))
        for scheduler in self.schedulers:
            self.logger.info(
                "Added %d requests to scheduler[%d] (%s type)",
                len(scheduler.waiting),
                scheduler.instance_id,
                scheduler.pd_type
            )

    def transfer_prefill_request(self, requests):
        for req in requests:
            instance_id = self._select_instance(self.decode_schedulers, "decode")
            self.decode_schedulers[instance_id].add_decode(req)
