"""Private execution of a native Cell up to its next external dependency."""
from collections import Counter, deque
from dataclasses import replace
import heapq
from itertools import count
from types import SimpleNamespace

from astermind.engine.clock import Time
from src.serving.request_gen.request_stream import RequestSpec

from .batch_executor import RuntimeBatchExecutor
from .offline.summary import count_step
from .serving import ServingScheduler


class LocalQueue:
    """Same integer clock and tie order as Engine, with no event log or IPC."""
    def __init__(self):
        self.now_s = Time()
        self.events = []
        self.serial = count()
        self._at = self._callback = None

    @property
    def next_at(self):
        return self.events[0][0] if self.events else self._at

    def schedule(self, at, priority, kind, callback, **fields):
        if at < self.now_s:
            raise RuntimeError("Cell callback scheduled in the past")
        # A depth-one Cell normally has one pending completion. Materialize
        # the heap only when events overlap, in original insertion order.
        if not self.events:
            if self._at is None:
                self._at, self._priority, self._callback = at, priority, callback
                return
            self.events.append((self._at, self._priority, next(self.serial), self._callback))
            self._at = self._callback = None
        heapq.heappush(self.events, (at, priority, next(self.serial), callback))

    def run_before(self, limit, pause):
        while self._at is not None or self.events:
            at = self._at if self._at is not None else self.events[0][0]
            if (limit is not None and at >= limit) or (pause() and at > self.now_s):
                break
            if self._at is not None:
                callback = self._callback
                self._at = self._callback = None
            else:
                _, _, _, callback = heapq.heappop(self.events)
            self.now_s = at
            callback()


class LocalCommunication:
    """Private GPU transfers retain latency. Only ISLs require Engine service."""
    def __init__(self, net, loop):
        self.net, self.loop = net, loop
        self.network, self.policy = net.network, net.policy
        self.tasks = {}
        self.releases = []

    def submit(self, op, done, failed, *, task_id):
        if not self.net.external(op):
            raise ValueError("same-satellite communication belongs to the Uni3Sim timeline")
        self.tasks[task_id] = done, failed
        self.releases.append((self.loop.now_s, task_id, op))

    def cancel(self, identity):
        self.tasks.pop(identity, None)

    def resume(self, identity, result, error):
        pair = self.tasks.pop(identity, None)
        if pair is not None:
            done, failed = pair
            if error is None:
                done(result)
            else:
                failed(error)


class LocalBackend:
    """In-process equivalent of the DP1 scheduler commands."""
    config = SimpleNamespace(pool_name="main", scheduler_pipeline_depth=1,
                             is_prefill_only=False, is_decode_only=False)

    def __init__(self, control, compute):
        self.control, self.compute = control, compute
        self.plan = getattr(control, "plan_local_step", control.plan_step)
        self.read_kv_bytes = getattr(control, "local_kv_bytes", None)

    def plan_cell_batch(self, now):
        step = self.plan(now)
        return (step, self.compute.predict(step)) if step is not None else (None, None)

    def complete_step(self, step, end):
        self.control.complete_step(step, end, execute_model=False,
                                   execute_transfers=False, sample_tokens=False)

    def has_work(self):
        return self.control.has_work()

    def close(self):
        # The enclosing command server owns the native process lifetime.
        pass


class RequestWorker(ServingScheduler):
    """Run the existing scheduler, KV accounting and executors inside vLLM."""
    def __init__(self, control, compute, options, audit_device):
        self.audit_device = audit_device
        net = compute.network
        net.request_mode = True
        loop = LocalQueue()
        self.transport = LocalCommunication(net, loop)
        self.transport.relay = None
        executor = RuntimeBatchExecutor(net.cell_id, loop, self.transport, net.placements,
                                        on_batch_complete=self._batch)
        self.fast_plans = getattr(compute.execution, "fast_plans", None)
        executor.fast_summary = self.fast_plans is not None
        self.reported_stats = Counter()
        self.defer_performance_stats = executor.fast_summary
        # This private worker has exactly one DP replica and immutable placement.
        executor.local_programs = (executor.fast_summary
                                   and len({p.satellite_id for p in net.placements}) == 1)
        if executor.fast_summary and not executor.local_programs:
            from .fast_mode.relay import CellTransfers
            from .fast_mode.grants import CellGrants
            self.transport.transfers = CellTransfers()
            self.transport.grants = CellGrants()
        executor.records = deque(maxlen=0)
        executor.input_distributions = deque(maxlen=0)
        backend = LocalBackend(control, compute)
        super().__init__(net.cell_id, loop, backend, compute.execution,
                         self._finish_request, max_model_len=options["max_model_len"],
                         on_output=self._token_output if options.get("stream_outputs", False) else None,
                         storage_enabled=options["storage"], compact_session_storage=True,
                         hybrid_kv_capacity=options["capacity"], batch_executor=executor,
                         on_failure=self._failure)
        self.cell_worker = backend
        self.detail_config = compute.config
        self._native_fast_plan = True
        self.steps = SimpleNamespace(count=0, native_step=self._step)
        self.on_first_execution = self._started

    def storage_rpc(self, name, *args):
        return getattr(self.backend.control, name)(*args)

    def _record_load(self):
        if self.storage_enabled and not self._closed:
            if self.backend.read_kv_bytes is not None:
                # The private worker reports only bytes and peak. ServingScheduler
                # already tracks arrivals, scheduled rows, preemptions and exits.
                # Explicit storage queries still read the full native queue.
                self._kv_bytes = self.backend.read_kv_bytes()
            else:
                state = self.storage_rpc("storage_snapshot", True)
                self._kv_bytes = state["referenced_bytes"]
                self._sync_waiting(state["waiting_request_ids"])
        self.peak = max(self.peak, self._kv_bytes)
        self.counts["load_samples"] += 1

    def _batch(self, record):
        if record.get("status") != "failed":
            self.counts["batches"] += 1
            self.counts["fast" if self.batch_executor.fast_summary else "detail"] += 1

    def _step(self, step):
        self.audit_device()
        count_step(step, self.tokens, self.hits, self.content, self.counts)

    def _started(self, rid, start):
        self.starts.append((rid, start))

    def _finish_request(self, completion):
        self.completed.append(completion)

    def _token_output(self, output):
        # Buffer the exact production tick across private steps. The Engine
        # replays network submissions in order before advancing its clock.
        self.outputs.append(output)

    def _failure(self, failure):
        self.failures.append(failure)

    def _continue_batch(self):
        # Leave the next plan open to admissions at the same completion tick.
        if not self.completed and not self.failures:
            super()._continue_batch()

    def _pause(self):
        return self.completed or self.failures or self.transport.releases or self.transport.relay

    def _admit(self, request, history):
        rid = request.request_id
        native = RequestSpec(request.cell_ready_time_s, rid, request.input_tokens,
                             request.output_tokens, request.prefix_hit_tokens)
        control = self.backend.control
        if history is not None:
            control.prepare_history(rid, history)
        control.add_request(native)
        # The Engine owns the cross-Cell session tip. Native KV sees the full history.
        if (request.session_id is not None or request.context_id is not None
                or request.parent_context_id is not None):
            request = replace(request, session_id=None, context_id=None, parent_context_id=None)
        self._register_request(request)
        self._record_load()

    def advance(self, now, limit, arrivals, replies):
        loop = self.loop
        next_at = loop.next_at
        if now < loop.now_s or (next_at is not None and next_at < now):
            raise RuntimeError("Cell advanced past an external dependency")
        loop.now_s = now
        self.starts, self.completed, self.failures = [], [], []
        self.outputs = []
        self.transport.releases = []
        self.transport.relay = None
        self.counts, self.tokens, self.hits, self.content = (Counter() for _ in range(4))
        self.peak = self._kv_bytes
        for request, history in arrivals:
            try:
                self._admit(request, history)
            except (ValueError, RuntimeError) as error:
                self._failure(dict(cell_id=self.cell_id, request_id=request.request_id,
                                   time_s=now, reason=str(error)))
        grants = getattr(self.transport, "grants", None)
        if grants is not None:
            replies = grants.begin(self, replies)
        for reply in replies:
            self.transport.resume(*reply)
        if self._inflight is None and not self._closed and self.backend.has_work():
            self._request_dispatch()
        loop.run_before(limit, self._pause)
        if self.fast_plans is not None:
            # Only this RPC boundary exposes counters to the Engine.
            stats = self.fast_plans.stats
            for key, value in stats.items():
                delta = value - self.reported_stats[key]
                if delta:
                    self.counts["fast_" + key] = delta
                    self.reported_stats[key] = value
            # The execution profile is cumulative. Intermediate ISL
            # handshakes need current load and deltas, not a profile copy.
            if self.completed or self.failures or not self.transport.relay:
                self.worker_stats = self.execution.performance_stats()
            else:
                self.worker_stats = None
        return dict(starts=self.starts, completed=self.completed, failures=self.failures,
                    outputs=self.outputs, worker_stats=self.worker_stats,
                    receipts=grants.receipts if grants is not None else (),
                    releases=self.transport.releases, relay=self.transport.relay, next_at=loop.next_at,
                    counts=self.counts, tokens=self.tokens, hits=self.hits, content=self.content,
                    peak=self.peak, kv=self._kv_bytes, blocked=self._blocked)

