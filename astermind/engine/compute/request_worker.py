"""Private execution of a native Cell up to its next external dependency."""
from collections import Counter, deque
from dataclasses import replace
import heapq
from itertools import count
from types import SimpleNamespace

from astermind.engine.clock import Time
from astermind.engine.comm.operator import OperatorEstimate
from astermind.engine.timeline import nanoseconds
from src.serving.request_gen.request_stream import RequestSpec

from .fast_mode.executor import FastModeExecutor
from .fast_mode.summary import count_step
from .serving import ServingScheduler


class LocalQueue:
    """Same integer clock and tie order as Engine, with no event log or IPC."""
    def __init__(self):
        self.now_s = Time()
        self.events = []
        self.serial = count()

    def schedule(self, at, priority, kind, callback, **fields):
        if at < self.now_s:
            raise RuntimeError("Cell callback scheduled in the past")
        heapq.heappush(self.events, (at, priority, next(self.serial), callback))

    def run_before(self, limit, pause):
        while self.events:
            at = self.events[0][0]
            if (limit is not None and at >= limit) or (pause() and at > self.now_s):
                break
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
        self.private_gpu_paths = True

    def _refresh(self):
        return self.net.routes

    def submit(self, op, done, failed, *, task_id, prepared=None):
        if self.net.external(op):
            self.tasks[task_id] = done, failed
            self.releases.append((self.loop.now_s, task_id, op))
            return
        plan = prepared or self.net.detail_plan(op)
        ticks = self.net.local_ticks(op, plan)
        if ticks is None:
            raise ValueError("intra-satellite communication requires a private GPU path")
        duration = Time.from_ticks(ticks)
        e = plan.estimate
        result = OperatorEstimate(nanoseconds(duration), e.rounds, e.flow_count, 0, 0)
        self.loop.schedule(self.loop.now_s + duration, 1, "local_transfer", lambda: done(result))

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

    def plan_cell_batch(self, now):
        step = self.control.plan_step(now)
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
        executor = FastModeExecutor(net.cell_id, loop, self.transport, net.placements,
                                    on_batch_complete=self._batch)
        executor.records = deque(maxlen=0)
        executor.input_distributions = deque(maxlen=0)
        executor.link_contention = net.live
        executor.compute_timing_reference = None
        executor.portable_hardware = False
        backend = LocalBackend(control, compute)
        super().__init__(net.cell_id, loop, backend, None,
                         self._finish_request, max_model_len=options["max_model_len"],
                         storage_enabled=options["storage"], compact_session_storage=True,
                         hybrid_kv_capacity=options["capacity"], batch_executor=executor,
                         on_failure=self._failure)
        self.cell_worker = backend
        self._native_fast_plan = True
        self.steps = SimpleNamespace(count=0, native_step=self._step)
        self.on_first_execution = self._started

    def storage_rpc(self, name, *args):
        return getattr(self.backend.control, name)(*args)

    def _record_load(self):
        if self.storage_enabled and not self._closed:
            state = self.storage_rpc("storage_snapshot", True)
            self._kv_bytes = state["referenced_bytes"]
            self._sync_waiting(state["waiting_request_ids"])
        self.peak = max(self.peak, self._kv_bytes)
        self.counts["load_samples"] += 1

    def _batch(self, record):
        if record.get("status") != "failed":
            self.counts["batches"] += 1
            self.counts[record["communication_pricing"]] += 1

    def _step(self, step):
        self.audit_device()
        count_step(step, self.tokens, self.hits, self.content, self.counts)

    def _started(self, rid, start):
        self.starts.append((rid, start))

    def _finish_request(self, completion):
        self.completed.append(completion)

    def _failure(self, failure):
        self.failures.append(failure)

    def _continue_batch(self):
        # Leave the next plan open to admissions at the same completion tick.
        if not self.completed and not self.failures:
            super()._continue_batch()

    def _pause(self):
        return self.completed or self.failures or self.transport.releases

    def _admit(self, request, history):
        rid = request.request_id
        native = RequestSpec(request.cell_ready_time_s, rid, request.input_tokens,
                             request.output_tokens, request.prefix_hit_tokens)
        control = self.backend.control
        if history is not None:
            control.prepare_history(rid, history)
        control.add_request(native)
        # The Engine owns the cross-Cell session tip. Native KV sees the full history.
        self._register_request(replace(request, session_id=None, context_id=None, parent_context_id=None))
        self._record_load()

    def advance(self, now, limit, arrivals, replies):
        loop = self.loop
        if now < loop.now_s or (loop.events and loop.events[0][0] < now):
            raise RuntimeError("Cell advanced past an external dependency")
        loop.now_s = now
        self.starts, self.completed, self.failures = [], [], []
        self.transport.releases = []
        self.counts, self.tokens, self.hits, self.content = (Counter() for _ in range(4))
        self.peak = self._kv_bytes
        for request, history in arrivals:
            try:
                self._admit(request, history)
            except (ValueError, RuntimeError) as error:
                self._failure(dict(cell_id=self.cell_id, request_id=request.request_id,
                                   time_s=now, reason=str(error)))
        for reply in replies:
            self.transport.resume(*reply)
        if self._inflight is None and not self._closed and self.backend.has_work():
            self._request_dispatch()
        loop.run_before(limit, self._pause)
        return dict(starts=self.starts, completed=self.completed, failures=self.failures,
                    releases=self.transport.releases, next_at=loop.events[0][0] if loop.events else None,
                    counts=self.counts, tokens=self.tokens, hits=self.hits, content=self.content,
                    peak=self.peak, kv=self._kv_bytes, blocked=self._blocked)

