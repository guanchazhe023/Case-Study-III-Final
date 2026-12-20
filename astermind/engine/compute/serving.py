"""Drive dev's Scheduler and publish request progress for one Cell."""

from dataclasses import asdict
from astermind.engine.clock import ClockLog
from typing import Callable

from astermind.engine.cell_events import (
    CellCompletion, CellEventLoop, CellRequest, CellTokenOutput, DISPATCH, NOTIFY,
)
from src.serving.kv_cache.kv_cache_events import KVCacheAction
from src.serving.request_gen.request_stream import RequestSpec

from .cell_storage import SessionHistoryStore
from .runtime import create_midlayer_runtime, prepare_scheduled_step


class ServingScheduler:
    request_driver = None
    on_first_execution = None
    cell_worker = None
    detail_config = None
    worker_stats = None
    defer_performance_stats = False

    def supports_cell_compute(self):
        from src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess

        control = getattr(self.backend, "_control_plane", None)
        detail = self.detail_config
        return (isinstance(control, VLLM030SchedulerProcess) and detail is not None
                and detail.data_parallel_size == 1 and not detail.host_launch_profile_file)

    def bind_cell_compute(self, placement, *, request_paths=None):
        """Select a single existing native process, never spawn a second worker."""
        if placement == "engine" or self.cell_worker is not None:
            return
        if not self.supports_cell_compute():
            if placement == "cell":
                raise ValueError(f"{self.cell_id}: Cell compute requires colocated device-only DP1 vLLM 0.30")
            return
        control, executor = self.backend._control_plane, self.batch_executor
        # A batch worker needs only the physical ownership map. ISL state
        # stays in the Engine and is consulted when the transfer is released.
        paths = request_paths if request_paths is not None else {
            (p.pool_name, p.rank): p.satellite_id for p in executor.placements.values()}
        control.bind_cell_compute(("detail", self.detail_config, paths))
        self.cell_worker = executor.cell_worker = control

    def __init__(self, cell_id: str, loop: CellEventLoop, backend, execution,
                 on_complete: Callable[[CellCompletion], None], *, max_model_len: int,
                 on_output: Callable[[CellTokenOutput], None] | None = None,
                 on_failure: Callable[[dict], None] | None = None,
                 history_store=None, storage_enabled=False, batch_executor,
                 hybrid_kv_capacity=None, compact_session_storage=False):
        if backend.config.scheduler_pipeline_depth != 1:
            raise NotImplementedError("requires a depth-one backend")
        if not callable(on_complete) or not cell_id:
            raise ValueError("completion callback and cell ID required")
        if batch_executor.loop is not loop:
            raise ValueError("Cell and network executor must share the same event loop")
        self.cell_id = cell_id
        self.loop = loop
        self.backend = backend
        self.execution = execution
        self.max_model_len = max_model_len
        self._on_complete = on_complete
        if on_output is not None and not callable(on_output):
            raise TypeError("output callback must be callable")
        self._on_output = on_output
        self._requests = {}
        self._progress = {}
        self._waiting = set()
        self._completed = set()
        self._failed = set()
        if on_failure is not None and not callable(on_failure):
            raise TypeError("failure callback must be callable")
        self._on_failure = on_failure
        self._kv_bytes = 0
        self._kv_capacity = hybrid_kv_capacity
        self._kv_event_scope = "representative_rank"
        if getattr(batch_executor, "legacy_session_layout", False):
            model = getattr(execution, "model", None)
            model_type = getattr(model, "model_type", None)
            if getattr(model, "attention_layout", None) == "hybrid_kda_mla":
                from .offline.source_memory import native_kv_event_ceiling
                self._kv_capacity = native_kv_event_ceiling(backend, hybrid=True)
                self._kv_event_scope = "native_hybrid_group_page_events"
            elif (getattr(backend, "data_parallel_size", 1) > 1
                  and (model_type in ("deepseek_v3", "kimi_k2", "qwen3_moe")
                       or model_type == "glm_moe_dsa" and model.weight_dtype == "fp8")):
                from .offline.source_memory import native_kv_event_ceiling
                self._kv_capacity = native_kv_event_ceiling(backend, hybrid=False)
                self._kv_event_scope = "native_dp_group_page_events"
        self._inflight = None
        self._dispatch_pending = False
        self._closed = False
        self._pool_failure = None
        self.history_store = history_store if history_store is not None else SessionHistoryStore()
        self.storage_enabled = storage_enabled
        self._fast_session_storage = compact_session_storage
        model = getattr(execution, "model", None)
        self._native_only_prefix = compact_session_storage and (
            getattr(model, "attention_layout", None) == "hybrid_kda_mla"
            or getattr(model, "model_type", None) == "deepseek_v4")
        self._migration_pause = None
        self._blocked = False
        self.state_records = ClockLog()
        self.steps = ClockLog()
        self.load_history = ClockLog()
        self.batch_executor = batch_executor
        self._native_fast_plan = False
        self._step_record = asdict

    @classmethod
    def create(cls, cell_id, loop, config, on_complete, *, on_output=None, on_failure=None,
               history_store=None, batch_executor):
        backends, execution, storage_enabled = create_midlayer_runtime(config)
        backend = backends["main"]
        try:
            hybrid_kv_capacity = None
            if (config.compute_mode != "fast_mode" and config.scheduler_adapter == "vllm_0_30"
                    and execution.model.attention_layout == "hybrid_kda_mla"):
                info = backend.runtime_info
                replicas = info.get("replicas", (info,))
                # The scheduler reports one representative KV arena per replica.
                hybrid_kv_capacity = sum(max(replica["shared_cache_arena_bytes_by_rank"])
                                         for replica in replicas)
            scheduler = cls(cell_id, loop, backend, execution, on_complete,
                       max_model_len=config.max_model_len, on_output=on_output,
                       on_failure=on_failure,
                       history_store=history_store, storage_enabled=storage_enabled,
                       batch_executor=batch_executor, hybrid_kv_capacity=hybrid_kv_capacity,
                       compact_session_storage=storage_enabled and (
                           config.compute_mode == "fast_mode" or config.scheduler_adapter == "vllm_0_30"))
            # Preserve the ordinary worker for grouped and hybrid KV.
            # create_midlayer_runtime resolves Fast "auto" to native
            # 0.30 on a private config copy. Check the actual worker,
            # leaving all scheduler limits and chunking choices intact.
            from src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess
            control = getattr(backend, "_control_plane", None)
            native_fast = (config.compute_mode == "fast_mode"
                           and (config.scheduler_adapter == "vllm_0_30"
                                or config.scheduler_adapter == "auto"
                                and isinstance(control, VLLM030SchedulerProcess))
                           and config.data_parallel_size == 1)
            scheduler._native_fast_plan = native_fast and (
                not storage_enabled or
                backend.runtime_info.get("session_cache_layout") in ("mla", "paged_varlen"))
            if scheduler._native_fast_plan:
                from .offline.records import step_record
                scheduler._step_record = step_record
                if hasattr(control, "enable_fast_steps"):
                    control.enable_fast_steps()
            return scheduler
        except BaseException:
            backend.close()
            raise

    def submit_ready_request(self, request: CellRequest):
        if self._closed:
            if self._pool_failure is not None:
                self._notify_failure(request.request_id,self._pool_failure)
                return
            raise RuntimeError("cell is closed")
        if not isinstance(request, CellRequest) or request.cell_ready_time_s != self.loop.now_s:
            raise ValueError("submit only at the actual ready event")
        if request.request_id in self._requests:
            raise ValueError("duplicate cell request ID")
        if request.input_tokens + request.output_tokens > self.max_model_len:
            raise ValueError("request exceeds configured context")
        if request.prefix_hit_tokens and not self.storage_enabled:
            raise NotImplementedError("prefix reuse requires the storage adapter")
        if request.prefix_hit_tokens and self._native_only_prefix:
            raise ValueError("hybrid prefix hits are discovered by the native scheduler; omit the prefix hint")
        history = self.history_store.prepare(request)
        if self.request_driver is not None:
            if history is not None and not self.storage_enabled:
                self.history_store.abort(request)
                raise NotImplementedError("session caching requires the storage adapter")
            self.request_driver.admit(self.cell_id, request, history)
            self._register_request(request)
            return
        packed = (self.cell_worker is not None and self._fast_session_storage
                  and self.cell_worker._fast_steps)
        if history is not None and not packed:
            if not self.storage_enabled:
                self.history_store.abort(request)
                raise NotImplementedError("session caching requires the storage adapter")
            try:
                self.storage_rpc("prepare_history", request.request_id, history)
            except BaseException:
                self.history_store.abort(request)
                raise
        native = RequestSpec(request.cell_ready_time_s, request.request_id,
                             request.input_tokens, request.output_tokens, request.prefix_hit_tokens)
        try:
            if packed:
                self.backend.add_request(native, cell_history=history)
            else:
                self.backend.add_request(native)
        except BaseException:
            self.history_store.abort(request)
            raise
        self._register_request(request)
        self._record_load()
        self._request_dispatch()

    def _register_request(self, request):
        self._requests[request.request_id] = request
        self._progress[request.request_id] = {
            "first_execution_s": None, "first_token_s": None, "last_token_s": None,
            "generated_tokens": 0, "prefill_active_s": 0.0, "decode_active_s": 0.0,
        }
        if self._last_queue_view is not None:
            self._last_queue_view = None
        self._waiting.add(request.request_id)

    def _request_dispatch(self):
        if self._closed or self._inflight is not None or self._dispatch_pending or self._migration_pause is not None:
            return
        self._dispatch_pending = True
        self.loop.schedule(self.loop.now_s, DISPATCH, "batch:dispatch", self._dispatch,
                           owner_id=self.cell_id, metadata={"pool_name": self.backend.config.pool_name})

    def _dispatch(self, *, continuing=False):
        self._dispatch_pending = False
        if self._closed or self._inflight is not None or self._migration_pause is not None:
            return
        # Native vLLM 0.30 plan_step itself checks has_work before schedule.
        # Avoid a separate process round trip for every productive Fast step.
        native_check = self.cell_worker is not None or (continuing and self._native_fast_plan)
        if not native_check and not self.backend.has_work():
            return
        if self.cell_worker is not None:
            step, plan = self.cell_worker.plan_cell_batch(self.loop.now_s)
            if plan is not None and self.detail_config is not None:
                self.worker_stats = getattr(plan, "stats", None)
        else:
            step = self.backend.plan_step(self.loop.now_s)
        if step is None:
            if native_check and not self.backend.has_work():
                return
            if not self.storage_enabled:
                raise RuntimeError("native backend has work but made no causal progress")
            self._blocked = True
            state = self.storage_rpc("storage_snapshot")
            self.state_records.append({"time_s": self.loop.now_s, "state": "waiting_for_resource", "storage": state})
            failures = {r["request_id"]: r for r in state["records"]
                        if r.get("time_s") == self.loop.now_s and r["state"] == "capacity_unsatisfiable"}
            for rid, reason in failures.items():
                self.storage_rpc("abort_request", rid)
                self._failed.add(rid)
                self._waiting.discard(rid)
                self.history_store.abort(self._requests[rid])
                failure = {"cell_id": self.cell_id, "request_id": rid, "time_s": self.loop.now_s,
                           "reason": "capacity_unsatisfiable", **reason}
                self.state_records.append(failure)
                if self._on_failure is not None:
                    self.loop.schedule(self.loop.now_s, NOTIFY, f"{self.cell_id}:failure:{rid}",
                                       lambda failure=failure: self._on_failure(failure))
            if failures:
                self._blocked = self.backend.has_work()
                self._request_dispatch()
            self._record_load()
            return
        self._blocked = False
        if self.cell_worker is None:
            prompt_lengths = tuple(self._requests[row.request_id].input_tokens for row in step.schedule.requests)
            prepare_batch = getattr(self.batch_executor, "prepare_batch", None)
            plan = (prepare_batch(step, prompt_lengths) if prepare_batch is not None
                    else prepare_scheduled_step(self.execution, step, source_prompt_lengths=prompt_lengths))
        start = self.loop.now_s
        self._inflight = (step, start)
        for request_id in step.schedule.preempted_request_ids:
            if self._last_queue_view is not None:
                self._last_queue_view = None
            self._waiting.add(request_id)
        for scheduled in step.schedule.requests:
            self._waiting.discard(scheduled.request_id)
            progress = self._progress[scheduled.request_id]
            if progress["first_execution_s"] is None:
                progress["first_execution_s"] = start
                if self.on_first_execution:
                    self.on_first_execution(scheduled.request_id, start)
        self._apply_kv(step, releasing=False)
        self._record_load()
        token_count = step.schedule.token_count
        if self.cell_worker is not None:  # Colocated DP=1
            replica_tokens = (token_count,)
        else:
            pool = self.execution.deployment.worker_pools[step.schedule.pool_name]
            replica_tokens = [0] * pool.parallel_plan.config.data_parallel_size
            for row in step.schedule.requests:
                replica_tokens[row.data_parallel_rank] += row.scheduled_tokens
        self.batch_executor.start_batch(self.cell_id, step.schedule.step_id, plan,
                                       self.execution, self._complete_step,
                                       token_count=token_count, pool_name=step.schedule.pool_name,
                                       on_next_batch=self._continue_batch, replica_tokens=tuple(replica_tokens),
                                       on_failure=self._fail_step)
        if (not self.defer_performance_stats and self.cell_worker is not None
                and self.detail_config is not None and self.worker_stats is None):
            self.worker_stats = self.execution.performance_stats()

    def _notify_failure(self,request_id,detail):
        failure=dict(detail,cell_id=self.cell_id,request_id=request_id,time_s=self.loop.now_s,
                     pool_name=self.backend.config.pool_name,failure_scope='pool_fail_stop')
        self.state_records.append(failure)
        if self._on_failure is None:
            raise RuntimeError(f"pool failed without a failure consumer: {failure['reason']}")
        self.loop.schedule(self.loop.now_s,NOTIFY,f"{self.cell_id}:failure:{request_id}",
                           lambda failure=failure:self._on_failure(failure))

    def _fail_step(self,error):
        """Stop this pool rather than falsely commit a failed native step.

        The upstream SchedulerBackend contract has no abort-step operation.
        Closing its backend releases native resources; sibling Cells retain
        their own schedulers. Pending requests in this pool fail explicitly.
        """
        if self._pool_failure is not None:return
        detail=error.model_dump() if hasattr(error,'model_dump') else (
            dict(error) if isinstance(error,dict) else dict(reason=str(error)))
        detail.setdefault('reason','batch communication failed')
        self._pool_failure=detail
        self._inflight=None
        self._dispatch_pending=False
        self._blocked=False
        self._closed=True
        try:self.backend.close()
        except Exception as cleanup_error:detail['cleanup_error']=str(cleanup_error)
        self._kv_bytes=0
        affected=set(self._requests)-self._completed-self._failed
        for request_id in sorted(affected):
            self._failed.add(request_id)
            self._waiting.discard(request_id)
            self.history_store.abort(self._requests[request_id])
            self._notify_failure(request_id,detail)
        self._record_load()

    def _apply_kv(self, step, *, releasing):
        if self.storage_enabled:
            if self._native_fast_plan:
                # _record_load reads the native snapshot before dispatch or
                # output callbacks. No KV consumer runs between these calls.
                return
            # Shared blocks and retained caches cannot be accounted by summing
            # per-request ALLOCATE/RELEASE; the native pool is authoritative.
            args = (True,) if self._fast_session_storage else ()
            self._kv_bytes = self.storage_rpc("storage_snapshot", *args)["referenced_bytes"]
            return
        for event in step.kv_cache_events:
            if event.action == KVCacheAction.ALLOCATE and not releasing:
                self._kv_bytes += event.bytes
            elif event.action == KVCacheAction.RELEASE:
                # Native preemption frees blocks at planning; terminal output
                # frees its blocks only when that step is completed.
                terminal_release = event.request_id in step.finished_request_ids
                if releasing == terminal_release:
                    self._kv_bytes -= event.bytes
            elif event.action in (KVCacheAction.LOAD, KVCacheAction.EVICT):
                raise NotImplementedError("offload/migration is outside first cell scope")
        capacity = self._kv_capacity
        if capacity is None:
            capacity = (self.backend.config.num_kv_blocks * self.backend.config.kv_block_size_tokens
                        * self.backend.config.kv_bytes_per_token)
        if not 0 <= self._kv_bytes <= capacity:
            raise RuntimeError("KV event accounting exceeds the configured capacity")

    def _can_pair(self, step):
        pair = getattr(self, "_fast_pair", None)
        return (pair is not None and not pair[1] and not self._dispatch_pending
                and self._migration_pause is None and not self._closed
                and not step.finished_request_ids
                and all(self._progress[r.request_id]["generated_tokens"] > 0
                        and r.phase == "decode" for r in step.schedule.requests))

    def _seal_resume(self, end):
        step = self._inflight[0]
        if self._can_pair(step):
            plane, _, counts = self._fast_pair
            plane.submit_fenced_resume(step, end)
            counts["overlapped_steps"] += 1

    def _complete_step(self, end):
        if self._pool_failure is not None:return
        if self._inflight is None:
            raise RuntimeError("duplicate step completion")
        step, start = self._inflight
        if end != self.loop.now_s:
            raise RuntimeError("step completion at wrong time")
        elapsed = end - start
        for scheduled in step.schedule.requests:
            self._progress[scheduled.request_id][f"{scheduled.phase}_active_s"] += elapsed
        pair = getattr(self, "_fast_pair", None)
        # Only a non-terminal decode with no first delivery, listener,
        # migration or external callback can enter the synchronous resume.
        # No simulated time elapses here. A newly arrived request already
        # in the native waiting queue remains eligible for the next plan.
        if self._can_pair(step):
            pair[0].complete_for_resume(step, end)
            pair[2]["paired_steps"] += 1
        else:
            self.backend.complete_step(step, end)
        native_step = getattr(self.steps, "native_step", None)
        if native_step is not None:
            self.steps.count += 1
            native_step(step)
        else:
            self.steps.append({"start_time_s": start, "end_time_s": end,
                               "step": self._step_record(step)})
        self._apply_kv(step, releasing=True)
        self._inflight = None
        outputs = []
        count_only = getattr(self, "_count_output_only", None)
        for request_id, count in step.generated_tokens.items():
            progress = self._progress[request_id]
            token_start = progress["generated_tokens"]
            progress["generated_tokens"] += count
            if count:
                if progress["first_token_s"] is None:
                    progress["first_token_s"] = end
                progress["last_token_s"] = end
                if self._on_output is None:
                    continue
                if token_start and count_only is not None:
                    # first_then_rest sends the tail at request completion.
                    # Skip only the unused output record in summary mode.
                    if count_only._attempt_current(request_id, 0):
                        count_only.outputs.count += 1
                    continue
                outputs.append(CellTokenOutput(
                    self.cell_id, request_id, token_start, count, end,
                    request_id in step.finished_request_ids,
                ))
        completions = []
        for request_id in step.finished_request_ids:
            if request_id in self._completed:
                raise RuntimeError("duplicate request completion")
            request = self._requests[request_id]
            progress = self._progress[request_id]
            expected = request.output_tokens
            if self.backend.config.is_prefill_only:
                expected = min(1, expected)
            elif self.backend.config.is_decode_only:
                expected -= 1  # Prefill has already produced the first token.
            if progress["generated_tokens"] != expected:
                raise RuntimeError("native completion emitted the wrong number of tokens")
            self._completed.add(request_id)
            self._waiting.discard(request_id)
            self.history_store.complete(request, progress["generated_tokens"])
            completions.append(CellCompletion(
                self.cell_id, request_id, request.cell_ready_time_s, progress["first_execution_s"], end,
                progress["first_token_s"], progress["last_token_s"], progress["generated_tokens"],
                progress["prefill_active_s"], progress["decode_active_s"],
            ))

        self._record_load()
        if self._on_output is not None:
            for output in outputs:
                self._on_output(output)
        for completion in completions:
            self._on_complete(completion)

    def _continue_batch(self):
        if not self._closed and not self._dispatch_pending and len(self._requests) > len(self._completed) + len(self._failed):
            if self._native_fast_plan:
                self._dispatch(continuing=True)
            else:
                self._dispatch()

    def request_progress(self, request_id):
        """Read only work committed on the Engine timeline."""
        if request_id not in self._progress:
            return {}
        phase = "active"
        if request_id in self._completed:
            phase = "completed"
        elif request_id in self._failed:
            phase = "failed"
        elif request_id in self._waiting:
            phase = "waiting"
        elif self._inflight is not None:
            for row in self._inflight[0].schedule.requests:
                if row.request_id == request_id:
                    phase = row.phase
                    break
        return dict(cell_phase=phase, generated_tokens=self._progress[request_id]["generated_tokens"])

    def load_view(self):
        """Committed state only. Safe even with a fenced prediction in flight."""
        inflight_ids = () if self._inflight is None else tuple(
            item.request_id for item in self._inflight[0].schedule.requests)
        if self.request_driver is not None:
            inflight_ids = tuple(key for key in self._requests
                                 if key not in self._waiting and key not in self._completed and key not in self._failed)
        return {
            "cell_id": self.cell_id, "time_s": self.loop.now_s,
            "pending_request_count": len(self._requests) - len(self._completed) - len(self._failed),
            "waiting_request_count": len(self._waiting),
            "scheduled_active_request_count": len(self._requests) - len(self._completed) - len(self._failed) - len(self._waiting),
            "in_flight_request_ids": inflight_ids,
            "kv_allocated_bytes": self._kv_bytes,
            "completed_request_count": len(self._completed),
            "failed_request_count": len(self._failed),
            "blocked": self._blocked,
        }

    def snapshot(self, *, compact_storage=False):
        pool = self.execution.deployment.worker_pools[self.backend.config.pool_name]
        args = (True,) if compact_storage else ()
        storage = self.storage_rpc("storage_snapshot", *args) if self.storage_enabled and not self._closed else None
        if storage is not None:
            self._waiting = set(storage["waiting_request_ids"])
            self._kv_bytes = storage["referenced_bytes"]
        return {
            **self.load_view(), "pool_name": pool.name,
            "load_source": "adapter_view_of_native_steps_and_kv_events",
            "storage": storage,
            "migration_paused": self._migration_pause,
            "pool_failure": self._pool_failure,
            "state_records": self.state_records,
            "parallelism": {
                "data_parallel_size": pool.parallel_plan.config.data_parallel_size,
                "tensor_parallel_size": pool.parallel_plan.config.tensor_parallel_size,
                "pipeline_parallel_size": pool.parallel_plan.config.pipeline_parallel_size,
                "expert_parallel_size": pool.parallel_plan.config.expert_parallel_size,
                "worker_count": len(pool.ranks),
                "kv_allocated_bytes_scope": self._kv_event_scope,
            },
            "host_timing": "native_launch_profile" if self.execution.host_launch_profiles else "device_only",
            "device_communication_timing": (
                "runtime_completion_events"
                if getattr(getattr(getattr(self.batch_executor, 'comm', None), 'policy', None),
                           'execution', 'batch_static') == 'runtime'
                else "isolated_operator_estimate"),
        }

    def report(self):
        runtime = self.backend.runtime_info
        from .provenance import contract
        return dict(native_contract=dict(model_id=self.execution.model.model_id,
                        model_config_sha256=self.execution.model.config_sha256,
                        compute_mode=getattr(self.batch_executor, "compute_mode", self.execution.prediction_method),
                        runtime_inputs=contract(self.execution.runtime_inputs)),steps=self.steps, load_history=self.load_history, final_load=self.snapshot(),
                    execution_performance=self.worker_stats or self.execution.performance_stats(),
                    scheduler_runtime=runtime if isinstance(runtime, dict) else asdict(runtime))

    _last_queue_view = None

    def _sync_waiting(self, ids):
        # Both insertions (new arrival or preemption) invalidate the view.
        # Any removals then shrink the set. A public snapshot replaces the
        # set, so it cannot match by identity. Never infer the queue from
        # a count alone: compare the complete native sequence as well.
        view = self._last_queue_view
        if (view is not None and view[0] is self._waiting
                and len(self._waiting) == len(ids) and view[1] == ids):
            return
        self._waiting = set(ids)
        self._last_queue_view = (self._waiting, ids) if len(ids) > 16 else None

    def _record_load(self):
        peaks = getattr(self.load_history, "peak_bytes", None)
        if peaks is None:
            self.load_history.append(self.snapshot(compact_storage=self._fast_session_storage))
            return
        # Keep both native compact snapshots and all of their state changes.
        # Only construction of the discarded full reporting row is skipped.
        if self.storage_enabled and not self._closed:
            args = (True,) if self._fast_session_storage else ()
            storage = self.storage_rpc("storage_snapshot", *args)
            if storage is not None:
                if self._native_fast_plan:
                    self._sync_waiting(storage["waiting_request_ids"])
                else:
                    self._waiting = set(storage["waiting_request_ids"])
                self._kv_bytes = storage["referenced_bytes"]
        self.load_history.count += 1
        if self._kv_bytes > peaks[self.cell_id] or self.cell_id not in peaks:
            peaks[self.cell_id] = self._kv_bytes

    def storage_rpc(self, name, *args):
        if not self.storage_enabled:
            raise NotImplementedError("native storage RPC requires an enabled session storage adapter")
        # M-L offers a control-plane injection seam, but not these new RPCs.
        # Access is confined here; the original VLLMBackend is not modified.
        return self.backend._control_plane.rpc(name, *args)

    def inspect_prefix(self, session_id, context_id, *, input_tokens=None):
        history = self.history_store.history(session_id, context_id)
        return self.storage_rpc("inspect_prefix", history, input_tokens)

    @property
    def storage_signature(self):
        """Require identical logical block and per-rank TP/PP partitions.

        One native allocator manages logical blocks across all worker ranks.
        NetworkKVMigration transfers each physical rank's bytes before commit.
        This does not implement redistribution between different partitions.
        """
        if not self.storage_enabled:
            raise NotImplementedError("session migration requires the native storage adapter")
        pool = self.execution.deployment.worker_pools["main"]
        plan = pool.parallel_plan.config
        geometry = self.backend.runtime_info.capacity["rank_geometry"]
        layout = tuple(sorted((row["rank"], row["layer_start"], row["layer_end"],
                               row["kv_block_bytes"]) for row in geometry))
        if {row[0] for row in layout} != set(pool.ranks):
            raise ValueError("native KV geometry must cover every physical rank")
        if len({row[3] for row in layout}) != 1:
            raise NotImplementedError("migration needs native uniform per-rank KV block sizes")
        return (self.execution.model.config_sha256, self.backend.config.kv_block_size_tokens,
                self.backend.config.kv_bytes_per_token, "bf16", plan.tensor_parallel_size,
                plan.pipeline_parallel_size, plan.expert_parallel_size, layout)

    def pause_for_migration(self, transfer_id):
        if self._closed or self._migration_pause is not None:
            raise RuntimeError("Cell already paused/closed")
        self._migration_pause = transfer_id

    def resume_after_migration(self, transfer_id):
        if self._migration_pause != transfer_id:
            raise RuntimeError("migration pause identity mismatch")
        self._migration_pause = None
        self._record_load()
        self._request_dispatch()

    def migration_memory_time(self, size_bytes, access_kind):
        if not size_bytes:
            return 0.0
        hardware = next(iter(self.execution.hardware_by_id.values()))
        bandwidth = hardware.dram_capacity_for_access(
            access_kind, active_units=hardware.num_compute_units,
            sm_freq_hz=hardware.nominal_sm_freq_hz, dram_freq_hz=hardware.nominal_dram_freq_hz)
        return size_bytes / bandwidth

    def close(self):
        if not self._closed:
            self.backend.close()
            self._closed = True
