"""Stateful adaptation of the real vLLM block pool.

Native schedule/allocate/free/eviction are retained. New code supplies symbolic
session identities, translates real hits, publishes completed blocks, and imports
abstract KV copies into native cache metadata only when transfers have completed.
"""
from dataclasses import replace

from .latest_vllm_backend import LatestControlPlane, construct_scheduler
from .cell_storage import history_block_hashes
from src.serving.schedule.schedule_step import BackendStep, ScheduleStep, ScheduledRequest
from src.serving.kv_cache.kv_cache_events import KVCacheAction, KVCacheEvent


# The native record's two derived fields depend only on hit and MTP
# counters, all zero for a non-replayed single decode. All other rows
# still go through the full, validating constructor. Each copy is fresh.
_DECODE = vars(ScheduledRequest("template", "decode", 0, 1, raw_model_output_tokens=1))


def _single_decode(request_id, computed):
    if type(request_id) is not str or not request_id or type(computed) is not int or computed < 0:
        return ScheduledRequest(request_id, "decode", 0, 1, computed_tokens=computed,
                                raw_model_output_tokens=1)
    row = object.__new__(ScheduledRequest)
    data = _DECODE.copy()
    data["request_id"] = request_id
    data["computed_tokens"] = computed
    object.__setattr__(row, "__dict__", data)
    return row


def _restore_step(state, schedule, rows):
    """Restore the two already validated dataclasses and ordinary decode rows."""
    schedule["requests"] = tuple(
        _single_decode(*r) if type(r) is tuple else r for r in rows)
    plan = object.__new__(ScheduleStep)
    object.__setattr__(plan, "__dict__", schedule)
    state["schedule"] = plan
    result = object.__new__(BackendStep)
    object.__setattr__(result, "__dict__", state)
    return result


class _WireStep:
    """Private vLLM IPC encoding. No IDs, tokens or KV events are inferred."""
    def __init__(self, step, rows):
        self.step, self.rows = step, rows

    def __reduce__(self):
        state = vars(self.step).copy()
        plan = vars(state.pop("schedule")).copy()
        del plan["requests"]
        return _restore_step, (state, plan, self.rows)


class StorageControlPlane(LatestControlPlane):
    def __init__(self, config, requested, options):
        self._bind(construct_scheduler(config, requested, options), config, requested)

    @staticmethod
    def native_030_layout(scheduler_cache, worker_caches, block_size):
        """Inspect the allocator result, including leaves hidden by the Scheduler's representative."""
        from vllm.v1.kv_cache_interface import FullAttentionSpec, MLAAttentionSpec, UniformTypeKVCacheSpecs

        kinds = set()
        for cache in (scheduler_cache, *worker_caches):
            groups = cache.kv_cache_groups
            if len(groups) != 1:
                raise NotImplementedError(
                    f"Fast Mode session storage requires one full-prefix native KV group; found {len(groups)} groups")
            spec = groups[0].kv_cache_spec
            members = tuple(spec.kv_cache_specs.values()) if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,)
            if not members:
                raise NotImplementedError("Fast Mode session storage requires native KV group members")
            for member in members:
                kind = type(member)
                if (kind not in (FullAttentionSpec, MLAAttentionSpec)
                        or not member.prefix_cacheable or member.non_causal
                        or member.sliding_window is not None or member.attention_chunk_size is not None
                        or member.tokens_per_state != 1):
                    raise NotImplementedError(
                        f"Fast Mode session storage requires full-prefix attention; unsupported {kind.__name__} layout")
                if member.block_size != block_size:
                    raise NotImplementedError(
                        f"Native KV page width {member.block_size} differs from the session block width {block_size}")
                kinds.add(kind)
        if len(kinds) != 1:
            raise NotImplementedError("Fast Mode session storage requires one native attention cache layout across workers")
        return "mla" if kinds == {MLAAttentionSpec} else "paged_varlen"

    @classmethod
    def from_native_030(cls, scheduler, config, requested, runtime_info, *, attention_layout):
        if not scheduler.cache_config.enable_prefix_caching:
            raise ValueError("Fast Mode session storage requires native prefix caching")
        if scheduler.hash_block_size != config.kv_block_size_tokens:
            raise ValueError("Native prefix hash width disagrees with the session block width")
        plane = cls.__new__(cls)
        plane.scheduler_config = requested
        plane.runtime_info = {**runtime_info, "requested_prefix_caching": True, "effective_prefix_caching": True,
                              "session_storage": True, "prefix_oracle_mode": "symbolic_session_hashes",
                              "session_cache_layout": attention_layout}
        scheduler.orbitserve_capacity = dict(runtime_info["native_allocation"])
        plane._bind(scheduler, config, replace(requested, enable_prefix_caching=True))
        plane.attention_layout = attention_layout
        return plane

    def _bind(self, scheduler, config, requested):
        self.scheduler = scheduler
        self.config = replace(config, num_kv_blocks=self.scheduler.orbitserve_capacity["num_kv_blocks"])
        # Grouped session controls override this with their shared arena page size.
        self.bytes_per_page = config.kv_block_size_tokens * config.kv_bytes_per_token
        self.requested = requested
        self.attention_layout = "paged_varlen"
        self.specs, self.highwater, self.histories = {}, {}, {}
        self.pending, self.index = None, 0
        self.ready_hashes = {}
        self.exports, self.imports = {}, {}
        self.records = []
        self._published = {}
        self._append_only = None
        self._parked = None
        self.version = 0

    def begin_fast_prediction(self):
        """Scope the kernel source check to the private offline Cell.

        This worker runs one immutable simulation synchronously, just like
        Uni3Sim's serving loop. The native scope verifies the source again
        at shutdown. It does not store predictions or skip operand checks.
        """
        if (not getattr(self, "_omit_record_history", False)
                or getattr(self, "_fast_source_lifetime", None) is not None):
            return
        from contextlib import ExitStack
        from src.kernel.memory_access_builder import memory_prediction_source_scope
        stack = ExitStack()
        stack.enter_context(memory_prediction_source_scope())
        self._fast_source_lifetime = stack

    def close(self):
        try:
            self.scheduler.shutdown()
        finally:
            lifetime = getattr(self, "_fast_source_lifetime", None)
            if lifetime is not None:
                self._fast_source_lifetime = None
                lifetime.close()

    @property
    def pool(self):
        return self.scheduler.kv_cache_manager.block_pool

    def prepare_history(self, request_id, history):
        if request_id in self.histories or request_id in self.specs:
            raise ValueError("duplicate request history")
        self.histories[request_id] = history

    def _prefix_hash_block_size(self):
        return self.config.kv_block_size_tokens

    def add_request(self, spec):
        from vllm import SamplingParams
        from vllm.v1.request import Request
        if spec.request_id in self.specs or spec.output_tokens < 1:
            raise ValueError("unique positive-output requests required")
        history = self.histories.get(spec.request_id)
        if spec.prefix_hit_tokens and history is None:
            raise ValueError("a claimed hit without a session identity is unsupported")
        if history is not None and not self.requested.enable_prefix_caching:
            raise ValueError("session reuse requires enable_prefix_caching")
        hash_block_size = self._prefix_hash_block_size()
        def hasher(request):
            identity = history or {"session_id": f"request:{spec.request_id}",
                                   "context_id": spec.request_id,
                                   "token_keys": tuple(f"input:{i}" for i in range(spec.input_tokens))}
            keys = identity["token_keys"] + tuple(
                f"{identity['context_id']}:output:{i}" for i in range(len(request.output_token_ids)))
            full = history_block_hashes({**identity, "token_keys": keys}, hash_block_size)
            return full[len(request.block_hashes):]
        if getattr(self, "_fast_steps_enabled", False):
            from .offline.prefix import incremental_hasher
            hasher = incremental_hasher(history, spec, hash_block_size, bulk=True)
        elif (getattr(self, "_fast_grouped_transport", False)
              and not self.runtime_info.get("incremental_session_hash")):
            # Grouped backends can hash at a smaller granularity than the
            # configured pool. Use the same native span as the full chain.
            from .offline.prefix import incremental_hasher
            hasher = incremental_hasher(history, spec, hash_block_size)
        request = Request(spec.request_id, [0] * spec.input_tokens,
                          SamplingParams(max_tokens=spec.output_tokens, ignore_eos=True), None,
                          arrival_time=spec.arrival_time_s,
                          block_hasher=hasher if self.requested.enable_prefix_caching else None,
                          session_id=None if history is None else history["session_id"])
        self.scheduler.add_request(request)
        self._parked = None
        self.specs[spec.request_id] = spec
        self.highwater[spec.request_id] = 0
        self.version += 1

    def _record(self, rid, state, **extra):
        # ServingScheduler consumes admission failures from the records.
        if getattr(self, "_omit_record_history", False) and state != "capacity_unsatisfiable":
            return
        request = self.scheduler.requests.get(rid)
        self.records.append({"request_id": rid, "state": state,
                             "known_context_tokens": None if request is None else request.num_tokens,
                             "free_blocks": self.pool.get_num_free_blocks(),
                             "watermark_blocks": self.scheduler.kv_cache_manager.watermark_blocks,
                             **extra})

    def _native_block_lists(self):
        # The pinned synchronous full-attention manager holds a live
        # reference to every block until preemption, abort or free.
        # Sliding windows, hybrid/grouped caches and other adapters do
        # not have this append-only property.
        if self._append_only is None:
            self._append_only = False
            if type(self) is StorageControlPlane and getattr(self, "_fast_steps_enabled", False):
                from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
                managers = self.scheduler.kv_cache_manager.coordinator.single_type_managers
                if len(managers) == 1 and type(managers[0]) is FullAttentionManager:
                    self._append_only = managers[0].req_to_blocks
        return self._append_only

    def plan_local_step(self, now):
        """Local prediction consumes the step itself, without any pipe encoding."""
        return self.plan_step(now, wire=False)

    def plan_step(self, now, *, wire=True):
        if self.pending is not None:
            raise RuntimeError("one in-flight batch only")
        if not self.has_work():
            return None
        live = self._native_block_lists()
        # Only the pre-schedule count is used. The allocator may extend
        # its list in place during schedule(), so snapshot the integer.
        # A synchronous full-attention worker can have a long queue of
        # requests which hold no pages. Preserve their original admission
        # records until the native Scheduler selects them. Only running
        # requests can be preempted. On a preemption take the old-order
        # path, so the evicted IDs and RELEASE events keep their order.
        parked = self._parked
        requests = self.scheduler.requests
        if parked is not None:
            running = self.scheduler.running
            if len(parked) + len(running) != len(requests):
                parked = self._parked = None
        if parked is None:
            before = {rid: (r.num_computed_tokens, r.status.name,
                            len(self.blocks(rid)) if live is False else len(live.get(rid, ())), r.num_tokens)
                      for rid, r in requests.items()}
            if (live is not False and getattr(self, "_omit_record_history", False)
                    and len(requests) > len(self.scheduler.running) + 16):
                pending = {rid: row for rid, row in before.items() if row[1] != "RUNNING"}
                if (len(pending) + len(self.scheduler.running) == len(requests)
                        and all(not row[0] and not row[2] and row[1] in ("WAITING", "PREEMPTED")
                                for row in pending.values())):
                    self._parked = pending
        else:
            before = {r.request_id: (r.num_computed_tokens, r.status.name,
                                     len(live.get(r.request_id, ())), r.num_tokens) for r in running}
        native = self.scheduler.schedule()
        candidates = before.items()
        if self._parked is not None:
            for rid in native.num_scheduled_tokens:
                saved = self._parked.pop(rid, None)
                if saved is not None:
                    before[rid] = saved
            if native.preempted_req_ids:
                candidates = ((rid, before[rid]) for rid in requests if rid in before)
                self._parked = None
            elif not self._parked or len(self._parked) + len(self.scheduler.running) != len(requests):
                self._parked = None
        events, preempted = [], []
        for rid, (computed, status, previous_count, _) in candidates:
            r = self.scheduler.requests[rid]
            if status != "PREEMPTED" and r.status.name == "PREEMPTED":
                preempted.append(rid)
                self._record(rid, "preempted_recompute", time_s=now)
                self._published.pop(rid, None)
                if previous_count:
                    events.append(self.kv_event(rid, KVCacheAction.RELEASE, 0, previous_count))
        if not native.num_scheduled_tokens:
            self.version += 1
            for rid, r in self.scheduler.requests.items():
                if r.is_finished():
                    continue
                needed = (r.num_tokens + self.config.kv_block_size_tokens - 1) // self.config.kv_block_size_tokens
                admission_limit = self.pool.num_gpu_blocks - 1
                reason = "capacity_unsatisfiable" if needed > admission_limit else "waiting_for_capacity_or_resource"
                self._record(rid, reason, time_s=now, required_context_blocks=needed,
                             admission_capacity_blocks=admission_limit)
            return None
        scheduled, generated, finished, token_ids = [], {}, [], []
        fast_rows = getattr(self, "_fast_steps_enabled", False)
        wire_rows = [] if fast_rows and wire else None
        omit_records = getattr(self, "_omit_record_history", False)
        for rid, count in native.num_scheduled_tokens.items():
            old_computed, status, previous_count, generation_boundary = before[rid]
            r = self.scheduler.requests[rid]
            computed = r.num_computed_tokens - count
            if count == 1:
                token_ids.append(r.all_token_ids[computed])
            else:
                token_ids.extend(r.all_token_ids[computed:computed + count])
            adopted = max(0, computed - old_computed)
            phase = "prefill" if computed < self.specs[rid].input_tokens else "decode"
            emit = int(r.num_computed_tokens >= generation_boundary)
            recomputed = max(0, min(r.num_computed_tokens, self.highwater[rid]) - computed)
            input_count = min(count, max(0, self.specs[rid].input_tokens - computed)) if phase == "prefill" else 0
            trace_hit = max(self.specs[rid].prefix_hit_tokens, adopted)
            if (fast_rows and phase == "decode" and type(count) is int and count == emit == 1
                    and not (recomputed or adopted or trace_hit) and status == "RUNNING"):
                scheduled.append(_single_decode(rid, computed))
                if wire_rows is not None:
                    wire_rows.append((rid, computed))
            else:
                scheduled.append(ScheduledRequest(rid, phase, input_count, count - input_count,
                                 computed_tokens=computed, recomputed_tokens=recomputed,
                                 resumed_from_preemption=status == "PREEMPTED",
                                 trace_prefix_hit_tokens=trace_hit, scheduler_prefix_hit_tokens=adopted,
                                 raw_model_output_tokens=emit))
                if wire_rows is not None:
                    wire_rows.append(scheduled[-1])
            generated[rid] = emit
            if live is False:
                new_blocks = self.blocks(rid)
            elif omit_records:
                new_blocks = live.get(rid, ())
            else:
                new_blocks = [b.block_id for b in live.get(rid, ())]
            old_count = previous_count + adopted // self.config.kv_block_size_tokens
            if len(new_blocks) > old_count:
                events.append(self.kv_event(rid, KVCacheAction.ALLOCATE, old_count, len(new_blocks)))
            if adopted:
                events.append(KVCacheEvent(rid, KVCacheAction.HIT, "hbm", 0, adopted,
                                           adopted * self.config.kv_bytes_per_token))
            if input_count:
                events.append(KVCacheEvent(rid, KVCacheAction.MISS, "hbm", computed,
                                           computed + input_count, input_count * self.config.kv_bytes_per_token))
            self.highwater[rid] = max(self.highwater[rid], r.num_computed_tokens)
            if not omit_records:
                self._record(rid, "scheduled", time_s=now, effective_prefix_hit_tokens=adopted,
                             requested_new_blocks=max(0, len(new_blocks) - old_count),
                             referenced_block_ids=new_blocks if live is not False else list(new_blocks))
            if len(r.output_token_ids) + emit == self.specs[rid].output_tokens:
                finished.append(rid)
                if new_blocks:
                    events.append(self.kv_event(rid, KVCacheAction.RELEASE, 0, len(new_blocks)))
        if not omit_records:
            for rid in set(before) - set(native.num_scheduled_tokens):
                request = self.scheduler.requests[rid]
                state = "waiting" if request.status.name != "RUNNING" else "running_not_scheduled"
                self._record(rid, state, time_s=now)
        step = BackendStep(ScheduleStep(f"{self.config.pool_name}:{self.index}", self.config.pool_name,
                            tuple(scheduled), tuple(finished), tuple(preempted), self.attention_layout), tuple(events), generated,
                           embedding_token_ids=tuple(token_ids), embedding_token_source="vllm_length_only_simulation")
        if wire_rows is not None:
            self._wire_step = _WireStep(step, wire_rows)
        self.pending = (step, native)
        self.index += 1
        self.version += 1
        return step

    def complete_step(self, step, now, **flags):
        # Publication is fenced by actual simulated completion, before native free.
        live = self._native_block_lists()
        for rid in step.generated_tokens:
            r = self.scheduler.requests[rid]
            full = r.num_computed_tokens // self.config.kv_block_size_tokens
            if live is False:
                for block_id in self.blocks(rid)[:full]:
                    block = self.pool.blocks[block_id]
                    if block.block_hash is not None:
                        self.ready_hashes[block_id] = block.block_hash
                continue
            blocks = live.get(rid, ())
            start = self._published.get(rid, 0)
            stop = min(full, len(blocks))
            if start > stop:
                start = 0
            # A missing digest must be retried on the next completion.
            cursor = start
            for i in range(start, stop):
                block = blocks[i]
                if block.block_hash is not None:
                    self.ready_hashes[block.block_id] = block.block_hash
                    if i == cursor:
                        cursor += 1
            self._published[rid] = cursor
        for rid in step.finished_request_ids:
            self._published.pop(rid, None)
        result = super().complete_step(step, now, **flags)
        self.version += 1
        return result

    def _ready_block(self, digest):
        blocks = self.pool.get_cached_block(digest, [0])
        if not blocks:
            return None
        block = blocks[0]
        return block if self.ready_hashes.get(block.block_id) == block.block_hash else None

    def inspect_prefix(self, history, input_tokens=None):
        hashes, ids = history_block_hashes(history, self.config.kv_block_size_tokens), []
        for digest in hashes:
            block = self._ready_block(digest)
            if block is None:
                break
            ids.append(block.block_id)
        resident = len(ids) * self.config.kv_block_size_tokens
        effective = resident if input_tokens is None else min(resident, max(0, input_tokens - 1) // self.config.kv_block_size_tokens * self.config.kv_block_size_tokens)
        return {"resident_prefix_tokens": resident, "effective_prefix_hit_tokens": effective,
                "block_ids": ids, "bytes": resident * self.config.kv_bytes_per_token, "state_version": self.version}

    def local_kv_bytes(self):
        """Read physical occupancy directly, including shared and reserved pages."""
        pool = self.pool
        return (pool.num_gpu_blocks - 1 - pool.get_num_free_blocks()) * self.bytes_per_page

    def _compact_state(self, waiting):
        free = self.pool.get_num_free_blocks()
        referenced = self.pool.num_gpu_blocks - 1 - free
        return {"referenced_bytes": referenced * self.config.kv_block_size_tokens
                * self.config.kv_bytes_per_token,
                "free_or_reclaimable_blocks": free,
                "waiting_request_ids": waiting}

    _wire_queue_view = None

    def compact_transport_snapshot(self):
        """Piggyback snapshot only. Queue contents are private to the pipe."""
        if type(self) is not StorageControlPlane or self._parked is None:
            self._wire_queue_view = None
            return self.storage_snapshot(True)
        # _parked is a private dict that is only popped, never extended.
        # Add, abort or preemption invalidates it. Retain the object to
        # avoid identity reuse. Always read the native free block count.
        view = self._wire_queue_view
        if view is None or view[0] is not self._parked or len(view[1]) != len(self._parked):
            self._wire_queue_view = view = self._parked, list(self._parked)
        return self._compact_state(view[1])

    def storage_snapshot(self, compact=False):
        if compact:
            waiting = (list(self._parked) if self._parked is not None else
                       [rid for rid, request in self.scheduler.requests.items()
                        if request.status.name != "RUNNING"])
            return self._compact_state(waiting)
        blocks = [b for b in self.pool.blocks if not b.is_null]
        referenced = sum(b.ref_cnt > 0 for b in blocks)
        cached = sum(b.block_hash is not None and self.ready_hashes.get(b.block_id) == b.block_hash for b in blocks)
        evictable_cached = sum(b.ref_cnt == 0 and b.block_hash is not None and self.ready_hashes.get(b.block_id) == b.block_hash for b in blocks)
        size = self.config.kv_block_size_tokens * self.config.kv_bytes_per_token
        return {"source": "native_vllm_block_pool", "state_version": self.version,
                "capacity": self.scheduler.orbitserve_capacity, "total_blocks": self.pool.num_gpu_blocks,
                "usable_blocks": len(blocks), "referenced_unique_blocks": referenced,
                "referenced_bytes": referenced * size, "free_or_reclaimable_blocks": self.pool.get_num_free_blocks(),
                  "kv_cache_usage": self.scheduler.kv_cache_manager.usage,
                "ready_cached_blocks": cached, "evictable_cached_blocks": evictable_cached,
                "migration_reserved_blocks": sum(len(t["new"]) for t in self.imports.values()),
                "waiting_request_ids": [rid for rid, r in self.scheduler.requests.items() if r.status.name != "RUNNING"],
                "running_request_ids": [rid for rid, r in self.scheduler.requests.items() if r.status.name == "RUNNING"],
                "records": list(self.records)}

    def abort_request(self, request_id):
        from vllm.v1.request import RequestStatus
        if self.pending is not None:
            raise RuntimeError("cannot abort while a batch is executing")
        self.scheduler.finish_requests(request_id, RequestStatus.FINISHED_ABORTED)
        self._parked = None
        self._published.pop(request_id, None)
        self.version += 1

    def export_prefix(self, transfer_id, history, mode="copy"):
        if transfer_id in self.exports:
            return self.exports[transfer_id]["payload"]
        hashes, blocks = [], []
        for digest in history_block_hashes(history, self.config.kv_block_size_tokens):
            block = self._ready_block(digest)
            if block is None:
                break
            if mode == "move" and block.ref_cnt:
                raise ValueError("move requires an unreferenced source prefix")
            hashes.append(digest)
            blocks.append(block)
        if not blocks:
            raise ValueError("source has no ready complete prefix")
        self.pool.touch(blocks)
        payload = {"hashes": tuple(hashes), "block_bytes": self.config.kv_block_size_tokens * self.config.kv_bytes_per_token,
                   "history": history, "source_block_ids": tuple(b.block_id for b in blocks)}
        self.exports[transfer_id] = {"payload": payload, "blocks": blocks}
        self.version += 1
        return payload

    def reserve_import(self, transfer_id, payload):
        if transfer_id in self.imports:
            return self.imports[transfer_id]["result"]
        existing, missing = [], []
        for digest in payload["hashes"]:
            block = self._ready_block(digest)
            if block is None:
                missing.append(digest)
            else:
                existing.append(block)
        self.pool.touch(existing)
        if missing and len(missing) + self.scheduler.kv_cache_manager.watermark_blocks > self.pool.get_num_free_blocks():
            self.pool.free_blocks(existing)
            return {"accepted": False, "reason": "target_capacity_temporarily_unavailable"}
        new = self.pool.get_new_blocks(len(missing))
        result = {"accepted": True, "missing_blocks": len(new), "bytes": len(new) * payload["block_bytes"]}
        self.imports[transfer_id] = {"existing": existing, "new": new, "hashes": missing, "result": result}
        self.version += 1
        return result

    def commit_import(self, transfer_id):
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
        state = self.imports.pop(transfer_id)
        for digest, block in zip(state["hashes"], state["new"], strict=True):
            # Version-specific adapter seam: attach imported symbolic data to native APC.
            self.pool._insert_block_hash(make_block_hash_with_group_id(digest, 0), block,
                                         self.config.kv_block_size_tokens)
            self.ready_hashes[block.block_id] = block.block_hash
        self.pool.free_blocks(state["new"] + state["existing"])
        self.version += 1

    def rollback_import(self, transfer_id):
        state = self.imports.pop(transfer_id, None)
        if state is not None:
            self.pool.free_blocks(state["new"] + state["existing"])
            self.version += 1

    def release_export(self, transfer_id, move=False):
        state = self.exports.pop(transfer_id, None)
        if state is None:
            return {"removed_blocks": 0, "retained_blocks": 0}
        removable = [b for b in state["blocks"] if move and b.ref_cnt == 1]
        if removable:
            self.pool.evict_blocks({b.block_id for b in removable})
        self.pool.free_blocks(state["blocks"])
        self.version += 1
        return {"removed_blocks": len(removable), "retained_blocks": len(state["blocks"]) - len(removable)}
