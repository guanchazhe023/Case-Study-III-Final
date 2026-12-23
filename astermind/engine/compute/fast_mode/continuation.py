"""Fold only unobservable middle tokens inside a certified idle interval."""
from dataclasses import dataclass
from types import SimpleNamespace

from astermind.engine.clock import Time, ticks


def _resident_limit(groups, rid, computed, bound, hash_size):
    """Stay within already allocated pages and one sliding-window lifetime.

    Native scheduling processes the first token on a new page and every
    eviction. A page may be published at the end of a run, never inside it.
    """
    if computed < 1 or not hash_size or hash_size <= 0:
        return 0
    bound = min(bound, hash_size - computed % hash_size)
    for group in groups:
        block = group.block_size
        pages = group.req_to_blocks.get(rid)
        current, offset = divmod(computed, block)
        if (not offset or not pages or current >= len(pages) or pages[current].is_null):
            return 0
        bound = min(bound, block-offset)
        if hasattr(group, "sliding_window"):
            skipped = group.get_num_skipped_tokens
            first = skipped(computed-1) // block
            # Quantized eviction is monotone for a sliding-window manager.
            if bound >= 2 and skipped(computed+bound-1) // block != first:
                lo, hi = 0, bound
                while hi-lo > 1:
                    mid = (lo+hi)//2
                    if skipped(computed+mid-1) // block == first:
                        lo = mid
                    else:
                        hi = mid
                bound = lo
    return bound


def _grouped_span(control, groups, rows, bound):
    """Prove that the native allocator can service the entire fixed run.

    Count *every* new page, without taking credit for sliding-window
    recycling. A pending admission, recurrent cache, lookahead or
    asynchronous free is outside this contract.
    """
    scheduler = control.scheduler
    if (not getattr(control, "_fast_grouped_transport", False)
            or getattr(scheduler, "defer_block_free", False)
            or getattr(scheduler, "num_prefill_lookahead", 0)
            or getattr(scheduler, "enable_return_routed_experts", False)
            or any(getattr(g, "use_eagle", False) for g in groups)):
        return 0
    available = control.pool.get_num_free_blocks() - scheduler.kv_cache_manager.watermark_blocks
    if available <= 0:
        return 0
    geometry = []
    for row in rows:
        rid = row.request_id
        request = scheduler.requests.get(rid)
        if request is None or request.num_computed_tokens < 1:
            return 0
        start = request.num_computed_tokens
        for g in groups:
            pages = g.req_to_blocks.get(rid)
            size = g.block_size
            if (not pages or len(pages) != (start+size-1)//size or pages[-1].is_null
                    or rid not in g.num_cached_block):
                return 0
            geometry.append((size, len(pages)*size-start))
    while bound >= 2:
        needed = sum((bound-slack+size-1)//size for size, slack in geometry)
        if needed <= available:
            return bound
        bound //= 2
    return 0


def _grouped_transitions(groups, requests, n):
    """Union of page starts, sliding evictions and complete-page publications.

    Entries are in native token then running-row order. A different row can
    reuse a recycled block at the very same tick, so order matters.
    """
    actions = {}
    for index, req in enumerate(requests):
        start = req.num_computed_tokens
        for group in groups:
            block = group.block_size
            for offset in range(-start % block, n, block):
                key = offset, index
                actions[key] = actions.get(key, 0) | 2
            if group.enable_caching:
                for offset in range((-start-1) % block, n, block):
                    key = offset, index
                    actions[key] = actions.get(key, 0) | 4
            if hasattr(group, "sliding_window"):
                origin = group.sliding_window-1 + group.extra_retained_tokens
                first = max(origin+block-start, (origin-start) % block)
                for offset in range(first, n, block):
                    key = offset, index
                    actions[key] = actions.get(key, 0) | 1
    for (offset, index), mask in sorted(actions.items()):
        req = requests[index]
        yield req, req.num_computed_tokens+offset, mask


def _advance_groups(control, ids, groups, n):
    """Apply vLLM's actual KV operations before the final bulk schedule.

    All intermediate tokens are already hashed by Request. The coordinator
    owns allocation, retention, hashing and eviction. The subsequent native
    schedule sees resident pages and already published full blocks, and
    advances the request counters exactly once. No synthetic block IDs or
    direct edits of scheduler state are needed.
    """
    scheduler = control.scheduler
    coordinator = scheduler.kv_cache_manager.coordinator
    requests = [scheduler.requests[rid] for rid in ids]
    for req, pos, mask in _grouped_transitions(groups, requests, n):
        if mask & 1:
            coordinator.remove_skipped_blocks(req.request_id, pos, num_prompt_tokens=req.num_prompt_tokens)
        if mask & 2:
            coordinator.allocate_new_blocks(req.request_id, pos+1, pos+1)
        if mask & 4:
            coordinator.cache_blocks(req, pos+1)


def native_limit(control, step, bound, *, segmented=False):
    """Limit a length-only advance to known, synchronous, nonterminal work."""
    if (bound < 2 or not getattr(control, "_omit_record_history", False)
            or not hasattr(control, "_native_block_lists") or control.pending is not None
            or step.finished_request_ids or step.schedule.preempted_request_ids):
        return 0
    live = control._native_block_lists()
    groups = ()
    if live is False and hasattr(control, "fast_decode_pages"):
        groups = control.fast_decode_pages(step)
    if not groups and (live is False or step.embedding_token_source != "vllm_length_only_simulation"):
        return 0
    scheduler = control.scheduler
    rows = step.schedule.requests
    if (not rows or len(scheduler.requests) != len(rows)
            or len(scheduler.running) != len(rows)
            or getattr(scheduler, "num_lookahead_tokens", 0)
            or getattr(scheduler, "connector", None) is not None
            or getattr(scheduler, "num_spec_tokens", 0)):
        return 0
    bound = min(bound, scheduler.max_num_scheduled_tokens // len(rows))
    threshold = scheduler.scheduler_config.long_prefill_token_threshold
    if threshold > 0:
        bound = min(bound, threshold)
    block = control.config.kv_block_size_tokens
    # A private run can price multiple native allocations together, but
    # must commit them in time order. Reserve a conservative *count* of
    # pages for every live row, without touching the actual allocator.
    extra_pages = 0
    if not groups and (len(rows) == 1 or segmented):
        extra_pages = max(0, control.pool.get_num_free_blocks()
                          - scheduler.kv_cache_manager.watermark_blocks) // len(rows)
    grouped_bound = _grouped_span(control, groups, rows, bound) if groups else 0
    if grouped_bound:
        bound = grouped_bound
    for row in rows:
        rid = row.request_id
        req = scheduler.requests.get(rid)
        if (row.phase != "decode" or row.scheduled_tokens != 1
                or step.generated_tokens.get(rid) != 1 or req is None
                or req.num_computed_tokens != row.computed_tokens + 1
                or req.num_tokens != req.num_computed_tokens + 1
                or req.status.name != "RUNNING" or req.num_output_placeholders
                or req.spec_token_ids or req.is_prefill_chunk):
            return 0
        if groups:
            if getattr(req, "num_in_flight_tokens", 0):
                return 0
            if not grouped_bound:
                bound = _resident_limit(groups, rid, req.num_computed_tokens, bound,
                                        scheduler.hash_block_size)
        else:
            pages = len(live.get(rid, ()))
            if segmented and len(rows) > 1 and pages != (req.num_computed_tokens + block-1)//block:
                return 0
            bound = min(bound, (pages + extra_pages) * block - req.num_computed_tokens)
        bound = min(bound, scheduler.max_model_len - req.num_tokens - 1,
                    control.specs[rid].output_tokens - len(req.output_token_ids) - 1)
    return bound


@dataclass(frozen=True, slots=True)
class DecodeClock:
    """Cumulative ticks for a run of linearly growing Decode durations."""
    first: int
    growth: int
    count: int

    def elapsed(self, n):
        # Sum n durations, rounding the fractional part once per prefix.
        divisor = 2*(self.count-1)
        return n*self.first + (self.growth*n*(n-1) + divisor-1)//divisor

    def completed(self, elapsed):
        lo, hi = 0, self.count
        while lo < hi:
            mid = (lo+hi+1)//2
            if self.elapsed(mid) <= elapsed:
                lo = mid
            else:
                hi = mid-1
        return lo


def _decode_clock(programs, step, duration, n, private):
    """Reprice KV growth without stopping at every intermediate token.

    The two logical attention formulas are maxima of affine demands in
    total KV. With all other services fixed, a max-plus DAG preserves
    convexity. Matching its chord at one interior point certifies the
    interval up to clock rounding. A stream of live ISL flows does not
    have this property; only an already validated ordered tape qualifies.
    """
    if getattr(programs, "decode_entry", None) is not None or not getattr(programs, "contexts", None):
        return None
    from .decode_costs import DecodeGQA, DecodeMLA
    graph, prices = programs.repeat_entry
    groups = programs.contexts.decode_groups(programs.repeat_key, graph)
    if not groups and programs.mean_anchor_used:
        profile = programs.mean_anchor[0][0]
        if profile[0] is graph:
            groups = profile[2]
    lengths = tuple(r.computed_tokens+1 for r in step.schedule.requests)
    if (not groups or any(type(g.formula) not in (DecodeGQA, DecodeMLA)
                          or g.formula.queries != len(lengths) for g in groups)):
        return None
    if graph.remote:
        recipe = private.ordered.get(id(graph.live)) if private is not None else None
        if (recipe is None or recipe.graph is not graph.live
                or recipe.count != private.last_batch or recipe.solve(prices) != duration):
            return None
        solve = recipe.solve
    else:
        def solve(values):
            return ticks(graph.solve(values))

    def price(offset):
        current = tuple(x+offset for x in lengths)
        values = list(prices)
        for group in groups:
            cost = group.formula.seconds(current)
            if graph.remote:
                cost = ticks(cost)
            for slot in group.positions:
                values[slot] = cost
        return solve(tuple(values))

    first, last = price(1), price(n)
    if first is None or last is None or first <= 0 or last < first:
        return None
    clock = DecodeClock(first, last-first, n)
    if n > 2:
        i = (n+1)//2
        mid = price(i)
        if mid is None or abs(mid-(clock.elapsed(i)-clock.elapsed(i-1))) > 10**6:
            return None
    programs.stats["decode_clock_spans"] += 1
    return clock


@dataclass(slots=True)
class DeferredDecode:
    """An uncommitted span of homogeneous, nonterminal decode steps.

    The Engine can ignore unrelated network events. A real admission
    interrupts the span, leaving the overlapping step in flight. Neither
    the scheduler nor the clock advances speculatively.
    """
    step: object
    duration: int
    wake: Time
    operators: int
    clock: DecodeClock | None = None

    def progress(self, start, now):
        if not start <= now <= self.wake:
            raise RuntimeError("deferred decode interrupted outside its interval")
        elapsed = now.ticks-start.ticks
        if self.clock is None:
            return divmod(elapsed, self.duration)
        n = self.clock.completed(elapsed)
        return n, elapsed-self.clock.elapsed(n)


def settle_deferred(worker, now):
    """Commit elapsed tokens before calling the ordinary admission handler."""
    span, worker._deferred = worker._deferred, None
    step = span.step
    n, partial = span.progress(worker.loop.now_s, now)
    if n:
        finish = Time.from_ticks(now.ticks-partial)
        ids = list(step.generated_tokens)
        # Middle tokens only have an accounting effect in this mode.
        # Publish at the wake-up tick, never schedule a past callback.
        worker.outputs.append(SimpleNamespace(produced_time_s=now,
            count_request_ids=ids, repetitions=n, token_start=worker._progress[ids[0]]["generated_tokens"]))
        elapsed = Time.from_ticks(finish.ticks-worker.loop.now_s.ticks)
        if span.clock is None:
            commit(worker, step, n, finish, elapsed)
        else:
            commit(worker, step, n, finish, elapsed, clock=span.clock)
        worker.counts["cell_isl_logical_operators"] += span.operators*n
    if now < span.wake:
        worker.counts["decode_interruptions"] += 1
    if not partial:
        return
    # The scheduler decision for the intersected token predates the input.
    # Allocate its pages now. Deliver its real feedback at the future end,
    # then return to normal batching including the new waiting requests.
    start = worker.loop.now_s
    current = worker.backend.plan(start)
    if (current is None or current.finished_request_ids or current.schedule.preempted_request_ids
            or current.generated_tokens != step.generated_tokens
            or current.schedule.token_count != len(step.generated_tokens)):
        raise RuntimeError("unexpected native schedule during decode interruption")
    worker._inflight = current, start
    worker._apply_kv(current, releasing=False)
    worker._record_load()
    duration = span.duration if span.clock is None else span.clock.elapsed(n+1)-span.clock.elapsed(n)
    end = Time.from_ticks(start.ticks+duration)
    worker.execution._executed_workloads += 1
    worker.fast_plans.programs.stats["operator_calls"] += len(worker.fast_plans.programs.repeat_entry[0].edges)
    worker.counts["cell_isl_logical_operators"] += span.operators

    def complete():
        worker._complete_step(end)
        worker.counts["batches"] += 1
        worker.counts["fast"] += 1
        worker._repeat_step = None
        worker._continue_batch()

    worker.loop.schedule(end, 0, "batch:decode", complete)


def continue_decode(worker, step):
    if worker.group_outputs and (not worker.outputs or not hasattr(worker.outputs[-1], "count_request_ids")):
        return
    if worker._fold_local:
        programs = worker.fast_plans.programs
        if (worker._blocked or worker._waiting or worker._closed or worker._dispatch_pending
                or worker.loop.next_at is not None or not worker.storage_enabled
                or programs.repeat_entry is None
                or worker.batch_executor._on_batch_boundary is not None):
            return
        end = worker.loop.now_s.ticks
        duration = end - worker._repeat_start.ticks
        private = getattr(worker.transport, "private", None)
        if private is not None and (private.runtime.tasks or private.since > worker._repeat_start):
            return
        if duration <= 0:
            return
        bound = 1023
        horizon = getattr(worker, "_idle_horizon", None)
        limit = horizon if horizon is not None else worker._repeat_until
        if private is not None and horizon is not None:
            for deadline in (private.until, private.end):
                if deadline is not None and (limit is None or deadline < limit):
                    limit = deadline
        if limit is not None:
            bound = min(bound, (limit.ticks-end-1)//duration)
        bound = native_limit(worker.backend.control, step, bound, segmented=horizon is not None)
        n = programs.repeat_limit(step, bound) if bound >= 2 else 0
        if n >= 2:
            clock = _decode_clock(programs, step, duration, n, private)
            if clock is not None and limit is not None:
                n = clock.completed(limit.ticks-end-1)
                if n < 2:
                    return
            elapsed = n*duration if clock is None else clock.elapsed(n)
            finish = Time.from_ticks(end+elapsed)
            if (horizon is not None and worker._repeat_until is not None
                    and finish >= worker._repeat_until):
                worker._deferred = DeferredDecode(step, duration, finish,
                                                  private.last_batch if private is not None else 0, clock)
                worker.counts["deferred_decodes"] += 1
                return True
            commit(worker, step, n, finish, Time.from_ticks(elapsed), grouped=True, clock=clock)
            if private is not None:
                worker.counts["cell_isl_logical_operators"] += private.last_batch * n
        return
    grants = getattr(worker.transport, "grants", None)
    if (grants is None or not grants.allowed or not grants.receipts
            or worker.loop.next_at is not None or worker._blocked or worker._waiting
            or worker._closed or worker._dispatch_pending or worker._inflight is not None
            or worker.transport.tasks or worker._pause() or not worker.storage_enabled):
        return
    tag, handle, last, start, end = grants.receipts[-1]
    control = worker.backend.control
    pool = step.schedule.pool_name
    duration = end - start
    programs = worker.fast_plans.programs
    if (duration <= 0 or worker.loop.now_s.ticks != end or last != step.schedule.step_id
            or not programs.approximate_decode or programs.repeat_entry is None
            or last != f"{pool}:{control.index-1}" or handle != f"{worker.cell_id}/{pool}/{last}"):
        return
    bound = 128 - len(grants.receipts)
    if grants.limit is not None:
        bound = min(bound, (grants.limit - end - 1) // duration)
    bound = native_limit(control, step, bound)
    if bound < 2:
        return
    n = programs.repeat_limit(step, bound)
    if n < 2:
        return
    ids = list(step.generated_tokens)
    elapsed = Time.from_ticks(n * duration)
    finish = Time.from_ticks(end + elapsed.ticks)
    index = control.index
    commit(worker, step, n, finish, elapsed)
    for i in range(n):
        name = f"{pool}:{index+i}"
        at = end + i * duration
        grants.receipts.append((tag, f"{worker.cell_id}/{pool}/{name}", name, at, at+duration))
        worker.outputs.append(SimpleNamespace(produced_time_s=Time.from_ticks(at+duration),
                                              token_start=worker._progress[ids[0]]["generated_tokens"]-n+i,
                                              count_request_ids=ids))


def _segments(control, ids, n):
    """Split at every page transition of *any* live Decode row.

    Native allocation runs at the start of each range; completed pages
    are published only at its end. No page starts or ends in its interior.
    native_limit admits only a fixed running set with enough free pages,
    no lookahead and no waiting admission. Include the allocating token
    in the following range, in the original native request order.
    """
    block = control.config.kv_block_size_tokens
    cuts = sorted({block-control.scheduler.requests[rid].num_computed_tokens % block
                   for rid in ids})
    previous = 0
    for base in range(0, n, block):
        for cut in cuts:
            end = base+cut
            if end >= n:
                yield n-previous
                return
            yield end-previous
            previous = end
    if previous < n:
        yield n-previous


def commit(worker, step, n, finish, elapsed, *, grouped=False, clock=None):
    ids = list(step.generated_tokens)
    control = worker.backend.control
    programs = worker.fast_plans.programs
    if (len(ids) > 1 and getattr(worker, "_idle_horizon", None) is not None
            and not hasattr(control, "fast_decode_pages")):
        width = elapsed.ticks // n
        start = finish.ticks - elapsed.ticks
        position = 0
        for count in _segments(control, ids, n):
            position += count
            cursor = start + (position*width if clock is None else clock.elapsed(position))
            _native_commit(worker, step, ids, count, Time.from_ticks(cursor))
        if cursor != finish.ticks:
            raise RuntimeError("incomplete private decode interval")
    else:
        _native_commit(worker, step, ids, n, finish)
    for rid in ids:
        state = worker._progress[rid]
        state["generated_tokens"] += n
        state["last_token_s"] = finish
        state["decode_active_s"] += elapsed
    if grouped and worker.group_outputs:
        worker.outputs[-1].produced_time_s = finish
        worker.outputs[-1].repetitions = n+1
    worker.counts["batches"] += n
    worker.counts["fast"] += n
    worker.counts["load_samples"] += 2*n-1
    worker.tokens["decode"] += n*len(ids)
    worker.steps.count += n
    worker.execution._executed_workloads += n
    programs.stats["folded_decode_steps"] += n
    programs.stats["decode_runs"] += 1
    programs.stats["operator_calls"] += n * len(programs.repeat_entry[0].edges)
    worker._record_load()
    worker.audit_device()


def _native_commit(worker, step, ids, n, finish):
    control = worker.backend.control
    # Length-only replay always emits 0. Append the known intermediate
    # outputs via vLLM's own hasher, then let the scheduler allocate and
    # consume the n pending positions. Native feedback emits the last 0.
    if n > 1:
        for rid in ids:
            control.scheduler.requests[rid].append_output_token_ids([0] * (n-1))
        if hasattr(control, "fast_decode_pages"):
            groups = control.fast_decode_pages(step)
            if not groups:
                raise RuntimeError("grouped KV contract changed during a Decode run")
            _advance_groups(control, ids, groups, n)
    bulk = control.plan_local_step(worker.loop.now_s)
    if (bulk is None or bulk.finished_request_ids or bulk.generated_tokens != step.generated_tokens
            or bulk.schedule.preempted_request_ids or bulk.schedule.token_count != n * len(ids)):
        raise RuntimeError("unexpected native schedule in isolated decode continuation")
    worker.backend.complete_step(bulk, finish)
    control.index += n-1
    control.version += 2 * (n-1)
    worker.loop.now_s = finish
