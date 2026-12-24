"""Isolated GX23 replica for pure interior W41 GLM decode steps."""

import collections, os
from types import SimpleNamespace
from astermind.engine.clock import Time
from astermind.engine.compute.fast_mode.predictor import Row
from vllm.v1.outputs import ModelRunnerOutput


def activate(sim, sm, perm):
    cnt = collections.Counter()
    for name in perm:
        hook(sim, sm, name, cnt)
    return cnt


def hook(sim, sm, name, cnt):
    c = sim.cells[name]
    e = sim.executors[name]
    ctl = c.backend.plan_step.__self__
    s = ctl.scheduler
    mgr = s.kv_cache_manager
    (g,) = mgr.coordinator.single_type_managers
    prev = c._dispatch
    assert (
        e.predictor.name == "glm-5.3"
        and not e.link_contention
        and s.hash_block_size == 64
        and g.block_size == 64
    )
    assert (
        s.max_num_scheduled_tokens >= 64
        and not s.num_lookahead_tokens
        and not s.connector
        and not s.ec_connector
    )
    quick = os.environ["GXOPT"] == "steady"
    lite = quick or os.environ["GXOPT"] == "lite"
    from gxprice import load

    rates = load()
    check = getattr(c, "_gxrecord", None)
    chain = None
    if name == "cell-000":
        print(
            "gate",
            type(s).__name__,
            type(g).__name__,
            s.defer_block_free,
            getattr(s, "log_stats", None),
            getattr(ctl, "_fast_steps_enabled", None),
            getattr(ctl, "_omit_record_history", None),
            flush=True,
        )
    enabled = (
        not s.defer_block_free
        and not s.enable_return_routed_experts
        and not s.dynamic_sd_lookup
        and getattr(ctl, "_fast_steps_enabled", False)
        and getattr(ctl, "_omit_record_history", False)
    )
    battery = getattr(sim, "_gx_battery", None)

    def dispatch(*, continuing=False):
        nonlocal chain
        if ctl.scheduler is not s:
            c._dispatch = prev
            hook(sim, sm, name, cnt)
            return c._dispatch(continuing=continuing)
        running = s.running
        if (
            not continuing
            or c._inflight
            or c._closed
            or c._dispatch_pending
            or c._migration_pause is not None
            or not running
            or c._waiting
            or s.waiting
            or getattr(s, "skipped_waiting", None)
            or ctl.pending is not None
            or s.finished_req_ids
            or len(running) != len(s.requests)
            or len(running) > 64
        ):
            chain = None
            cnt["full"] += 1
            return prev(continuing=continuing)
        if chain:
            remaining, data, frame = chain
            chain = None
            if (
                len(running) == len(data[0])
                and running == data[0]
                and frame is e.comm._refresh()
                and frame.frame.revision == e.fixed.revision
            ):
                return repeat(remaining, data, frame)
        ids = []
        rows = []
        view = []
        refs = []
        for x in running:
            rid = x.request_id
            h = x.num_computed_tokens
            if (
                h % 64 in (0, 62, 63)
                or not x.num_output_tokens
                or x.num_tokens != h + 1
                or x.num_output_tokens + 1 >= ctl.specs[rid].output_tokens
                or ctl.highwater[rid] > h
                or x.num_in_flight_tokens
                or x.num_output_placeholders
                or x.spec_token_ids
                or x.is_prefill_chunk
                or h + 2 >= s.max_model_len
            ):
                cnt["edge"] += 1
                return prev(continuing=continuing)
            if (
                len(g.req_to_blocks[rid]) != h // 64 + 1
                or g.req_to_blocks[rid][-1].is_null
                or g.num_cached_block.get(rid, 0) != h // 64
                or ctl._published.get(rid, 0) != h // 64
            ):
                cnt["unsafe"] += 1
                return prev(continuing=continuing)
            ids.append(rid)
            rows.append(Row("decode", 1, h))
            refs.append(x)
            view.append(
                SimpleNamespace(phase="decode", request_id=rid, computed_tokens=h)
            )
        fast = lite and enabled and s.prev_step_scheduled_req_ids == set(ids)
        if fast:
            cnt["lite"] += 1
            for x in refs:
                x.num_computed_tokens += 1
                x.num_in_flight_tokens = 1
        else:
            cnt["native"] += 1
            plan = s.schedule()
            assert (
                not plan.preempted_req_ids
                and not plan.scheduled_cached_reqs.resumed_req_ids
            )
            assert list(plan.num_scheduled_tokens) == ids and all(
                v == 1 for v in plan.num_scheduled_tokens.values()
            )
        for x in refs:
            ctl.highwater[x.request_id] = x.num_computed_tokens
        ctl.index += 1
        ctl.version += 1
        b = e.predictor.estimate(tuple(rows))
        t = sim.loop.now_s
        comm, deadline, _ = e._price(b)
        dur = Time(sum(b.stage_compute_s) + comm)
        end = t + dur
        assert deadline is None or end < deadline
        if fast and quick and e.bound_available and e.fixed._cacheable:
            left = min(
                min(
                    62 - r.history % 64,
                    ctl.specs[i].output_tokens - x.num_output_tokens - 1,
                    s.max_model_len - r.history - 2,
                )
                for i, r, x in zip(ids, rows, refs)
            )
            if left > 1:
                chain = (
                    left - 1,
                    (
                        refs,
                        ids,
                        view,
                        SimpleNamespace(schedule=SimpleNamespace(requests=view)),
                        comm,
                        deadline,
                        rates.common(len(ids)),
                    ),
                    e.prepared_frame,
                )
        c._inflight = (SimpleNamespace(schedule=SimpleNamespace(requests=view)), t)
        if hasattr(c, "_gxrecord"):
            c._gxrecord(t, end, ids, b, comm)
        if battery:
            epoch = battery.epoch[name]
            battery.launch(name, float(t), b, comm)

        def complete():
            if battery and epoch != battery.epoch[name]:
                return
            assert sim.loop.now_s == end
            if fast:
                for x in refs:
                    x.num_in_flight_tokens = 0
                    x.append_output_token_ids(0)
            else:
                out = ModelRunnerOutput(
                    req_ids=ids,
                    req_id_to_index={r: j for j, r in enumerate(ids)},
                    sampled_token_ids=[[0] for _ in ids],
                )
                result = s.update_from_output(plan, out)
                k = 0
                for grp in result.values():
                    for token in grp.outputs:
                        assert (
                            token.finish_reason is None
                            and len(token.new_token_ids) == 1
                        )
                        k += 1
                assert k == len(ids)
            ctl.version += 1
            for rid in ids:
                q = c._progress[rid]
                q["generated_tokens"] += 1
                q["last_token_s"] = end
                q["decode_active_s"] += dur
            c._inflight = None
            c.steps.count += 1
            sm.counts["batches"] += 1
            sm.tokens["decode"] += len(ids)
            if c._count_output_only is not None:
                c._count_output_only.outputs.count += len(ids)
            if e._on_batch_boundary:
                e._on_batch_boundary()
            c._continue_batch()

        sim.loop.schedule(
            end, 1, "cell:fast-mode-complete", complete, owner_id=c.cell_id
        )

    def repeat(remaining, data, frame):
        nonlocal chain
        refs, ids, view, step, comm, deadline, core = data
        total = tiles = 0
        for x, r in zip(refs, view):
            h = x.num_computed_tokens
            assert h == r.computed_tokens + 1
            r.computed_tokens = h
            total += h
            tiles += h // 256 + 1
            x.num_in_flight_tokens = 1
            x.num_computed_tokens = ctl.highwater[x.request_id] = h + 1
        if remaining > 1:
            chain = remaining - 1, data, frame
        ctl.index += 1
        ctl.version += 1
        cnt["steady"] += 1
        n = len(refs)
        t = sim.loop.now_s
        stages = rates.single_steps(core, tiles)
        dur = Time(sum(stages) + comm)
        end = t + dur
        assert deadline is None or end < deadline
        if check or battery:
            if check:
                b = e.predictor.estimate(
                    tuple(Row("decode", 1, v.computed_tokens) for v in view)
                )
                assert b.stage_compute_s == stages and e._price(b)[0] == comm
                check(t, end, ids, b, comm)
            if battery:
                epoch = battery.epoch[name]
                battery.launch(name, float(t), step, comm, (n, total, stages))
        c._inflight = (step, t)

        def complete():
            if battery and epoch != battery.epoch[name]:
                return
            for x in refs:
                x.num_in_flight_tokens = 0
                x.append_output_token_ids(0)
                q = c._progress[x.request_id]
                q["generated_tokens"] += 1
                q["last_token_s"] = end
                q["decode_active_s"] += dur
            ctl.version += 1
            c._inflight = None
            c.steps.count += 1
            sm.counts["batches"] += 1
            sm.tokens["decode"] += n
            if c._count_output_only is not None:
                c._count_output_only.outputs.count += n
            if e._on_batch_boundary:
                e._on_batch_boundary()
            c._continue_batch()

        sim.loop.schedule(
            end, 1, "cell:fast-mode-complete", complete, owner_id=c.cell_id
        )

    c._dispatch = dispatch
