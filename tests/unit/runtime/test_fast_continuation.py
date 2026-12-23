"""Safety boundaries for consecutive Fast Decode batches."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from collections import Counter

from astermind.engine.clock import Time
from astermind.engine.compute.fast_mode.continuation import (
    DecodeClock, DeferredDecode, continue_decode, native_limit, settle_deferred,
    _decode_clock, _segments, _grouped_transitions,
)
from astermind.engine.compute.fast_mode.context_programs import ContextPrograms
from astermind.builder.config import SimulationConfig
from astermind.engine.comm.operator import CommunicationOperator
from astermind.engine.compute.fast_mode.cell_isl import CellISL, project
from astermind.engine.compute.request_worker import LocalQueue
from astermind.engine.network_host import DeviceRuntimeHost, DeviceCommunicationRuntime
from examples.native.compute_comm_matrix import scene


class ContinuationTests(TestCase):
    def test_growing_context_uses_each_token_boundary(self):
        clock = DecodeClock(10, 8, 5)
        span = DeferredDecode(None, 9, Time.from_ticks(170), 0, clock)
        ends = [0, 10, 22, 36, 52, 70]
        self.assertEqual([clock.elapsed(i) for i in range(6)], ends)
        for elapsed in range(71):
            done = max(i for i, end in enumerate(ends) if end <= elapsed)
            self.assertEqual(span.progress(Time.from_ticks(100), Time.from_ticks(100+elapsed)),
                             (done, elapsed-ends[done]))

    def test_affine_attention_preserves_prefix_times_and_falls_back_on_a_kink(self):
        from astermind.engine.compute.fast_mode.decode_costs import DecodeGQA, DecodeMLA
        from astermind.engine.clock import ticks
        step = NS(schedule=NS(requests=[NS(computed_tokens=15), NS(computed_tokens=20)]))
        for formula in (DecodeGQA(None, 8, 2, 128, 2, 2), DecodeMLA(None, 8, 128, 64, 2)):
            group = NS(positions=(0, 2), formula=formula)
            graph = NS(remote=False, solve=sum)
            programs = NS(contexts=NS(decode_groups=lambda key, g: [group]),
                          repeat_key=None, repeat_entry=(graph, (0, .003, 0)), stats=Counter())
            with patch.object(type(formula), "seconds", side_effect=lambda lens: sum(lens)*1e-6):
                run = _decode_clock(programs, step, ticks(.003074), 17, None)
                for k in range(1, 18):
                    self.assertLessEqual(abs(run.elapsed(k) - sum(
                        ticks(.003 + (37+2*i)*2e-6) for i in range(1, k+1))), 32)
                graph.solve = lambda values: max(.003105, sum(values))
                self.assertIsNone(_decode_clock(programs, step, ticks(.003105), 17, None))
                graph.remote = True
                self.assertIsNone(_decode_clock(programs, step, 1, 17, None))

    def test_interrupt_with_variable_cost_only_commits_whole_tokens(self):
        control, step = self.fixture(["r"])
        loop = LocalQueue()
        loop.now_s = Time.from_ticks(100)
        clock = DecodeClock(10, 8, 5)
        span = DeferredDecode(step, 9, Time.from_ticks(170), 3, clock)
        worker = NS(loop=loop, _deferred=span, _inflight=None, _progress={"r":dict(generated_tokens=7)},
                    counts=Counter(), outputs=[], backend=NS(plan=lambda at: step),
                    _apply_kv=lambda *args, **kw:None, _record_load=lambda:None,
                    execution=NS(_executed_workloads=0),
                    fast_plans=NS(programs=NS(stats=Counter(), repeat_entry=(NS(edges=(1,)),))))
        def finish(w, s, n, end, elapsed, **kwargs):
            self.assertEqual((w, s, n, end.ticks, elapsed.ticks), (worker, step, 2, 122, 22))
            self.assertIs(kwargs["clock"], clock)
            w.loop.now_s = end
        with patch("astermind.engine.compute.fast_mode.continuation.commit", side_effect=finish):
            settle_deferred(worker, Time.from_ticks(131))
        self.assertEqual((loop.now_s.ticks, loop.next_at.ticks), (122, 136))
        self.assertEqual(worker.outputs[0].repetitions, 2)

    def test_delayed_completion_respects_the_frame_and_remaining_tokens(self):
        for boundary, tokens in ((135, 3), (5000, 42)):
            control, step = self.fixture(["a"])
            loop = LocalQueue()
            loop.now_s = Time.from_ticks(100)
            net = NS(since=Time(), until=Time.from_ticks(boundary), runtime=NS(tasks={}),
                     end=None, last_batch=7)
            worker = NS(group_outputs=True, outputs=[NS(count_request_ids=["a"])], _fold_local=True,
                        _blocked=False, _waiting=set(), _closed=False, _dispatch_pending=False,
                        loop=loop, storage_enabled=True, _idle_horizon=Time(1), counts=Counter(),
                        _repeat_start=Time.from_ticks(90), _repeat_until=Time.from_ticks(102),
                        transport=NS(private=net), backend=NS(control=control),
                        fast_plans=NS(programs=NS(repeat_entry=1, repeat_limit=lambda _, n:n)),
                        batch_executor=NS(_on_batch_boundary=None))
            self.assertTrue(continue_decode(worker, step))
            self.assertEqual(loop.now_s.ticks, 100)
            self.assertEqual(worker._deferred.wake.ticks, 100+tokens*10)
            self.assertEqual(control.scheduler.requests["a"].num_computed_tokens, 27)

    def test_interrupt_precedes_admission_and_keeps_the_overlapping_token(self):
        for at, tokens, partial in ((100,0,False), (101,0,True), (110,1,False),
                                    (111,1,True), (149,4,True), (150,5,False)):
            control, step = self.fixture(["r"])
            loop = LocalQueue()
            loop.now_s = Time.from_ticks(100)
            span = DeferredDecode(step, 10, Time.from_ticks(150), 3)
            completed = []
            worker = NS(loop=loop, _deferred=span, _inflight=None, _progress={"r":dict(generated_tokens=7)},
                        counts=Counter(), outputs=[], backend=NS(plan=lambda at: step),
                        _apply_kv=lambda *args, **kw:None, _record_load=lambda:None,
                        execution=NS(_executed_workloads=0), _complete_step=completed.append,
                        _continue_batch=lambda:None,
                        fast_plans=NS(programs=NS(stats=Counter(), repeat_entry=(NS(edges=(1,)),))))
            def finish(worker, step, n, finish, elapsed):
                self.assertEqual(n, tokens)
                self.assertEqual(finish.ticks, 100+10*tokens)
                worker.loop.now_s = finish
            with patch("astermind.engine.compute.fast_mode.continuation.commit", side_effect=finish) as fn:
                settle_deferred(worker, Time.from_ticks(at))
            self.assertEqual(fn.call_count, int(tokens>0))
            self.assertEqual(bool(worker._inflight), partial)
            if tokens:
                self.assertEqual(worker.outputs[0].repetitions, tokens)
            if partial:
                self.assertGreater(loop.next_at.ticks, at)
                self.assertEqual(worker._inflight[1].ticks, 100+tokens*10)
                loop.run_before(None, lambda:False)
                self.assertEqual([t.ticks for t in completed], [110+tokens*10])
            self.assertEqual(worker.counts["cell_isl_logical_operators"], (tokens+partial)*3)

    def fixture(self, ids):
        requests = {rid: NS(num_computed_tokens=27, num_tokens=28, status=NS(name="RUNNING"),
                            is_prefill_chunk=False, num_output_placeholders=0, spec_token_ids=[],
                            output_token_ids=[0]*7) for rid in ids}
        rows = tuple(NS(request_id=rid, computed_tokens=26, scheduled_tokens=1, phase="decode")
                     for rid in ids)
        scheduler = NS(requests=requests, running=list(requests.values()),
                       max_num_scheduled_tokens=64, max_model_len=4096,
                       scheduler_config=NS(long_prefill_token_threshold=0),
                       kv_cache_manager=NS(watermark_blocks=1))
        control = NS(_native_block_lists=lambda: {rid: [1,2] for rid in ids}, scheduler=scheduler,
                     config=NS(kv_block_size_tokens=16), pool=NS(get_num_free_blocks=lambda: 10),
                     pending=None, _omit_record_history=True, specs={rid:NS(output_tokens=50) for rid in ids})
        step = NS(embedding_token_source="vllm_length_only_simulation", finished_request_ids=(),
                  generated_tokens=dict.fromkeys(ids, 1),
                  schedule=NS(requests=rows, token_count=len(rows), preempted_request_ids=()))
        return control, step

    def test_kv_bound_and_last_token(self):
        c, s = self.fixture(["a"])
        self.assertEqual(native_limit(c, s, 100), 42)
        c.pool.get_num_free_blocks = lambda: 1
        self.assertEqual(native_limit(c, s, 100), 5)
        c, s = self.fixture(["a", "b"])
        self.assertEqual(native_limit(c, s, 100), 5)
        c.specs["b"].output_tokens = 11
        self.assertEqual(native_limit(c, s, 100), 3)
        c.scheduler.scheduler_config.long_prefill_token_threshold = 2
        self.assertEqual(native_limit(c, s, 100), 2)
        c.scheduler.requests["c"] = object()
        self.assertEqual(native_limit(c, s, 100), 0)

    def test_grouped_decode_respects_allocation_eviction_and_hash_boundaries(self):
        control, step = self.fixture(["a", "b"])
        step.embedding_token_source = None
        control._native_block_lists = lambda: False
        control.scheduler.hash_block_size = 16
        pages = {rid: [NS(is_null=False) for _ in range(2)] for rid in ("a", "b")}
        full = NS(block_size=16, req_to_blocks=pages)
        window = NS(block_size=16, req_to_blocks=pages, sliding_window=14,
                    get_num_skipped_tokens=lambda n: max(n-13, 0))
        control.fast_decode_pages = lambda step: (full, window)
        limit = native_limit(control, step, 64, segmented=True)
        self.assertGreater(limit, 0)
        self.assertLessEqual(limit, 2)
        window.get_num_skipped_tokens = lambda n: 0
        self.assertEqual(native_limit(control, step, 64, segmented=True), 5)
        pages["b"][-1].is_null = True
        self.assertEqual(native_limit(control, step, 64, segmented=True), 0)
        pages["b"][-1].is_null = False
        control.scheduler.requests["a"].num_in_flight_tokens = 1
        self.assertEqual(native_limit(control, step, 64, segmented=True), 0)
        control.scheduler.requests["a"].num_in_flight_tokens = 0
        control.fast_decode_pages = lambda step: ()
        self.assertEqual(native_limit(control, step, 64, segmented=True), 0)

    def test_grouped_page_transitions_equal_token_order_for_staggered_requests(self):
        for size, window, lag in ((4, 8, 0), (8, 13, 2), (16, 48, 1), (64, 128, 0)):
            groups = [NS(block_size=size, sliding_window=window,
                         extra_retained_tokens=lag, enable_caching=True),
                      NS(block_size=2*size, enable_caching=False)]
            for start in (1, size, size+1, window+size+lag, 128):
                requests = [NS(num_computed_tokens=start+j, request_id=i)
                            for i,j in enumerate((2, 0, 7))]
                for n in (1, 3, 16, 137):
                    expected = []
                    for delta in range(n):
                        for req in requests:
                            pos = req.num_computed_tokens+delta
                            old = max(0, pos-window-lag)//size
                            new = max(0, pos-window-lag+1)//size
                            mask = int(old != new)
                            if any(pos % g.block_size == 0 for g in groups):
                                mask |= 2
                            if (pos+1) % size == 0:
                                mask |= 4
                            if mask:
                                expected.append((req, pos, mask))
                    self.assertEqual(list(_grouped_transitions(groups, requests, n)), expected)

    def test_grouped_fold_reserves_pages_and_stops_before_final_output(self):
        c, step = self.fixture(["a", "b"])
        c._native_block_lists = lambda: False
        c._fast_grouped_transport = True
        c.scheduler.hash_block_size = 4
        step.embedding_token_source = None
        pages = {rid: [NS(is_null=False) for _ in range(7)] for rid in ("a", "b")}
        group = NS(block_size=4, req_to_blocks=pages, num_cached_block=dict(a=6,b=6))
        c.fast_decode_pages = lambda step: (group,)
        self.assertEqual(native_limit(c, step, 32, segmented=True), 16)
        c.specs["a"].output_tokens = 14
        self.assertEqual(native_limit(c, step, 32, segmented=True), 6)
        self.assertEqual(len(pages["b"]), 7)
        c.scheduler.defer_block_free = True
        self.assertLess(native_limit(c, step, 32, segmented=True), 2)
        c.scheduler.defer_block_free = False
        c.pool.get_num_free_blocks = lambda: 1
        self.assertLess(native_limit(c, step, 32, segmented=True), 2)

    def test_pending_work_and_explicit_tokens_cannot_fold(self):
        c, s = self.fixture(["a"])
        c.pending = object()
        self.assertEqual(native_limit(c, s, 100), 0)
        c.pending = None
        s.embedding_token_source = "explicit"
        self.assertEqual(native_limit(c, s, 100), 0)

    def test_private_span_checks_pages_and_preserves_native_boundaries(self):
        c, s = self.fixture(["a", "b"])
        self.assertEqual(native_limit(c, s, 100, segmented=True), 32)
        c.pool.get_num_free_blocks = lambda: 2
        self.assertEqual(native_limit(c, s, 100, segmented=True), 5)
        for k in range(16, 33):
            c.scheduler.requests["b"].num_computed_tokens = k
            for limit in (1, 4, 5, 16, 31, 67):
                start = 0
                boundaries = []
                for size in _segments(c, ("a", "b"), limit):
                    self.assertGreater(size, 0)
                    for before in (27+start, k+start):
                        self.assertLessEqual(size, 16-before%16)
                    start += size
                    boundaries.append(start)
                self.assertEqual(start, limit)
                expected = [j for j in range(1, limit)
                            if (27+j) % 16 == 0 or (k+j) % 16 == 0]
                self.assertEqual(boundaries, expected+[limit])

    def test_allocation_and_publication_ticks_match_per_token_execution(self):
        from unittest.mock import patch
        from astermind.engine.compute.fast_mode.continuation import commit
        for old in ((16,16), (27,25), (30,31,32), (35,38,43,59)):
            ids = tuple(map(str, range(len(old))))
            c, step = self.fixture(ids)
            for rid, k in zip(ids, old):
                c.scheduler.requests[rid].num_computed_tokens = k
            for n in (2, 9, 16, 48, 63):
                clock = DecodeClock(10, 17, n)
                calls = []
                offset = 0
                def invoke(worker, step, rows, count, end):
                    nonlocal offset
                    self.assertEqual(tuple(rows), ids)
                    for rid, k in zip(rows, old):
                        if (k+offset) % 16 == 0:
                            calls.append(("allocate", rid, worker.loop.now_s.ticks))
                    offset += count
                    for rid, k in zip(rows, old):
                        if (k+offset) % 16 == 0:
                            calls.append(("publish", rid, end.ticks))
                    worker.loop.now_s = end
                worker = NS(backend=NS(control=c), _idle_horizon=Time(1), loop=NS(now_s=Time()),
                            _progress={rid:dict(generated_tokens=1,decode_active_s=Time()) for rid in ids},
                            fast_plans=NS(programs=NS(stats=Counter(), repeat_entry=(NS(edges=(1,)),))),
                            counts=Counter(), tokens=Counter(), steps=NS(count=0), execution=NS(_executed_workloads=0),
                            _record_load=lambda:None, audit_device=lambda:None)
                end = Time.from_ticks(clock.elapsed(n))
                with patch("astermind.engine.compute.fast_mode.continuation._native_commit", side_effect=invoke):
                    commit(worker, step, n, end, end, clock=clock)
                expected = []
                for i in range(n):
                    for kind, t in (("allocate",i), ("publish",i+1)):
                        expected.extend((kind,rid,clock.elapsed(t))
                                        for rid,k in zip(ids,old) if (k+t) % 16 == 0)
                self.assertEqual((offset, calls), (n, expected))

    def test_only_within_anchor_budget(self):
        ctx = ContextPrograms()
        key = ("main", (("decode", 0, 1, 128),), (), None)
        identity = "main", (0,), (), None
        graph = NS(remote=False)
        formula = NS(queries=1, seconds=sum)
        ctx.profiles[identity] = graph, (100,), (NS(positions=[0], formula=formula),)
        ctx.budgets[identity] = 8
        self.assertEqual(ctx.stable_span(key, (graph, (100,)), (104,), 32), 4)
        self.assertEqual(ctx.stable_span(key, (graph, (100,)), (111,), 32), 0)
        self.assertEqual(ctx.stable_span(key, (graph, (100,)), (90,), 16), 0)

    def test_split_decode_span_checks_each_original_row_and_tile(self):
        from astermind.engine.compute.fast_mode.attention import AttentionPrograms
        from astermind.engine.compute.fast_mode.gqa import SplitService
        ex = NS(model=NS(index_topk=0, window_size=0, compress_ratios=()))
        p = NS(execution=ex, reuse=NS(span=None))
        service = SplitService(None, None, 0, {}, last=(4096,))
        sample = NS(inputs=((1, 1024, False),), packed=(), sparse=(), split=(service,))
        for k, tile, expected in ((4112, 4608, 495), (4179, 4224, 44), (4128, 5000, 480)):
            key = "main", (("decode", 0, 1, tile),), (), None
            AttentionPrograms._repeat(p, ((1, k, False),), sample, key, object())
            self.assertEqual(p.reuse.span, expected)
        service.last = (4096, 5117)
        self.assertEqual(service.remaining(((1, 4096, False), (1, 5117, False))), -1)
        service.kv_tile = 128
        self.assertEqual(service.remaining(((1, 4096, False), (1, 5117, False))), 2)
        self.assertEqual(service.remaining(((1, 4098, False), (1, 5119, False))), 0)
        self.assertLess(service.remaining(((1, 4099, False), (1, 5120, False))), 0)

    def test_two_inference_domains_compete_only_with_their_own_flows(self):
        from pickle import loads, dumps
        data = scene("DS03", compute_mode="fast_mode")
        data["requests"] = []
        cfg = SimulationConfig.model_validate(data)
        topology = cfg.topology()
        host = DeviceRuntimeHost(topology, cfg)
        network = DeviceCommunicationRuntime(host, topology)
        try:
            main = network.communication_policy
            a, b = "satA-gpu-0", "satB-gpu-0"
            routes = main._refresh()
            packet = dumps(project(routes, (a, b)))
            from astermind.engine.compute.fast_mode.relay import transfer_fields
            private = CellISL(LocalQueue(), main.policy, None)
            private.refresh(loads(packet))
            for pair in ((a, b), (b, a)):
                with patch.object(private, "_probe", wraps=private._probe) as probe:
                    for n in (1, 127, 1536, 8192, 1_952_736, 10_000_000):
                        fields = transfer_fields(CommunicationOperator(
                            "send_recv", None, pair, n, "payload", cell_id="c"))
                        self.assertEqual(private.measure(fields), CellISL._probe(private, fields))
                    self.assertEqual(probe.call_count, 1)
            self.assertFalse(private.runtime.tasks or private.runtime.isl.usage)
            private.refresh(loads(packet))
            self.assertFalse(private.point_paths)
            def run(n):
                loop = LocalQueue()
                cell = CellISL(loop, main.policy, None)
                cell.refresh(loads(packet))
                self.assertEqual(cell.router.route(a, b, 1), routes.route(a, b, 1))
                result = []
                for i in range(n):
                    op = CommunicationOperator("send_recv", None, (a,b), 10000000, "payload",
                                               cell_id="c", task_id=str(i))
                    cell.submit(op, lambda _: result.append(loop.now_s.ticks), self.fail, str(i))
                loop.run_before(None, lambda: False)
                self.assertFalse(cell.runtime.isl.usage or cell.runtime.tasks)
                self.assertEqual(len(result), n)
                return max(result)
            one = run(1)
            self.assertGreater(run(2), one)
            self.assertEqual(run(1), one)
            self.assertFalse(main.tasks or main.isl.usage or main.used_ids)
        finally:
            network.close()
            host.close()
