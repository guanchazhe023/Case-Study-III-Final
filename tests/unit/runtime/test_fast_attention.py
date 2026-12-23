"""Nearby shapes use real operator anchors across attention layouts."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from tests.unit.runtime.test_fast_phase_plans import synthetic
from tests.unit.runtime.test_fast_programs import (
    configuration, runtime, prepare_scheduled_step, predict_device_plan,
)
from astermind.engine.compute.fast_mode.attention import (
    _compressed, _triangle, _work, hybrid_state,
)
from src.serving.workload.runtime_inputs import K3SourceInputs


class AttentionTests(TestCase):
    def test_equal_length_prefix_and_tiny_mixed_tails(self):
        from astermind.engine.compute.cell_compute import DetailCompute, TimedPlan
        for model, seed in (("deepseek-v3", 42), ("qwen3-4b", None)):
            with self.subTest(model=model):
                cfg = replace(configuration(model, tp=2), max_requests=32,
                              max_model_len=40960, max_batched_tokens=4096,
                              expert_routing_seed=seed)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                c = DetailCompute.__new__(DetailCompute)
                c.execution, c.owners = fast, {("main", i): 0 for i in range(2)}
                c.network = SimpleNamespace(request_mode=True)
                p = fast.fast_plans.programs
                p.approximate_decode = p.approximate_prefill = True
                for i, (q, k) in enumerate(((1216, 1216), (830, 2312),
                                             (3, 4096), (2, 7183),
                                             (17, 8192), (31, 12000)), 22):
                    step, _ = synthetic(i, [(0, 223+i), (q, k)])
                    lengths = (40, q+k)
                    c.requests = {r.request_id: SimpleNamespace(input_tokens=n)
                                  for r, n in zip(step.schedule.requests, lengths, strict=True)}
                    plan = c.predict(step)
                    if isinstance(plan, TimedPlan):
                        result = plan.native
                    else:
                        _, _, result = predict_device_plan(plan, fast, c.owners, summary=True)
                    full = prepare_scheduled_step(detail, step, lengths)
                    _, _, expected = predict_device_plan(full, detail, c.owners)
                    self.assertLessEqual(abs(result["duration"]/expected["duration"]-1), .02)
                    if i == 22:
                        self.assertGreater(p.stats["query_service_samples"], 0)
                if seed is not None:
                    self.assertGreater(p.stats["prefix_attention_rebinds"], 0)

    def test_changing_query_with_prefix_reprices_row_launches(self):
        from astermind.engine.compute.cell_compute import DetailCompute, TimedPlan
        for model, hw, seed, rows in (
                ("deepseek-v4-flash", "nvidia_h200", 42, ((295, 732), (367, 1024))),
                ("qwen3-4b", "metax_c500", None, ((295, 732), (367, 1024))),
                ("qwen3-32b-fp16", "nvidia_a800", None, ((295, 732), (367, 1024))),
                ("deepseek-v4-flash", "nvidia_h200", 42, ((640, 0), (1932, 0))),
                ("qwen3-8b", "ascend_910b", None, ((9, 0), (41, 0)))):
            with self.subTest(model=model, hardware=hw):
                cfg = replace(configuration(model, hw, tp=2), max_requests=32,
                              max_model_len=40960, max_batched_tokens=4096,
                              kv_block_size_tokens=256 if seed else 16, expert_routing_seed=seed)
                fast, ref = runtime(cfg, True), runtime(cfg, False)
                c = DetailCompute.__new__(DetailCompute)
                c.execution, c.owners = fast, {("main", i): 0 for i in range(2)}
                c.network = SimpleNamespace(request_mode=True)
                p = fast.fast_plans.programs
                p.approximate_decode = p.approximate_prefill = True
                for i, (q, k) in enumerate(rows, 23):
                    step, _ = synthetic(i, [(q, k)])
                    rid = step.schedule.requests[0].request_id
                    c.requests = {rid: SimpleNamespace(input_tokens=q+k)}
                    plan = c.predict(step)
                    if isinstance(plan, TimedPlan):
                        result = plan.native
                    else:
                        _, _, result = predict_device_plan(plan, fast, c.owners, summary=True)
                    full = prepare_scheduled_step(ref, step, (q+k,))
                    _, _, expected = predict_device_plan(full, ref, c.owners)
                    self.assertLessEqual(abs(result["duration"]/expected["duration"]-1), .02)
                self.assertEqual(p.stats["adaptive_prefill_hits"], 0)
                if not k:
                    self.assertEqual(p.stats["query_service_hits"], 1)

    def test_unsplit_rebind_keeps_the_rank_local_metadata_fill(self):
        from astermind.engine.compute.cell_compute import DetailCompute, TimedPlan
        for model, pp, seed in (("qwen3-32b", 1, None), ("qwen3-30b-a3b", 4, 17)):
            with self.subTest(model=model, pp=pp):
                cfg = replace(configuration(model, tp=2, pp=pp), max_requests=32,
                              max_model_len=40960, max_batched_tokens=4096, expert_routing_seed=seed)
                fast, ref = runtime(cfg, True), runtime(cfg, False)
                c = DetailCompute.__new__(DetailCompute)
                c.execution = fast
                c.network = SimpleNamespace(request_mode=True)
                c.owners = {("main", i): 0 for i in range(2*pp)}
                p = fast.fast_plans.programs
                p.approximate_decode = p.approximate_prefill = True
                for i, q in enumerate((112, 198), 1):
                    step, lengths = synthetic(i, [(q, 0)])
                    c.requests = {r.request_id: SimpleNamespace(input_tokens=q)
                                  for r in step.schedule.requests}
                    plan = c.predict(step)
                    if isinstance(plan, TimedPlan):
                        result = plan.native
                    else:
                        _, _, result = predict_device_plan(plan, fast, c.owners, summary=True)
                    explicit = prepare_scheduled_step(ref, step, lengths)
                    _, _, target = predict_device_plan(explicit, ref, c.owners)
                    self.assertLess(abs(result["duration"]/target["duration"]-1), .02)
                self.assertEqual(p.stats["query_service_hits"], 1)
                self.assertEqual(p.stats["query_service_samples"], 1)

    def test_decode_width_uses_fresh_kv_and_rebinds_pipeline_payload(self):
        for model in ("qwen3-32b", "llama-3.1-8b-instruct"):
            with self.subTest(model=model):
                cfg = replace(configuration(model, tp=2, pp=4), max_requests=32,
                              max_model_len=40960, max_batched_tokens=4096)
                fast, ref = runtime(cfg, True), runtime(cfg, False)
                owners = {("main", rank): rank // 2 for rank in range(8)}
                p = fast.fast_plans.programs
                p.approximate_decode = True
                step, lengths = synthetic(2, [(0, 336), (0, 883)])
                self.assertIsNone(p.lookup(step))
                self.assertIsNone(p.phase_plans.lookup(p, step, lengths, owners))
                predict_device_plan(prepare_scheduled_step(fast, step, lengths), fast, owners, summary=True)
                for number, offset in ((3, 415), (4, 543)):
                    step, lengths = synthetic(number, [(0, offset+547*j) for j in range(3)])
                    self.assertIsNone(p.lookup(step))
                    projected = p.phase_plans.lookup(p, step, lengths, owners)
                    self.assertIsNotNone(projected)
                    explicit = prepare_scheduled_step(ref, step, lengths)
                    _, remote, _ = predict_device_plan(explicit, ref, owners)
                    self.assertTrue(remote)
                    self.assertEqual({c.call_id: c.kernel_spec.transfer for c in explicit.calls
                                      if c.call_id in remote},
                                     {name: c.transfer for name, c in projected.calls.items()})
                self.assertEqual(p.stats["decode_width_builds"], 1)
                self.assertEqual(p.stats["decode_width_rebinds"], 2)
                self.assertEqual(p.stats["attention_samples"], 1)
                # A width of three may not train a subsequent width of four.
                step, _ = synthetic(5, [(0, 701+547*j) for j in range(4)])
                self.assertIsNone(p.attention.lookup(p, step, p.key(step)))
                p.approximate_decode = False
                step, _ = synthetic(6, [(0, 720+547*j) for j in range(3)])
                self.assertIsNone(p.attention.lookup(p, step, p.key(step)))

    def test_ordered_network_recomputes_critical_path_and_rejects_branches(self):
        from astermind.engine.compute.fast_mode.live import LiveGraph
        from astermind.engine.compute.fast_mode.cell_isl import OrderedServices
        from astermind.engine.compute.fast_mode.native import _tick_solver
        if _tick_solver() is None:
            self.skipTest("Optional Fast DAG not built")
        desc = {1: ("a", "x"), 3: ("b", "y")}
        samples = {"x": SimpleNamespace(elapsed=8), "y": SimpleNamespace(elapsed=4)}
        graph = LiveGraph.compile(((0,-1,-1,(),0,0), (1,0,-1,(),0,1),
                                   (2,-1,-1,(),0,2), (3,1,2,(),0,3)), {1,3})
        compiled = OrderedServices.build(graph, desc, samples)
        self.assertEqual(compiled.solve((5,None,3,None)),17)
        new_frame = {"x": SimpleNamespace(elapsed=101), "y": SimpleNamespace(elapsed=51)}
        tape = compiled.tape()
        self.assertFalse(hasattr(tape, "remote"))
        self.assertEqual(tape.rebind(graph, desc, new_frame).solve((5,None,3,None)),157)
        self.assertEqual(compiled.solve((5,None,3,None)),17)
        self.assertEqual(compiled.solve((5,None,100,None)),104)
        self.assertEqual(compiled.solve((2**53+1,None,3,None)), 2**53+13)
        self.assertEqual(compiled.solve((10**18,None,3,None)), 10**18+12)
        self.assertIsNone(compiled.solve((2**63-1,None,3,None)))
        self.assertIsNone(compiled.solve((2**63,None,3,None)))
        self.assertIsNone(compiled.solve((-1,None,3,None)))
        branch = LiveGraph.compile(((0,-1,-1,(),0,0), (1,0,-1,(),0,1),
                                    (2,-1,-1,(),0,2), (3,2,-1,(),0,3)), {1,3})
        self.assertIsNone(OrderedServices.build(branch, desc, samples))
        self.assertIsNone(compiled.rebind(branch, desc, samples))
        newer = replace(graph)
        self.assertIsNone(compiled.rebind(newer, {1: desc[1]}, samples))
        new_costs = {"x": SimpleNamespace(elapsed=31), "y": SimpleNamespace(elapsed=6)}
        resized = compiled.rebind(newer, desc, new_costs)
        self.assertIs(resized.compiled, compiled.compiled)
        from unittest.mock import patch
        stable = (5, None, 3, None)
        with patch.object(compiled.compiled, "solve", wraps=compiled.compiled.solve) as solve:
            self.assertEqual(compiled.solve(stable), 17)
            self.assertEqual(compiled.solve(stable), 17)
            self.assertEqual(resized.solve(stable), 42)
            self.assertEqual(solve.call_count, 2)
            varying = list(stable)
            self.assertEqual(compiled.solve(varying), 17)
            varying[2] = 100
            self.assertEqual(compiled.solve(varying), 104)
        self.assertEqual(resized.solve((5,None,3,None)), 42)
        self.assertEqual(resized.solve((5,None,100,None)), 106)
        self.assertEqual(compiled.solve((5,None,3,None)), 17)
        from astermind.engine.compute.fast_mode.native import TickServices
        for patch in [(((0,), 6),), (((2,), 114),), (((0,), 1), ((2,), 20)),
                      (((2,), 2**63),), (((0,), -1),), (((1,), 3),), ()]:
            current = TickServices(stable, patch)
            for recipe in (compiled, resized):
                self.assertEqual(recipe.solve(current), recipe.solve(tuple(current)))

    def test_tick_dag_matches_unbounded_integers(self):
        from random import Random
        from astermind.engine.compute.fast_mode.native import compile_ticks, _tick_solver
        if _tick_solver() is None:
            self.skipTest("Optional integer DAG not built")
        random = Random(154)
        for width in (7, 128, 1024):
            tape = [(random.randrange(-1, 16), random.randrange(i+1), random.randrange(i+1))
                    for i in range(width)]
            dag = compile_ticks(tape)
            for _ in range(10):
                prices = tuple(random.randrange(10**16) for _ in range(16))
                end = [0]
                for index, a, b in tape:
                    end.append(max(end[a], end[b]) + (prices[index] if index >= 0 else 0))
                self.assertEqual(dag.solve(prices), max(end))

    def test_uniform_native_draw_matches_seeded_counts(self):
        from astermind.engine.compute.fast_mode.native import (
            uniform_counts, uniform_active, _uniform_draw, _occupancy,
        )
        from src.serving.workload.runtime_inputs import seeded_expert_token_counts
        if _uniform_draw() is None:
            self.skipTest("Optional native routing helper not built")
        for experts, k, tokens in ((1, 1, 1), (7, 7, 16), (128, 8, 63), (256, 8, 1024), (513, 16, 127)):
            for seed in (0, 719):
                opts = dict(source_id="source-专家", root_seed=seed,
                            distribution="maximum_entropy_uniform_topk_v1",
                            hot_expert_count=None, hot_expert_weight=None)
                expected = seeded_expert_token_counts(tokens, experts, k, moe_invocation_id="stage:1", **opts)
                self.assertEqual(uniform_counts(tokens, experts, k, SimpleNamespace(**opts), "stage:1"), expected)
                if _occupancy() is not None:
                    n, seen = uniform_active(tokens, experts, k, SimpleNamespace(**opts), "stage:1")
                    self.assertEqual(n, experts-expected.count(0))
                    self.assertTrue(1 <= seen <= tokens)
                    if seen < tokens:
                        self.assertEqual(n, experts)
                        if seen > 1:
                            prior = seeded_expert_token_counts(seen-1, experts, k, moe_invocation_id="stage:1", **opts)
                            self.assertIn(0, prior)
                        else:
                            self.assertEqual(k, experts)

    def test_active_only_draw_is_the_full_invocations_occupancy(self):
        from astermind.engine.compute.fast_mode.programs import _expert_load
        from astermind.engine.compute.fast_mode.native import _uniform_draw
        for model, pp in (("deepseek-v3", 1), ("qwen3-30b-a3b", 4)):
            with self.subTest(model=model):
                ex = runtime(replace(configuration(model, tp=2, pp=pp), expert_routing_seed=42), True)
                programs = ex.fast_plans.programs
                for total in (9, 135, 4094):
                    step, _ = synthetic(total, [(0, 121), (total-1, 0)])
                    raw = []
                    _expert_load(ex, step.schedule, programs.routing_identity, raw)
                    self.assertEqual(programs.active_experts(step.schedule),
                                     tuple(len(h)-h.count(0) for h in raw))
                if _uniform_draw() is not None:
                    self.assertGreaterEqual(programs.stats["saturated_expert_draws"], pp)

    def test_noisy_expert_draw_is_repriced_and_cannot_fold(self):
        cfg = replace(configuration("deepseek-v3", tp=2), expert_routing_seed=42, max_requests=32)
        fast = runtime(cfg, True)
        p = fast.fast_plans.programs
        p.approximate_decode = True
        owners = {("main", i): 0 for i in range(2)}
        contexts = (1246, 6002, 951, 676, 2302, 3903, 785)
        first, lengths = synthetic(45, [(0, k) for k in contexts])
        self.assertIsNone(p.lookup(first))
        predict_device_plan(prepare_scheduled_step(fast, first, lengths), fast, owners, summary=True)
        step, lengths = synthetic(46, [(0, k+1) for k in contexts])
        actual = p.lookup(step)
        self.assertEqual(p.stats["service_routed_draws"], 1)
        self.assertEqual(p.repeat_limit(step, 64), 0)
        detail = runtime(cfg, False)
        plan = prepare_scheduled_step(detail, step, lengths)
        _, _, expected = predict_device_plan(plan, detail, owners)
        self.assertAlmostEqual(actual.native["duration"], expected["duration"], places=12)

    def test_split_decode_rebinds_current_kv_and_combine(self):
        for model in ("qwen3-8b", "qwen3-30b-a3b"):
            cfg = replace(configuration(model), expert_routing_seed=42 if model.endswith("a3b") else None)
            owners = {("main", i): 0 for i in range(2)}
            ex = runtime(cfg, True)
            p = ex.fast_plans.programs
            p.approximate_decode = True
            for i, k in enumerate((1024, 6144), 1):
                step, lengths = synthetic(i, [(0, k//2+123), (0, k+65)])
                self.assertIsNone(p.lookup(step))
                result = p.phase_plans.lookup(p, step, lengths, owners)
                if i == 1:
                    plan = prepare_scheduled_step(ex, step, lengths)
                    predict_device_plan(plan, ex, owners, summary=True)
            self.assertEqual(p.stats["split_service_rebinds"], 1)
            ref = runtime(cfg, False)
            plan = prepare_scheduled_step(ref, step, lengths)
            _, _, expected = predict_device_plan(plan, ref, owners)
            self.assertLess(abs(result.native["duration"]/expected["duration"]-1), .02)

    def test_fresh_prompt_does_not_extrapolate_across_launch_regions(self):
        for model, device in (("qwen3-4b", "metax_c500"), ("deepseek-v4-flash", "nvidia_h200")):
            with self.subTest(model=model):
                cfg = configuration(model, device)
                if model.startswith("deepseek"):
                    cfg = replace(cfg, expert_routing_seed=42, kv_block_size_tokens=256)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                p = fast.fast_plans.programs
                p.approximate_prefill = True
                owners = {("main", i): 0 for i in range(2)}
                for i, q in enumerate((288, 368), 1):
                    step, lengths = synthetic(i, [(q, 0)])
                    result = p.lookup(step)
                    if result is None:
                        result = p.phase_plans.lookup(p, step, lengths, owners)
                    if result is None:
                        plan = prepare_scheduled_step(fast, step, lengths)
                        _, _, actual = predict_device_plan(plan, fast, owners, summary=True)
                    else:
                        actual = result.native
                    ref = prepare_scheduled_step(detail, step, lengths)
                    _, _, expected = predict_device_plan(ref, detail, owners)
                    self.assertLessEqual(abs(actual["duration"]/expected["duration"]-1), .02)

    def test_mixed_width_updates_wire_and_output_count(self):
        for model in ("qwen3-32b", "qwen3-30b-a3b"):
            with self.subTest(model=model):
                cfg = replace(configuration(model, tp=2, pp=4), max_requests=32,
                              expert_routing_seed=42 if model.endswith("a3b") else None)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                p = fast.fast_plans.programs
                p.approximate_prefill = p.approximate_decode = True
                owners = {("main", i): i//2 for i in range(8)}
                step, lengths = synthetic(1, [(0, 745), (0, 888), (96, 0)])
                self.assertIsNone(p.lookup(step))
                self.assertIsNone(p.phase_plans.lookup(p, step, lengths, owners))
                plan = prepare_scheduled_step(fast, step, lengths)
                predict_device_plan(plan, fast, owners, summary=True)
                step, lengths = synthetic(2, [(0, 798), (0, 941), (0, 1084), (103, 0)])
                actual = p.lookup(step)
                if actual is None:
                    actual = p.phase_plans.lookup(p, step, lengths, owners)
                # The row-aware template also rebinds all widths and wires.
                self.assertEqual(p.stats["mixed_width_rebinds"] + p.stats["query_mixed_hits"], 1)
                self.assertIsNotNone(actual)
                plan = prepare_scheduled_step(detail, step, lengths)
                prices, external, _ = predict_device_plan(plan, detail, owners)
                self.assertTrue(external)
                self.assertEqual({c.call_id: c.kernel_spec.transfer for c in plan.calls if c.call_id in external},
                                 {key: c.transfer for key, c in actual.calls.items()})

    def test_window_and_compression_are_per_layer(self):
        for k in (0, 3, 13, 127, 4096):
            for q in (1, 13, 64, 257):
                expected = sum(min(i, 128) for i in range(k+1, k+q+1))
                self.assertEqual(_triangle(q, k, 128), expected)
                for r in (4, 128):
                    self.assertEqual(_compressed(k+q, r, 3)-_compressed(k, r, 3),
                                     sum(min(i//r, 3) for i in range(k+1, k+q+1)))
        model = SimpleNamespace(index_topk=3, window_size=128, compress_ratios=(4, 128, 4))
        work = _work(((1, 137, False), (8, 0, True)), model)
        self.assertEqual(work["sparse_decode", 4], 131)
        self.assertEqual(work["sparse_decode", 128], 129)
        self.assertEqual(work["sparse_prompt", 4], 42)
        # Sparse Decode saturates without changing its attention program.
        model = SimpleNamespace(index_topk=2048, window_size=0, compress_ratios=())
        for k in (1024, 2047, 2100):
            self.assertEqual(_work(((1, k, False),), model)["sparse_decode"], min(k+1, 2048))

    def test_hybrid_cache_ownership(self):
        layers = ("kda",)*69 + ("mla",)*24
        model = SimpleNamespace(kimi_k3_semantics=SimpleNamespace(layer_attention_types=layers))
        step, _ = synthetic(1, [(4, 0)])
        state = K3SourceInputs(("req0",), (0, 1, 2, 3), ((1,),)*69 + ((),)*24, 256, 4, "supports_out")
        step.model_source_inputs = state
        identity = hybrid_state(step, model)
        self.assertIsNotNone(identity)
        step.model_source_inputs = replace(state, state_indices_by_layer=((2,),)*69 + ((),)*24)
        self.assertNotEqual(identity, hybrid_state(step, model))
        step.model_source_inputs = replace(state, slot_mapping=(0, 1, 3, 4))
        self.assertIsNone(hybrid_state(step, model))

    def test_recurrent_state_coordinates_and_untraced_shapes(self):
        from astermind.engine.compute.fast_mode.query_services import _state_coordinates
        inputs = ((1, 29, False), (4, 2, True))
        for axis, slots in (("total", (29, 66, 67, 68, 69)), ("prompt", (66, 67, 68, 69)),
                            ("decode_rows", (29,))):
            self.assertEqual(_state_coordinates({"slot_mapping": ()}, inputs, (0, 64), axis),
                             dict(slot_mapping=slots))
        self.assertEqual(_state_coordinates({"query_start_loc": ()}, inputs, (0, 64), "total"),
                         dict(query_start_loc=(0, 1, 5)))
        layers = ("kda",)*69 + ("mla",)*24
        model = SimpleNamespace(kimi_k3_semantics=SimpleNamespace(layer_attention_types=layers))
        runtime = SimpleNamespace(symbolic_source_max_model_len=2048,
                                  symbolic_source_max_batched_tokens=1024)
        for q, k, ok in ((64, 0, True), (64, 1, False), (511, 128, False), (512, 128, True),
                         (513, 128, False), (576, 128, True), (576, 1536, False), (1088, 0, False)):
            step, _ = synthetic(1, [(q, k)])
            step.model_source_inputs = K3SourceInputs(
                ("req0",), tuple(range(k, k+q)), ((1,),)*69 + ((),)*24, 4096, 4, "supports_out")
            self.assertEqual(hybrid_state(step, model, runtime) is not None, ok, (q, k))

    def test_nearby_cached_mixed_keeps_live_payloads(self):
        for model, hardware in (("qwen3-4b", "nvidia_a800"), ("qwen3-8b", "nvidia_h200")):
            with self.subTest(model=model):
                cfg = configuration(model, hardware, tp=2, pp=2)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                owners = {("main", i): i//2 for i in range(4)}
                p = fast.fast_plans.programs
                p.approximate_prefill = p.approximate_decode = True
                for n, q, k in ((1, 91, 256), (2, 94, 264)):
                    step, _ = synthetic(n, [(0, 1080), (q, k)])
                    lengths = (40, q+k)
                    self.assertIsNone(p.lookup(step))
                    result = p.phase_plans.lookup(p, step, lengths, owners)
                    if n == 1:
                        self.assertIsNone(result)
                        full = prepare_scheduled_step(fast, step, lengths)
                        predict_device_plan(full, fast, owners, summary=True)
                self.assertEqual(p.stats["attention_mixed_hits"], 1)
                plan = prepare_scheduled_step(detail, step, lengths)
                _, remote, _ = predict_device_plan(plan, detail, owners)
                self.assertTrue(remote)
                self.assertEqual({c.call_id: c.kernel_spec.transfer for c in plan.calls if c.call_id in remote},
                                 {name: c.transfer for name, c in result.calls.items()})
                p.approximate_prefill = False
                self.assertIsNone(p.lookup(step))
                self.assertIsNone(p.phase_plans.lookup(p, step, lengths, owners))

    def test_nearby_decode_across_attention_layouts(self):
        for model in ("deepseek-v3", "qwen3-30b-a3b", "glm-5.2-fp8", "deepseek-v4-flash", "kimi-k3"):
            with self.subTest(model=model):
                cfg = replace(configuration(model), max_requests=32, expert_routing_seed=42,
                              kv_block_size_tokens=256, max_model_len=8192, max_batched_tokens=2048)
                ex = runtime(cfg, True)
                p = ex.fast_plans.programs
                p.approximate_decode = True
                owners = {("main", i): 0 for i in range(2)}
                # Stay within the same indexer layout. Test the original
                # cross-boundary offset separately below.
                for i, offset in enumerate((0, 131, 300), 1):
                    rows = [(0, k+offset) for k in (1080, 1510, 1710)]
                    step, lengths = synthetic(i, rows)
                    if ex.model.kimi_k3_semantics:
                        layers = ex.model.kimi_k3_semantics.layer_attention_types
                        step.model_source_inputs = K3SourceInputs(
                            tuple(r.request_id for r in step.schedule.requests),
                            tuple(j*8192+k for j, (_, k) in enumerate(rows)),
                            tuple((1, 2, 3) if layer == "kda" else () for layer in layers),
                            8192*64, 64, None)
                    result = p.lookup(step)
                    if result is None:
                        result = p.phase_plans.lookup(p, step, lengths, owners)
                    if i == 1:
                        self.assertIsNone(result)
                        native = prepare_scheduled_step(ex, step, lengths)
                        predict_device_plan(native, ex, owners, summary=True)
                    else:
                        self.assertIsNotNone(result)
                        self.assertGreater(result.native["duration"], 0)
                self.assertEqual(p.stats["program_hits"], 2)
                self.assertEqual(p.stats["phase_representative_hits"], 0)
                self.assertEqual(p.stats["phase_native_hits"], 0)
                self.assertEqual(p.stats["attention_samples"], 1)
                if model == "deepseek-v4-flash":
                    step, _ = synthetic(4, [(0, k+393) for k in (1080, 1510, 1710)])
                    self.assertIsNone(p.attention.lookup(p, step, p.key(step)))

    def test_fixed_query_reprices_prefix_without_chaining(self):
        owners = {("main", i): 0 for i in range(2)}
        for model, counter in (("glm-5.3", "sparse_context_rebinds"),
                               ("deepseek-v4-flash", "sparse_context_rebinds"),
                               ("kimi-k2.6", "fitted_context_rebinds")):
            with self.subTest(model=model):
                cfg = replace(configuration(model), max_requests=32, expert_routing_seed=42,
                              kv_block_size_tokens=256, max_model_len=40960, max_batched_tokens=4096)
                ex = runtime(cfg, True)
                p = ex.fast_plans.programs
                p.approximate_prefill = p.approximate_decode = True
                # A full graph and its compact form are distinct. Allow two
                # independently measured compact points before extrapolating.
                for i, k in enumerate((3072, 6144, 10240, 16384), 1):
                    # Exercise the context-only fallback even if the more
                    # general variable-query program could take this batch.
                    p.attention.queries.samples.clear()
                    step, _ = synthetic(i, [(0, k//2+123), (0, k+65), (1024, k)])
                    lengths = (40, 40, 1024+k)
                    result = p.lookup(step)
                    if result is None:
                        result = p.phase_plans.lookup(p, step, lengths, owners)
                    if result is None:
                        full = prepare_scheduled_step(ex, step, lengths)
                        predict_device_plan(full, ex, owners, summary=True)
                self.assertGreater(p.stats[counter], 0)
                self.assertIsNotNone(result)
                # A fresh Fast executor with no earlier prefix witnesses.
                ref = runtime(cfg, True)
                full = prepare_scheduled_step(ref, step, lengths)
                _, _, expected = predict_device_plan(full, ref, owners, summary=True)
                self.assertLess(abs(result.native["duration"]/expected["duration"] - 1), .02)
                p.approximate_prefill = False
                self.assertIsNone(p.attention.lookup(p, step, p.key(step)))

    def test_ep_rebind_uses_current_draw_with_fixed_collectives(self):
        for model in ("qwen3-30b-a3b", "deepseek-v3-l32"):
            with self.subTest(model=model):
                cfg = replace(configuration(model, tp=2, pp=2, ep=True), max_requests=32)
                owners = {("main", i): 0 for i in range(4)}
                ex = runtime(cfg, True)
                p = ex.fast_plans.programs
                p.approximate_prefill = p.approximate_decode = True
                for i, k in enumerate((1024, 3072, 6144, 10240), 1):
                    # Force this test to exercise fixed-query EP. An
                    # equal Q/K seed also trains the variable-query path.
                    p.attention.queries.samples.clear()
                    step, _ = synthetic(i, [(0, k//2+123), (0, k+65), (1024, k)])
                    lengths = (40, 40, 1024+k)
                    result = p.lookup(step)
                    if result is None:
                        result = p.phase_plans.lookup(p, step, lengths, owners)
                    if i == 1:
                        first = tuple(p.current_counts)
                    if result is None:
                        plan = prepare_scheduled_step(ex, step, lengths)
                        predict_device_plan(plan, ex, owners, summary=True)
                self.assertNotEqual(first, tuple(p.current_counts))
                self.assertGreater(p.stats["attention_shard_rebinds"], 0)
                self.assertIsNotNone(result)
                fresh = runtime(cfg, True)
                plan = prepare_scheduled_step(fresh, step, lengths)
                _, _, expected = predict_device_plan(plan, fresh, owners, summary=True)
                self.assertLess(abs(result.native["duration"]/expected["duration"] - 1), .02)

    def test_decode_cannot_walk_beyond_original_sample(self):
        ex = runtime(configuration(), True)
        owners = {("main", i): 0 for i in range(2)}
        p = ex.fast_plans.programs
        p.approximate_decode = True
        step, lengths = synthetic(1, [(0, 260)])
        self.assertIsNone(p.lookup(step))
        self.assertIsNone(p.phase_plans.lookup(p, step, lengths, owners))
        plan = prepare_scheduled_step(ex, step, lengths)
        predict_device_plan(plan, ex, owners, summary=True)
        for k in (400, 507, 514):
            step, _ = synthetic(k, [(0, k)])
            entry = p.attention.lookup(p, step, p.key(step))
            if k > 512:
                self.assertIsNone(entry)
            else:
                self.assertIsNotNone(entry)
                self.assertGreater(p.repeat_limit(step, 1000), 0)
                self.assertLessEqual(p.repeat_limit(step, 1000), 512-k-1)
