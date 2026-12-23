"""Cell-local phase templates retain every layer and every live transfer."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from tests.unit.runtime.test_fast_programs import (
    batch, configuration, predict_device_plan, prepare_scheduled_step, runtime,
)
from astermind.engine.clock import ticks
from src.serving.workload.traced_forward import decoder_layers, trace_layer_inputs


def synthetic(number, rows):
    step = batch(number, rows)
    step.embedding_token_source = "vllm_length_only_simulation"
    step.generated_tokens = {r.request_id: 1 for r in step.schedule.requests}
    return step, tuple(q or 40 for q, _ in rows)


class PhaseTests(TestCase):
    def test_pipeline_ends_survive_source_validation_and_width_changes(self):
        from types import SimpleNamespace
        from astermind.engine.compute.cell_compute import DetailCompute, TimedPlan

        for model, pp in (("glm-5.3", 7), ("glm-5.2", 4)):
            with self.subTest(model=model):
                cfg = replace(configuration(model, tp=1, pp=pp), expert_routing_seed=42,
                              max_requests=32)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                cell = DetailCompute.__new__(DetailCompute)
                cell.execution = fast
                cell.network = SimpleNamespace(request_mode=True)
                cell.owners = {("main", i): 0 for i in range(pp)}
                programs = fast.fast_plans.programs
                programs.approximate_decode = programs.approximate_prefill = True
                self.use_phase_fallback(fast)
                widths = [[(39, 0)], [(0, 40)], [(0, 91), (10, 0)],
                          [(0, 435), (177, 0)], [(0, 2700), (0, 14), (310, 0)]]
                widths += [[(0, 32 + 300*i + k) for i in range(k)] for k in (2, 3, 4, 5)]
                errors = []
                for n, rows in enumerate(widths, 1):
                    step, lengths = synthetic(n, rows)
                    cell.requests = {r.request_id: SimpleNamespace(input_tokens=q)
                                     for q, r in zip(lengths, step.schedule.requests)}
                    result = cell.predict(step)
                    if isinstance(result, TimedPlan):
                        native = result.native
                    else:
                        _, _, native = predict_device_plan(result, fast, cell.owners, summary=True)
                    plan = prepare_scheduled_step(detail, step, lengths)
                    _, wire, expected = predict_device_plan(plan, detail, cell.owners)
                    self.assertFalse(wire)
                    errors.append(abs(native["duration"]/expected["duration"]-1))
                phases = programs.phase_plans
                self.assertIn("decode", phases.stage_ends)
                self.assertFalse(phases.full_trace)
                stages = fast.deployment.worker_pools["main"].parallel_plan.layer_to_pipeline_stage
                for i in range(len(stages)-1):
                    if stages[i] != stages[i+1]:
                        self.assertIn(i, phases.plans["decode"].layers)
                self.assertLessEqual(max(errors), .05)
                self.assertLessEqual(sum(errors)/len(errors), .02)

    def use_phase_fallback(self, execution):
        # Isolate the representative-layer and direct mixed paths. A
        # query-service hit would skip the plan under test altogether.
        bypass = patch.object(execution.fast_plans.programs.attention.queries,
                              "lookup", return_value=None)
        bypass.start()
        self.addCleanup(bypass.stop)

    def test_direct_mixed_rebinds_current_wire_and_kv(self):
        cfg = replace(configuration("deepseek-v3", tp=2, pp=4),
                      expert_routing_seed=42, max_requests=32)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", rank): rank // 2 for rank in range(8)}
        p = fast.fast_plans.programs
        self.bind(fast, owners, 1, [(0, 100)]*3 + [(31, 0)], seed=True)
        self.use_phase_fallback(fast)
        self.bind(fast, owners, 2, [(0, 200)]*3 + [(87, 0)])
        self.assertEqual(len(p.prompts.mixed), 1)
        step, lengths = synthetic(3, [(0, 120+i*260) for i in range(4)] + [(92, 0)])
        result = p.lookup(step)
        self.assertEqual(p.stats["mixed_input_hits"], 1)
        full = prepare_scheduled_step(detail, step, lengths)
        prices, remote, _ = predict_device_plan(full, detail, owners)
        self.assertTrue(remote)
        self.assertEqual({c.call_id: c.kernel_spec.transfer for c in full.calls if c.call_id in remote},
                         {name: c.transfer for name, c in result.calls.items()})
        calls = tuple(full.topological_order())
        self.assertEqual(len(calls), len(result.logical.services))
        for i, c in enumerate(calls):
            if c.kernel_spec.variant == "mla_decode":
                self.assertEqual(result.logical.services[i], ticks(prices[c.call_id].t_total_s))
        self.assertEqual(len(p.prompts.mixed), 1)
        self.assertIsNone(p.lookup(synthetic(4, [(0, 200)]*3 + [(92, 128)])[0]))
        self.assertIsNone(p.lookup(synthetic(5, [(0, 200)]*3 + [(800, 0)])[0]))
        p.approximate_prefill = False
        self.assertIsNone(p.lookup(synthetic(6, [(0, 200)]*3 + [(94, 0)])[0]))

    def test_direct_mixed_dense_local(self):
        cfg = configuration("qwen3-4b", "nvidia_a800", tp=4)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", rank): 0 for rank in range(4)}
        p = fast.fast_plans.programs
        self.bind(fast, owners, 1, [(0, 41)]*3 + [(31, 0)], seed=True)
        self.use_phase_fallback(fast)
        self.bind(fast, owners, 2, [(0, 42)]*3 + [(87, 0)])
        step, lengths = synthetic(3, [(0, 43)]*3 + [(92, 0)])
        result = p.lookup(step)
        self.assertEqual(p.stats["mixed_input_hits"], 1)
        full = prepare_scheduled_step(detail, step, lengths)
        _, _, native = predict_device_plan(full, detail, owners)
        self.assertLess(abs(result.native["duration"]/native["duration"] - 1), .05)

    def bind(self, fast, owners, number, rows, *, seed=False):
        programs = fast.fast_plans.programs
        programs.approximate_prefill = programs.approximate_decode = True
        step, lengths = synthetic(number, rows)
        self.assertIsNone(programs.lookup(step))
        result = programs.phase_plans.lookup(programs, step, lengths, owners)
        if seed:
            self.assertIsNone(result)
            plan = prepare_scheduled_step(fast, step, lengths)
            predict_device_plan(plan, fast, owners, summary=True)
        else:
            self.assertIsNotNone(result)
        return step, lengths, result

    def test_first_decode_inherits_only_the_layer_partition(self):
        for model in ("deepseek-v3", "qwen3-32b"):
            cfg = replace(configuration(model, tp=2, pp=4), max_requests=32,
                          expert_routing_seed=42 if model.startswith("deepseek") else None)
            fast, detail = runtime(cfg, True), runtime(cfg, False)
            owners = {("main", i): i//2 for i in range(8)}
            self.bind(fast, owners, 1, [(257, 0)], seed=True)
            step, lengths, current = self.bind(fast, owners, 2, [(0, 257)])
            full = prepare_scheduled_step(detail, step, lengths)
            prices, wire, _ = predict_device_plan(full, detail, owners)
            self.assertEqual(fast.fast_plans.stats["phase_partition_reuses"], 1)
            calls = tuple(full.topological_order())
            self.assertEqual({c.call_id:c.kernel_spec.transfer for c in calls if c.call_id in wire},
                             {name:c.transfer for name,c in current.calls.items()})
            self.assertEqual(len(calls), len(current.logical.services))
            for i, call in enumerate(calls):
                if call.call_id not in wire:
                    expected = ticks(prices[call.call_id].t_total_s)
                    self.assertEqual(current.logical.services[i], expected, call.call_id)

    def test_moe_pp_reprices_all_layers_and_wire(self):
        cfg = replace(configuration("deepseek-v3", tp=2, pp=4),
                      expert_routing_seed=42, max_requests=32)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", i): i//2 for i in range(8)}
        self.bind(fast, owners, 1, [(0, 80), (64, 0)], seed=True)
        self.use_phase_fallback(fast)
        template = fast.fast_plans.programs.phase_plans.plans["mixed"]
        self.assertLess(len(template.contracts), len(template.slots))
        for i, rows in enumerate(([(0, 901), (153, 0)],
                                  [(0, 800), (0, 4096), (0, 123), (1024, 0)]), 2):
            step, lengths, result = self.bind(fast, owners, i, rows)
            full = prepare_scheduled_step(detail, step, lengths)
            prices, remote, _ = predict_device_plan(full, detail, owners)
            self.assertTrue(remote)
            self.assertEqual({c.call_id: c.kernel_spec.transfer for c in full.calls if c.call_id in remote},
                             {key: c.transfer for key, c in result.calls.items()})
            self.assertEqual(len(result.logical.services), len(full.calls))
            for j, call in enumerate(full.topological_order()):
                if call.call_id not in remote:
                    self.assertEqual(result.logical.services[j], ticks(prices[call.call_id].t_total_s),
                                     call.call_id)
        self.assertEqual(fast.fast_plans.stats["phase_mixed_hits"], 2)

    def test_decode_rebuilds_multirow_graph_and_preserves_width_calibration(self):
        cfg = replace(configuration("deepseek-v3", tp=2, pp=4),
                      expert_routing_seed=42, max_requests=32)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", i): i//2 for i in range(8)}
        programs = fast.fast_plans.programs
        self.bind(fast, owners, 1, [(0, 256)], seed=True)
        self.assertIn("single_decode", programs.phase_plans.plans)
        self.assertNotIn("decode", programs.phase_plans.plans)
        self.bind(fast, owners, 2, [(0, 80), (0, 490)])
        step, lengths, result = self.bind(fast, owners, 3, [(0, 290), (0, 191), (0, 710)])
        full = prepare_scheduled_step(detail, step, lengths)
        prices, remote, _ = predict_device_plan(full, detail, owners)
        self.assertEqual({c.call_id: c.kernel_spec.transfer for c in full.calls if c.call_id in remote},
                         {key: c.transfer for key, c in result.calls.items()})
        self.assertEqual(len(result.logical.services), len(full.calls))
        for j, call in enumerate(full.topological_order()):
            if call.call_id not in remote:
                self.assertEqual(result.logical.services[j], ticks(prices[call.call_id].t_total_s),
                                 call.call_id)
        next_step, _ = synthetic(4, [(0, 140)]*4)
        self.assertIsNotNone(programs.lookup(next_step))
        self.assertEqual(fast.fast_plans.stats["decode_width_projections"], 1)

    def test_decode_switches_between_verified_launches_without_retracing(self):
        from astermind.engine.compute.fast_mode.programs import OperatorGraph
        # Same operator names, different split decisions and memory bindings.
        # Rebuild the consumer with the current binding, then compare its
        # expanded graph and every service with a full independent trace.
        for model, tp, pp, seed in (("qwen3-32b", 2, 4, None),
                                    ("qwen3-30b-a3b", 2, 2, 42)):
            with self.subTest(model=model, tp=tp, pp=pp):
                cfg = replace(configuration(model, tp=tp, pp=pp),
                              max_requests=32, expert_routing_seed=seed)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                owners = {("main", i): i // tp for i in range(tp * pp)}
                p = fast.fast_plans.programs
                self.bind(fast, owners, 1, [(0, 320), (0, 28)], seed=True)
                for i, lengths in enumerate(((2048, 16384), (214, 10), (3351, 9876, 1776)), 2):
                    step, prompts, result = self.bind(fast, owners, i, [(0, n) for n in lengths])
                    full = prepare_scheduled_step(detail, step, prompts)
                    prices, remote, _ = predict_device_plan(full, detail, owners)
                    calls, layout = fast.fast_plans.bind(full, fast, owners)
                    graph = OperatorGraph.compile(calls, layout, step.schedule.step_id)
                    self.assertEqual(result.logical.program, graph.live)
                    self.assertTrue(remote)
                    self.assertEqual({c.call_id: c.kernel_spec.transfer
                                      for c in full.calls if c.call_id in remote},
                                     {k: c.transfer for k, c in result.calls.items()})
                    self.assertEqual(len(result.logical.services), len(full.calls))
                    for j, c in enumerate(full.topological_order()):
                        if c.call_id not in remote:
                            self.assertEqual(result.logical.services[j], ticks(prices[c.call_id].t_total_s),
                                             c.call_id)
                self.assertEqual(p.stats["phase_variant_hits"], 1)
                self.assertEqual(len(p.phase_plans.context_variants["decode"]), 1)
                self.assertEqual(p.stats["phase_graph_expansions"], 1)
                self.assertEqual(p.stats["phase_plan_fallbacks"], 0)

    def test_numbered_boundary_outputs_retain_actual_cross_layer_edges(self):
        from astermind.engine.compute.fast_mode.programs import OperatorGraph

        for model in ("deepseek-v4-flash", "deepseek-v4-pro"):
            with self.subTest(model=model):
                cfg = replace(configuration(model, tp=2, pp=4), max_requests=32,
                              max_model_len=40960, max_batched_tokens=4096,
                              expert_routing_seed=42, kv_block_size_tokens=256)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                owners = {("main", rank): rank//2 for rank in range(8)}
                self.bind(fast, owners, 1, [(3144, 0)], seed=True)
                step, lengths, result = self.bind(fast, owners, 2, [(0, 3144)])
                full = prepare_scheduled_step(detail, step, lengths)
                prices, remote, _ = predict_device_plan(full, detail, owners)
                calls, layout = fast.fast_plans.bind(full, fast, owners)
                graph = OperatorGraph.compile(calls, layout, step.schedule.step_id)
                self.assertEqual(result.logical.program, graph.live)
                self.assertEqual(len(calls), len(result.logical.services))
                for i, call in enumerate(calls):
                    if call.call_id not in remote:
                        self.assertEqual(result.logical.services[i], ticks(prices[call.call_id].t_total_s))
                self.assertEqual({c.call_id:c.kernel_spec.transfer for c in calls if c.call_id in remote},
                                 {name:c.transfer for name,c in result.calls.items()})
                self.assertEqual(fast.fast_plans.stats["phase_partition_reuses"], 1)

    def test_changed_cross_layer_dependency_requires_fresh_trace(self):
        cfg = replace(configuration("qwen3-32b", tp=2, pp=4), max_requests=32)
        fast = runtime(cfg, True)
        owners = {("main", i): i // 2 for i in range(8)}
        p = fast.fast_plans.programs
        self.bind(fast, owners, 1, [(0, 320), (0, 28)], seed=True)
        boundary = p.phase_plans.decode_pattern.compact
        consumer = next(iter(boundary))
        contract, parents = boundary[consumer]
        boundary[consumer] = contract, parents | {":unverified:parent"}
        self.bind(fast, owners, 2, [(0, 2048), (0, 16384)], seed=True)
        self.assertEqual(p.stats["phase_plan_fallbacks"], 1)
        self.assertEqual(len(p.phase_plans.context_variants["decode"]), 1)

    def test_prompt_to_decode_preserves_dag_and_current_services(self):
        from astermind.engine.compute.fast_mode.programs import OperatorGraph
        for model, tp, pp, seed in (("deepseek-v3", 2, 4, 42), ("qwen3-32b", 2, 2, None)):
            with self.subTest(model=model):
                cfg = replace(configuration(model, tp=tp, pp=pp),
                              max_requests=32, expert_routing_seed=seed)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                owners = {("main", i): i // tp for i in range(tp * pp)}
                self.bind(fast, owners, 1, [(39, 0)], seed=True)
                for i, rows in enumerate(([(0, 51)], [(0, 72), (0, 291)],
                                          [(0, 149), (0, 363), (0, 114)]), 2):
                    step, lengths, result = self.bind(fast, owners, i, rows)
                    full = prepare_scheduled_step(detail, step, lengths)
                    prices, remote, _ = predict_device_plan(full, detail, owners)
                    calls, layout = fast.fast_plans.bind(full, fast, owners)
                    graph = OperatorGraph.compile(calls, layout, step.schedule.step_id)
                    self.assertEqual(result.logical.program, graph.live)
                    self.assertEqual({c.call_id: c.kernel_spec.transfer for c in calls if c.call_id in remote},
                                     {k: c.transfer for k, c in result.calls.items()})
                    for j, c in enumerate(calls):
                        if c.call_id not in remote:
                            self.assertEqual(result.logical.services[j], ticks(prices[c.call_id].t_total_s))

    def test_single_decode_native_repeats_preserve_current_context(self):
        cfg = configuration("qwen3-4b", "nvidia_a800", tp=4)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", i): 0 for i in range(4)}
        self.bind(fast, owners, 1, [(0, 51)], seed=True)
        # The earlier logical-KV program can now cover this width. Compare
        # it with the full plan, then exercise the original phase fallback
        # independently so that a hit cannot hide a broken repeat binding.
        step, lengths = synthetic(2, [(0, 1079)])
        direct = fast.fast_plans.programs.lookup(step)
        self.assertIsNotNone(direct)
        full = prepare_scheduled_step(detail, step, lengths)
        self.assertTrue(full.block_repeats)
        _, external, native = predict_device_plan(full, detail, owners)
        self.assertFalse(external)
        self.assertAlmostEqual(native["duration"], direct.native["duration"], places=12)
        fast = runtime(cfg, True)
        self.bind(fast, owners, 1, [(0, 51)], seed=True)
        with patch.object(fast.fast_plans.programs.contexts, "lookup", return_value=None):
            step, lengths, result = self.bind(fast, owners, 2, [(0, 1079)])
        self.assertAlmostEqual(native["duration"], result.native["duration"], places=12)
        self.assertEqual(fast.fast_plans.stats["phase_single_decode_hits"], 1)

    def test_native_repeat_blocks_reuse_all_occurrences(self):
        cfg = configuration("qwen3-4b", "nvidia_a800", tp=4)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", i): 0 for i in range(4)}
        self.bind(fast, owners, 1, [(128, 0)], seed=True)
        programs = fast.fast_plans.programs
        template = programs.phase_plans.plans["prefill"]
        self.assertIsNone(template.layers)
        step, lengths, result = self.bind(fast, owners, 2, [(529, 0)])
        full = prepare_scheduled_step(detail, step, lengths)
        self.assertTrue(full.block_repeats)
        self.assertEqual(len(template.graph.edges), full.logical_call_count)
        _, _, native = predict_device_plan(full, detail, owners)
        self.assertAlmostEqual(native["duration"], result.native["duration"], places=12)
        self.assertFalse(runtime(cfg, True).fast_plans.programs.phase_plans.plans)

    def test_cached_and_partial_prompt_inputs(self):
        for chunked, prefix in ((False, 256), (True, 0), (True, 256)):
            with self.subTest(chunked=chunked, prefix=prefix):
                cfg = replace(configuration("qwen3-4b", "nvidia_a800", tp=4),
                              enable_chunked_prefill=chunked, max_batched_tokens=40960)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                owners = {("main", i): 0 for i in range(4)}
                p = fast.fast_plans.programs
                p.approximate_prefill = True
                self.assertNotEqual(p.key(synthetic(1, [(80, 0)])[0]),
                                    p.key(synthetic(1, [(80, 16)])[0]))
                for i, (q, k) in enumerate(((80, prefix), (84, prefix and 288)), 1):
                    step, _ = synthetic(i, [(q, k)])
                    step.generated_tokens["req0"] = int(not chunked)
                    lengths = (1024 if chunked else q+k,)
                    self.assertIsNone(p.lookup(step))
                    result = p.phase_plans.lookup(p, step, lengths, owners)
                    if i == 1:
                        self.assertIsNone(result)
                        plan = prepare_scheduled_step(fast, step, lengths)
                        predict_device_plan(plan, fast, owners, summary=True)
                        continue
                    self.assertEqual(p.stats["prefix_input_hits"], 1)
                    full = prepare_scheduled_step(detail, step, lengths)
                    _, _, native = predict_device_plan(full, detail, owners)
                    self.assertLess(abs(result.native["duration"]/native["duration"] - 1), .05)
                far, _ = synthetic(3, [(84, 4096)])
                self.assertIsNone(p.prompts.bind_prefix(p.prompts.prefix_key(far), far.schedule, ()))

    def test_mixed_prefix_updates_wire_and_decode(self):
        cfg = replace(configuration("deepseek-v3", tp=2, pp=4),
                      expert_routing_seed=42, max_requests=32)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", i): i//2 for i in range(8)}
        p = fast.fast_plans.programs
        p.approximate_prefill = p.approximate_decode = True
        for i, (q, k) in enumerate(((192, 576), (210, 640)), 1):
            step, _ = synthetic(i, [(0, 80*i), (0, 145*i), (q, k)])
            lengths = (40, 40, q+k)
            self.assertIsNone(p.lookup(step))
            result = p.phase_plans.lookup(p, step, lengths, owners)
            if i == 1:
                self.assertIsNone(result)
                plan = prepare_scheduled_step(fast, step, lengths)
                predict_device_plan(plan, fast, owners, summary=True)
                continue
            self.assertEqual(p.stats["prefix_input_hits"], 1)
            full = prepare_scheduled_step(detail, step, lengths)
            prices, remote, _ = predict_device_plan(full, detail, owners)
            self.assertTrue(remote)
            self.assertEqual({c.call_id: c.kernel_spec.transfer for c in full.calls if c.call_id in remote},
                             {name: c.transfer for name, c in result.calls.items()})
            for j, c in enumerate(full.topological_order()):
                if c.kernel_spec.variant == "mla_decode":
                    self.assertEqual(result.logical.services[j], ticks(prices[c.call_id].t_total_s))

    @patch("astermind.engine.compute.fast_mode.prefill.PromptPrograms.bind_prefix", return_value=None)
    @patch("astermind.engine.compute.fast_mode.phase_plans.LayerPattern.expand", return_value=None)
    @patch("astermind.engine.compute.fast_mode.attention.AttentionPrograms.lookup", return_value=None)
    def test_chunk_and_prefix_only_share_structure(self, _attention, _expand, _bind_prefix):
        # Exercise native fallback if neither the boundary nor the input projection matches.
        cfg = replace(configuration("deepseek-v3", tp=2, pp=4),
                      expert_routing_seed=42, max_requests=32)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", i): i//2 for i in range(8)}
        programs = fast.fast_plans.programs
        self.bind(fast, owners, 1, [(0, 80), (64, 0)], seed=True)
        anchors = {k: len(v) for k, v in programs.reuse.samples.items()}
        # The shorter query with a cached prefix changes the kernel count.
        # Its first miss must learn a second structure without losing the first.
        rows = ((256, 0, 768), (320, 256, 768), (192, 576, 768),
                (99, 1024, 1123), (101, 1024, 1125), (192, 512, 704))
        for i, (q, kv, total) in enumerate(rows, 2):
            step, _ = synthetic(i, [(0, 80+i), (q, kv)])
            step.generated_tokens["req1"] = int(q + kv == total)
            lengths = (40, total)
            self.assertIsNone(programs.lookup(step))
            self.assertIsNone(programs.reuse.current)
            result = programs.phase_plans.lookup(programs, step, lengths, owners)
            if i in (3, 5):
                self.assertIsNone(result)
                self.assertEqual(programs.phase_plans.capture, "mixed_context")
                plan = prepare_scheduled_step(fast, step, lengths)
                predict_device_plan(plan, fast, owners, summary=True)
                continue
            self.assertIsNotNone(result)
            full = prepare_scheduled_step(detail, step, lengths)
            prices, remote, _ = predict_device_plan(full, detail, owners)
            self.assertEqual({c.call_id: c.kernel_spec.transfer for c in full.calls if c.call_id in remote},
                             {key: c.transfer for key, c in result.calls.items()})
            self.assertEqual(len(result.logical.services), len(full.calls))
            for j, c in enumerate(full.topological_order()):
                if c.call_id not in remote:
                    self.assertEqual(result.logical.services[j], ticks(prices[c.call_id].t_total_s), c.call_id)
        self.assertEqual(fast.fast_plans.stats["phase_partial_hits"], 1)
        self.assertEqual(fast.fast_plans.stats["phase_context_hits"], 3)
        self.assertEqual(len(programs.phase_plans.context_variants["mixed_context"]), 1)
        self.assertEqual(anchors, {k: len(v) for k, v in programs.reuse.samples.items()})

    def test_new_layer_bodies_preserve_full_dependencies_and_services(self):
        from astermind.engine.compute.fast_mode.programs import OperatorGraph
        cfg = replace(configuration("deepseek-v3", tp=2, pp=4),
                      expert_routing_seed=42, max_requests=32)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", i): i//2 for i in range(8)}
        p = fast.fast_plans.programs
        self.bind(fast, owners, 1, [(39, 0)], seed=True)
        for i, prefills in enumerate(([(50, 0)], [(24, 1760)], [(1152, 4092)],
                                      [(128, 1000), (300, 0)]), 2):
            rows = [(0, 80)]*4 + prefills
            step, _ = synthetic(i, rows)
            lengths = tuple(q+k if q else 40 for q, k in rows)
            self.assertIsNone(p.lookup(step))
            result = p.phase_plans.lookup(p, step, lengths, owners)
            self.assertEqual(p.stats["phase_graph_expansions"], i-1)
            # The native Detail tracer cannot mix zero and nonzero Prefill
            # prefixes. In that case compare with the full Fast trace.
            reference = runtime(cfg, True) if len(prefills) > 1 else detail
            if reference is not detail:
                reference.fast_plans.programs.approximate_prefill = True
            full = prepare_scheduled_step(reference, step, lengths)
            prices, remote, _ = predict_device_plan(full, reference, owners)
            calls, layout = fast.fast_plans.bind(full, fast, owners)
            graph = OperatorGraph.compile(calls, layout, step.schedule.step_id)
            self.assertEqual(result.logical.program, graph.live)
            self.assertEqual({c.call_id: c.kernel_spec.transfer for c in calls if c.call_id in remote},
                             {key: c.transfer for key, c in result.calls.items()})
            for j, c in enumerate(calls):
                if c.call_id not in remote:
                    self.assertEqual(result.logical.services[j], ticks(prices[c.call_id].t_total_s))
        pattern = p.phase_plans.pattern
        with trace_layer_inputs(frozenset(pattern.mapping)):
            short = prepare_scheduled_step(fast, step, lengths)
        with patch.dict(pattern.compact, {"missing boundary": ()}):
            self.assertIsNone(pattern.expand(fast, step, short, owners))

    def test_mixed_prefix_resizes_heterogeneous_rows(self):
        cfg = replace(configuration("deepseek-v3", tp=2, pp=4),
                      expert_routing_seed=42, max_requests=32)
        fast, reference = runtime(cfg, True), runtime(cfg, True)
        reference.fast_plans.programs.approximate_prefill = True
        owners = {("main", i): i//2 for i in range(8)}
        p = fast.fast_plans.programs
        p.approximate_prefill = p.approximate_decode = True
        for i, rows in enumerate(([(0, 100)]*3 + [(128, 1000), (300, 0)],
                                  [(0, 200)]*5 + [(100, 0), (210, 800), (144, 0)]), 1):
            step, _ = synthetic(i, rows)
            lengths = tuple(q+k if q else 40 for q, k in rows)
            self.assertIsNone(p.lookup(step))
            result = p.phase_plans.lookup(p, step, lengths, owners)
            if i == 1:
                self.assertIsNone(result)
                plan = prepare_scheduled_step(fast, step, lengths)
                predict_device_plan(plan, fast, owners, summary=True)
                continue
            self.assertEqual(p.stats["prefix_input_hits"], 1)
            full = prepare_scheduled_step(reference, step, lengths)
            prices, remote, _ = predict_device_plan(full, reference, owners)
            self.assertEqual({c.call_id: c.kernel_spec.transfer for c in full.calls if c.call_id in remote},
                             {key: c.transfer for key, c in result.calls.items()})
            for j, c in enumerate(full.topological_order()):
                if c.kernel_spec.variant == "mla_decode":
                    self.assertEqual(result.logical.services[j], ticks(prices[c.call_id].t_total_s))
            self.assertEqual(len(p.prompts.prefixes), 1)
            far, _ = synthetic(3, [(0, 200)]*5 + [(350, 0), (12, 800), (92, 0)])
            self.assertIsNone(p.prompts.bind_prefix(p.prompts.prefix_key(far), far.schedule,
                                                    p.current_counts))

    def test_chunk_on_native_repeat_plan(self):
        cfg = configuration("qwen3-4b", "nvidia_a800", tp=4)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", i): 0 for i in range(4)}
        programs = fast.fast_plans.programs
        programs.approximate_prefill = True
        for i, (q, kv) in enumerate(((128, 128), (203, 256)), 1):
            step, _ = synthetic(i, [(q, kv)])
            step.generated_tokens["req0"] = int(i == 2)
            lengths = (459,)
            self.assertIsNone(programs.lookup(step))
            result = programs.phase_plans.lookup(programs, step, lengths, owners)
            if i == 1:
                self.assertIsNone(result)
                plan = prepare_scheduled_step(fast, step, lengths)
                predict_device_plan(plan, fast, owners, summary=True)
                continue
            full = prepare_scheduled_step(detail, step, lengths)
            _, _, native = predict_device_plan(full, detail, owners)
            self.assertAlmostEqual(native["duration"], result.native["duration"], places=12)
        self.assertEqual(fast.fast_plans.stats["phase_context_hits"], 1)

    def test_skip_missing_emission_and_explicit_rows(self):
        programs = runtime(configuration(), True).fast_plans.programs
        programs.approximate_prefill = True
        for i, partial in enumerate((False, True)):
            step, lengths = synthetic(i, [(512, 0)])
            if partial:
                step.generated_tokens.clear()
            else:
                step.embedding_token_source = "vllm_explicit_request_token_ids"
            self.assertIsNone(programs.lookup(step))
            self.assertIsNone(programs.phase_plans.lookup(programs, step, lengths, {}))
            self.assertIsNone(programs.phase_plans.capture)

    def test_chunk_guards(self):
        programs = runtime(configuration(), True).fast_plans.programs
        for enabled, q, kv, prompt, emitted in (
                (False, 64, 64, 128, 1), (True, 64, 64, 127, 1),
                (True, 64, 64, 129, 1), (True, 1, 64, 65, 1)):
            with self.subTest(enabled=enabled, q=q, prompt=prompt):
                programs.approximate_prefill = enabled
                step, _ = synthetic(1, [(q, kv)])
                step.generated_tokens["req0"] = emitted
                self.assertIsNone(programs.lookup(step))
                self.assertIsNone(programs.phase_plans.lookup(programs, step, (prompt,), {}))
                self.assertIsNone(programs.phase_plans.capture)

    def test_trace_scope_restored_on_failure(self):
        with self.assertRaises(ValueError):
            with trace_layer_inputs({0, 3}):
                self.assertEqual(list(decoder_layers(1, 6)), [3])
                raise ValueError
        self.assertEqual(list(decoder_layers(1, 6)), list(range(1, 6)))
