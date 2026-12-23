"""Operator graph calibration and replay against the unmodified Detail path."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from tests.unit.runtime.test_fast_compiled import (
    ROOT, MidlayerCellConfig, ScheduledRequest, ScheduleStep,
    create_midlayer_runtime, prepare_scheduled_step, predict_device_plan,
)
from astermind.engine.compute.fast_mode.programs import OperatorGraph
from astermind.engine.compute.fast_mode.live import LiveGraph, LiveSchedule
from astermind.engine.compute.request_worker import LocalQueue
from astermind.engine.clock import Time


def batch(number, rows):
    requests = tuple(ScheduledRequest(
        f"req{i}", "prefill" if q else "decode", q, int(q == 0), computed_tokens=context,
    ) for i, (q, context) in enumerate(rows))
    schedule = ScheduleStep(f"main:vllm:{number}", "main", requests)
    return SimpleNamespace(schedule=schedule, embedding_token_ids=(42,) * schedule.token_count,
                           model_source_inputs=None, kv_cache_events=())


def configuration(model="qwen3-8b", hw="nvidia_h200", tp=2, pp=1, ep=False):
    return MidlayerCellConfig(
        ROOT, model_file=f"configs/model/{model}.json", hardware_id=hw,
        hardware_file=f"configs/hardware/{hw}.yaml", tensor_parallel_size=tp,
        pipeline_parallel_size=pp, enable_expert_parallel=ep, expert_routing_seed=42 if ep else None,
        scheduler_adapter="vllm_0_30", max_model_len=40960, max_batched_tokens=4096,
        num_kv_blocks=4096, enable_chunked_prefill=True)


def runtime(cfg, fast):
    return create_midlayer_runtime(
        replace(cfg, compute_mode="fast_mode") if fast else cfg, with_scheduler=False)[1]


def evaluate(execution, step, owners, *, fast=False):
    if fast:
        result = execution.fast_plans.programs.lookup(step)
        if result is not None:
            return result.native["duration"], True
    lengths = tuple(r.input_tokens + r.computed_tokens if r.input_tokens else min(r.computed_tokens, 8)
                    for r in step.schedule.requests)
    plan = prepare_scheduled_step(execution, step, lengths)
    _, external, result = predict_device_plan(plan, execution, owners, summary=fast)
    assert not external
    return result["duration"], False


class OperatorTests(TestCase):
    @staticmethod
    def prompt(number, length, mixed=False):
        rows = ([(0, 40)] if mixed else []) + [(length, 0)]
        step = batch(number, rows)
        step.embedding_token_source = "vllm_length_only_simulation"
        step.generated_tokens = {r.request_id: 1 for r in step.schedule.requests}
        return step

    def test_prompt_projection_requires_fresh_synthetic_rows(self):
        from astermind.engine.compute.fast_mode.prefill import prompt_shape
        cfg = configuration("qwen3-4b", "nvidia_a800", tp=4)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", i): 0 for i in range(4)}
        p = fast.fast_plans.programs
        p.approximate_prefill = True
        self.assertFalse(evaluate(fast, self.prompt(1, 39), owners, fast=True)[1])
        row = self.prompt(2, 46)
        result, hit = evaluate(fast, row, owners, fast=True)
        self.assertTrue(hit)
        self.assertLess(abs(result / evaluate(detail, row, owners)[0] - 1), .1)
        self.assertEqual(fast.fast_plans.stats["prefill_projections"], 1)
        self.assertIsNone(p.lookup(self.prompt(4, 61)))
        p.approximate_prefill = False
        self.assertIsNone(p.lookup(row))
        p.approximate_prefill = True
        row.generated_tokens["req0"] = 0
        self.assertIsNone(prompt_shape(row, p.key(row), fast))
        row.generated_tokens["req0"] = 1
        row.embedding_token_source = "vllm_explicit_request_token_ids"
        self.assertIsNone(prompt_shape(row, p.key(row), fast))
        self.assertIsNone(p.lookup(self.prompt(3, 46, mixed=True)))

    def test_prompt_template_rebinds_mla_width_and_pipeline_payloads(self):
        cfg = replace(configuration("deepseek-v3", tp=2, pp=4), expert_routing_seed=42)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        programs = fast.fast_plans.programs
        programs.approximate_prefill = True
        owners = {("main", rank): rank // 2 for rank in range(8)}

        def mixed(number, width, prompt, context):
            step = batch(number, [(0, context+i) for i in range(width)]+[(prompt, 0)])
            step.embedding_token_source = "vllm_length_only_simulation"
            step.generated_tokens = {r.request_id: 1 for r in step.schedule.requests}
            return step

        for n, width, q in ((1, 1, 512), (2, 3, 1024)):
            step = mixed(n, width, q, 200)
            self.assertIsNone(programs.lookup(step))
            plan = prepare_scheduled_step(fast, step, (40,)*width+(q,))
            predict_device_plan(plan, fast, owners, summary=True)
        target = mixed(3, 2, 1210, 800)
        actual = programs.lookup(target)
        self.assertIsNotNone(actual)
        self.assertEqual(fast.fast_plans.stats["prompt_width_rebinds"], 1)
        self.assertEqual(fast.fast_plans.stats["mixed_template_hits"], 1)
        native = prepare_scheduled_step(detail, target, (40, 40, 1210))
        predictions, external, _ = predict_device_plan(native, detail, owners)
        expected = {c.call_id: c.kernel_spec.transfer for c in native.calls if c.call_id in external}
        self.assertTrue(expected)
        self.assertEqual({name: c.transfer for name, c in actual.calls.items()}, expected)
        from astermind.engine.clock import ticks
        mla = [i for i, c in enumerate(native.topological_order()) if c.kernel_spec.variant == "mla_decode"]
        self.assertTrue(mla)
        ordered = native.topological_order()
        for i in mla:
            self.assertEqual(actual.logical.services[i], ticks(predictions[ordered[i].call_id].t_total_s))
        longer = programs.lookup(mixed(4, 2, 1210, 4096))
        self.assertNotEqual(actual.logical.services[mla[0]], longer.logical.services[mla[0]])
        self.assertEqual(len(programs.prompts.anchors), 2)
        self.assertIsNone(programs.lookup(mixed(5, 4, 1210, 800)))
        self.assertIsNone(programs.lookup(mixed(6, 2, 3000, 800)))
        programs.approximate_prefill = False
        self.assertIsNone(programs.lookup(mixed(7, 2, 1210, 800)))

    def test_prompt_template_rejects_mismatched_structure(self):
        from astermind.engine.compute.fast_mode.prefill import PromptTemplate
        cfg = configuration("qwen3-4b", "nvidia_a800", tp=4)
        fast = runtime(cfg, True)
        p = fast.fast_plans.programs
        p.approximate_prefill = True
        owners = {("main", i): 0 for i in range(4)}
        for i, q in enumerate((256, 512)):
            evaluate(fast, self.prompt(i, q), owners, fast=True)
        a, b = p.prompts.anchors.values()
        self.assertIsNone(PromptTemplate.compile(a, replace(b, signature=b"different")))
        self.assertIsNone(PromptTemplate.compile(a, replace(b, terms=())))
        self.assertIsNone(p.lookup(self.prompt(3, 511)))  # different alignment
        partial = self.prompt(4, 544)
        partial.generated_tokens.clear()
        self.assertIsNone(p.lookup(partial))

    def test_mixed_pipeline_rebinds_pp_payloads(self):
        cfg = configuration(tp=2, pp=2)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", i): i//2 for i in range(4)}
        p = fast.fast_plans.programs
        p.approximate_prefill = True
        for i, n in enumerate((96, 102, 92)):
            step = self.prompt(i, n, mixed=True)
            result = p.lookup(step)
            if i < 2:
                self.assertIsNone(result)
                plan = prepare_scheduled_step(fast, step, (39, n))
                predict_device_plan(plan, fast, owners, summary=True)
            else:
                self.assertIsNotNone(result)
                plan = prepare_scheduled_step(detail, step, (39, n))
                _, external, _ = predict_device_plan(plan, detail, owners)
                self.assertTrue(external)
                self.assertEqual({c.call_id: c.kernel_spec.transfer for c in plan.calls if c.call_id in external},
                                 {name: c.transfer for name, c in result.calls.items()})
        self.assertEqual(fast.fast_plans.stats["mixed_projections"], 1)

    def test_long_prompt_checks_ratio_even_inside_same_bucket(self):
        cfg = configuration("qwen3-4b", "nvidia_a800", tp=4)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        p = fast.fast_plans.programs
        p.approximate_prefill = True
        owners = {("main", i): 0 for i in range(4)}
        evaluate(fast, self.prompt(1, 195), owners, fast=True)
        near = self.prompt(2, 219)
        duration, hit = evaluate(fast, near, owners, fast=True)
        self.assertTrue(hit)
        self.assertLess(abs(duration / evaluate(detail, near, owners)[0] - 1), .1)
        self.assertIsNone(p.lookup(self.prompt(3, 250)))
        self.assertIsNone(p.lookup(self.prompt(4, 208)))  # different alignment

    def test_prompt_count_rebinds_activation_and_output_axes(self):
        cfg = configuration("qwen3-4b", "nvidia_a800", tp=4)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", i): i//2 for i in range(4)}
        p = fast.fast_plans.programs
        p.approximate_prefill = True

        def mixed(n, length=39):
            step = batch(n, [(0, 40)]+[(length, 0)]*n)
            step.embedding_token_source = "vllm_length_only_simulation"
            step.generated_tokens = {r.request_id: 1 for r in step.schedule.requests}
            return step

        for n in (3, 5):
            step = mixed(n)
            self.assertIsNone(p.lookup(step))
            plan = prepare_scheduled_step(fast, step, (39,)*(n+1))
            predict_device_plan(plan, fast, owners, summary=True)
        for n in (4, 7):
            step = mixed(n)
            result = p.lookup(step)
            self.assertIsNotNone(result)
            plan = prepare_scheduled_step(detail, step, (39,)*(n+1))
            _, external, _ = predict_device_plan(plan, detail, owners)
            expected = {c.call_id: c.kernel_spec.transfer for c in plan.calls if c.call_id in external}
            self.assertTrue(any(":lm-head:" in name for name in expected))
            self.assertEqual({name: c.transfer for name, c in result.calls.items()}, expected)
        self.assertIsNone(p.lookup(mixed(11)))
        self.assertIsNone(p.lookup(mixed(4, 61)))
        p.approximate_prefill = False
        self.assertIsNone(p.lookup(mixed(4)))

    def test_local_single_sample_reprices_nvlink_and_preserves_float_seconds(self):
        from src.kernel.kernel_spec import KernelKind
        from astermind.engine.compute.fast_mode.decode_widths import dense_key
        cfg = replace(configuration("qwen3-4b", "nvidia_a800", tp=4), max_requests=32)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        programs = fast.fast_plans.programs
        programs.approximate_decode = True
        owners = {("main", rank): 0 for rank in range(4)}

        def step(n, context=40):
            result = batch(n, [(0, context)] * n)
            result.embedding_token_source = "vllm_length_only_simulation"
            return result

        self.assertFalse(evaluate(fast, step(8), owners, fast=True)[1])
        for width in (4, 7, 16):
            scheduled = step(width)
            estimate, hit = evaluate(fast, scheduled, owners, fast=True)
            self.assertTrue(hit)
            expected, _ = evaluate(detail, scheduled, owners)
            self.assertLess(abs(estimate/expected-1), .1)
            (graph, vector, _), _ = programs.widths.lookup(dense_key(programs.key(scheduled)))
            plan = prepare_scheduled_step(detail, scheduled, (8,)*width)
            prices, external, _ = predict_device_plan(plan, detail, owners)
            self.assertFalse(external)
            self.assertFalse(graph.remote)
            indices = [(i, c) for i, c in enumerate(plan.topological_order())
                       if c.kernel_spec.kind is KernelKind.COMMUNICATION]
            self.assertTrue(indices)
            for i, c in indices:
                self.assertEqual(vector[i], prices[c.call_id].t_total_s)
        self.assertEqual(fast.fast_plans.stats["local_width_builds"], 3)
        self.assertGreater(fast.fast_plans.stats["local_collective_reprices"], 0)
        self.assertIsNone(programs.lookup(step(3)))  # below half of the one native width
        self.assertIsNone(programs.lookup(step(17)))
        self.assertIsNone(programs.lookup(step(7, context=260)))
        self.assertIsNone(dense_key(programs.key(step(16, context=2030))))
        self.assertIsNone(dense_key(programs.key(step(8, context=128))))
        self.assertIsNotNone(dense_key(programs.key(step(8, context=127))))
        programs.approximate_decode = False
        self.assertIsNone(programs.lookup(step(7)))

    def test_cross_satellite_pipeline_needs_two_samples_and_live_pp(self):
        cfg = replace(configuration(tp=2, pp=2), max_requests=32)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        programs = fast.fast_plans.programs
        programs.approximate_decode = True
        owners = {("main", rank): rank//2 for rank in range(4)}
        for i, n in enumerate((16, 15, 13, 20, 32)):
            step = batch(i, [(0, 40)]*n)
            step.embedding_token_source = "vllm_length_only_simulation"
            result = programs.lookup(step)
            if n in (16, 15):
                self.assertIsNone(result)
                plan = prepare_scheduled_step(fast, step, (39,)*n)
                predict_device_plan(plan, fast, owners, summary=True)
                continue
            self.assertIsNotNone(result)
            native = prepare_scheduled_step(detail, step, (39,)*n)
            _, external, _ = predict_device_plan(native, detail, owners)
            self.assertTrue(external)
            self.assertEqual({k: c.transfer for k, c in result.calls.items()},
                             {c.call_id: c.kernel_spec.transfer for c in native.calls if c.call_id in external})
        self.assertGreater(fast.fast_plans.stats["local_collective_reprices"], 0)
        self.assertEqual(fast.fast_plans.stats["local_width_builds"], 0)
        self.assertEqual(fast.fast_plans.stats["isl_width_growth_builds"], 2)

    def test_prompt_ring_rebinds_tp_payloads_and_keeps_logits(self):
        cfg = replace(configuration("deepseek-v3", tp=8), expert_routing_seed=42)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        programs = fast.fast_plans.programs
        programs.approximate_prefill = True
        owners = {("main", rank): rank // 2 for rank in range(8)}
        for number, length in enumerate((39, 33)):
            step = self.prompt(number, length)
            self.assertIsNone(programs.lookup(step))
            plan = prepare_scheduled_step(fast, step, (length,))
            predict_device_plan(plan, fast, owners, summary=True)
            if number == 0:
                repeat = programs.lookup(self.prompt(90, length))
                self.assertIsNotNone(repeat)
                self.assertEqual(fast.fast_plans.stats["prefill_projections"], 1)
        step = self.prompt(2, 46)
        result = programs.lookup(step)
        self.assertIsNotNone(result)
        native = prepare_scheduled_step(detail, step, (46,))
        expected = {c.call_id: c.kernel_spec.transfer for c in native.calls if c.kernel_spec.transfer}
        self.assertTrue(any(":lm-head:" in name for name in expected))
        self.assertEqual({name: c.transfer for name, c in result.calls.items()}, expected)
        self.assertEqual(fast.fast_plans.stats["prefill_projections"], 2)

    def test_resized_decode_reuses_edges_but_rebinds_every_isl_payload(self):
        cfg = replace(configuration("deepseek-v3", tp=8), expert_routing_seed=42)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        programs = fast.fast_plans.programs
        programs.approximate_decode = True
        owners = {("main", i): i // 2 for i in range(8)}

        def scheduled(n):
            step = batch(20-n, [(0, 82+j) for j in range(n)])
            step.embedding_token_source = "vllm_length_only_simulation"
            return step

        for n in (8, 7):
            step = scheduled(n)
            self.assertIsNone(programs.lookup(step))
            plan = prepare_scheduled_step(fast, step, (39,) * n)
            predict_device_plan(plan, fast, owners, summary=True)
        for n in (6, 4, 9, 16):
            step = scheduled(n)
            anchor = 7 if n < 7 else 8
            base = programs.widths.samples["main", step.schedule.requests[0].data_parallel_rank, anchor]
            graph = base.program[0][0]
            actual = programs.lookup(step)
            self.assertIsNotNone(actual)
            self.assertIsNot(actual.logical.program, graph.live)
            self.assertTrue(actual.logical.program.successors is graph.live.successors)
            native = prepare_scheduled_step(detail, step, (39,) * n)
            expected = {c.call_id: c.kernel_spec.transfer for c in native.calls if c.kernel_spec.transfer}
            self.assertEqual({name: c.transfer for name, c in actual.calls.items()}, expected)
            self.assertGreater(len(expected), 1)
        self.assertEqual(fast.fast_plans.stats["decode_width_projections"], 4)
        self.assertEqual(fast.fast_plans.stats["isl_width_growth_builds"], 2)
        self.assertIsNone(programs.lookup(scheduled(17)))
        self.assertIsNone(programs.lookup(scheduled(3)))  # projections never seed new samples
        self.assertIsNone(programs.lookup(batch(21, [(0, 81)] * 5)))  # explicit token IDs
        programs.approximate_decode = False
        self.assertIsNone(programs.lookup(scheduled(5)))

    def test_projected_row_service_preserves_fixed_and_per_token_limits(self):
        from astermind.engine.compute.fast_mode.decode_widths import _row_service
        self.assertEqual(_row_service(100, 100, 8, 10, 4), 100)
        self.assertEqual(_row_service(80, 100, 8, 10, 4), 40)
        self.assertEqual(_row_service(100, 120, 8, 10, 4), 60)
        self.assertEqual(_row_service(100, 900, 8, 10, 4), 50)
        self.assertEqual(_row_service(100, 80, 10, 8, 15), 150)
        self.assertEqual(_row_service(100, 120, 10, 8, 15), 100)
        self.assertEqual(_row_service(100, 110, 8, 10, 9), 105)
        self.assertIsNone(_row_service(None, None, 8, 10, 4))

    def test_attention_budget_includes_noncritical_branches_and_repeated_slots(self):
        from astermind.engine.compute.fast_mode.decode_costs import attention_budget
        # A chain of two attention calls runs beside a longer fixed branch.
        # The join uses a third predecessor. ISL contributes no fixed time.
        edges = ((0, -1, -1, (), 0, 0), (1, -1, -1, (), 0, 1),
                 (1, 1, -1, (), 1, 2), (2, -1, -1, (), 0, 3),
                 (3, 0, 3, (2,), 0, 4))
        graph = SimpleNamespace(remote={2}, edges=edges)
        groups = (SimpleNamespace(positions=(1,)),)
        self.assertEqual(attention_budget(graph, (10000, 99, None, 101), groups), 50)
        graph.remote = set()
        self.assertAlmostEqual(attention_budget(graph, (1., .01, .01, .2), groups), .006)

    def test_uniform_expert_occupancy_screen(self):
        from astermind.engine.compute.fast_mode.decode_costs import mean_active_experts
        self.assertEqual(mean_active_experts(1, 256, 8), 8)
        self.assertEqual(mean_active_experts(32, 16, 16), 16)
        self.assertIsNone(mean_active_experts(2, 2, 1))
        self.assertIsNone(mean_active_experts(0, 256, 8))
        self.assertAlmostEqual(mean_active_experts(32, 256, 8), 256*(1-(248/256)**32))

    def test_fp8_decode_refreshes_both_expert_draw_and_kv_selection(self):
        from astermind.engine.clock import ticks
        cfg = replace(configuration("deepseek-v3", tp=8), expert_routing_seed=42)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        programs = fast.fast_plans.programs
        owners = {("main", i): i // 2 for i in range(8)}
        lengths = (39,) * 32
        seed = batch(1, [(0, 40)] * 32)
        self.assertIsNone(programs.lookup(seed))
        predict_device_plan(prepare_scheduled_step(fast, seed, lengths), fast, owners, summary=True)
        self.assertTrue(programs.experts.fp8_decode)
        for i, length in enumerate((41, 255), 2):
            step = batch(i, [(0, length + j) for j in range(32)])
            actual = programs.lookup(step)
            self.assertIsNotNone(actual)
            plan = prepare_scheduled_step(detail, step, lengths)
            prices, external, _ = predict_device_plan(plan, detail, owners)
            self.assertTrue(external)
            self.assertEqual(set(actual.calls), external)
            expected = tuple(None if c.call_id in external else ticks(prices[c.call_id].t_total_s)
                             for c in plan.topological_order())
            self.assertEqual(actual.logical.services, expected)
        self.assertEqual(fast.fast_plans.stats["program_misses"], 1)
        self.assertGreaterEqual(fast.fast_plans.stats["expert_kernel_predictions"], 2)
        self.assertGreaterEqual(fast.fast_plans.stats["expert_formula_calls"], 2)
        self.assertGreaterEqual(fast.fast_plans.stats["mla_formula_calls"], 2)
        self.assertEqual(fast.fast_plans.stats["approximate_decode_steps"], 0)
        programs.approximate_decode = True
        first = programs.lookup(batch(4, [(0, 256 + j) for j in range(32)]))
        second = programs.lookup(batch(5, [(0, 257 + j) for j in range(32)]))
        distant = programs.lookup(batch(6, [(0, 4096 + j) for j in range(32)]))
        self.assertEqual(fast.fast_plans.stats["approximate_decode_steps"], 3)
        # A single routing group can change the active expert count even
        # within one attention tile. Verify both draws against Detail.
        self.assertEqual(fast.fast_plans.stats["service_routed_draws"], 3)
        for number, bound in ((4, first), (5, second), (6, distant)):
            context = 4096 if number == 6 else 252 + number
            source = batch(number, [(0, context + j) for j in range(32)])
            plan = prepare_scheduled_step(detail, source, lengths)
            prices, external, _ = predict_device_plan(plan, detail, owners)
            expected = tuple(None if c.call_id in external else ticks(prices[c.call_id].t_total_s)
                             for c in plan.topological_order())
            self.assertEqual(bound.logical.services, expected)
        self.assertNotEqual(first.logical.services, distant.logical.services)
        for step in (first, second, distant):
            self.assertEqual([x is None for x in step.logical.services],
                             [x is None for x in expected])
            self.assertEqual([c.transfer for c in step.calls.values()],
                             [c.transfer for c in actual.calls.values()])

    def test_context_rebind_matches_native_and_keeps_live_transfers(self):
        from astermind.engine.clock import ticks
        cfg = replace(configuration("deepseek-v3", tp=8), expert_routing_seed=42)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", rank): rank // 2 for rank in range(8)}
        programs = fast.fast_plans.programs
        seed = batch(1, [(0, 597)])
        self.assertIsNone(programs.lookup(seed))
        plan = prepare_scheduled_step(fast, seed, (597,))
        predict_device_plan(plan, fast, owners, summary=True)
        for ordinal, length in enumerate((640, 1024, 4096), 2):
            scheduled = batch(ordinal, [(0, length)])
            result = programs.lookup(scheduled)
            self.assertIsNotNone(result)
            original = prepare_scheduled_step(detail, scheduled, (597,))
            prices, external, _ = predict_device_plan(original, detail, owners)
            calls = original.topological_order()
            self.assertTrue(external)
            expected = tuple(None if c.call_id in external else ticks(prices[c.call_id].t_total_s)
                             for c in calls)
            self.assertEqual(result.logical.services, expected)
            self.assertEqual({k for k in result.calls}, external)
            for c in calls:
                if c.call_id in external:
                    self.assertEqual(result.calls[c.call_id].transfer, c.kernel_spec.transfer)
        self.assertEqual(fast.fast_plans.stats["kv_context_rebinds"], 3)
        # A single unsharded top-k draw has an invariant histogram. The
        # operators are reusable inside a tile, but the KV tile is still live.
        from unittest.mock import patch
        with patch("astermind.engine.compute.fast_mode.programs._expert_load",
                   side_effect=AssertionError("repeated top-k draw")):
            again = programs.lookup(batch(7, [(0, 4096)]))
        self.assertEqual(again.logical.services, result.logical.services)
        self.assertEqual(set(again.calls), {name.replace("main:vllm:4:", "main:vllm:7:")
                                           for name in result.calls})
        self.assertGreater(fast.fast_plans.stats["single_expert_histograms"], 0)
        longer = programs.lookup(batch(8, [(0, 8192)]))
        self.assertNotEqual(again.logical.services, longer.logical.services)
        self.assertIsNone(programs.lookup(batch(5, [(0, 8192), (0, 8192)])))
        self.assertIsNone(programs.lookup(batch(6, [(1, 8192)])))

    def test_query_projection_alignment(self):
        from astermind.engine.compute.fast_mode.geometry import projection_key

        def sample(q, *others):
            step = batch(1, [(q, 0), *others])
            self.assertIsNone(projection_key(step))
            step.embedding_token_source = "vllm_length_only_simulation"
            return projection_key(step)

        self.assertEqual(sample(257), sample(270))
        self.assertNotEqual(sample(63), sample(64))
        self.assertNotEqual(sample(257, (0, 32)), sample(271, (0, 32)))
        self.assertNotEqual(sample(257), sample(257, (0, 32)))

    def test_calibration_does_not_retain_full_source_bindings(self):
        worker = runtime(configuration(), True)
        owners = {("main", rank): "s" for rank in (0, 1)}
        full = worker._prediction_memo
        before = full.entry_count
        for i, rows in enumerate(([(97, 0)], [(0, 234)], [(0, 230), (63, 128)])):
            price, hit = evaluate(worker, batch(i, rows), owners, fast=True)
            self.assertFalse(hit)
            self.assertGreater(price, 0)
        self.assertEqual(full.entry_count, before)
        self.assertLessEqual(worker.fast_plans.calibration.entry_count, 256)
        self.assertEqual(worker.fast_plans.stats["program_misses"], 3)

    def test_long_decode_rebinds_each_attention_service(self):
        cfg = configuration("qwen3-4b", "metax_c500", tp=1)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", 0): "s"}
        samples = []
        for i, contexts in enumerate(((32768, 8192, 32768, 8192),
                                      (40959, 10239, 40959, 10239),
                                      (32768, 8192, 32768, 8192))):
            step = batch(i, [(0, k) for k in contexts])
            step.embedding_token_source = "vllm_length_only_simulation"
            reference, _ = evaluate(detail, step, owners)
            estimate, hit = evaluate(fast, step, owners, fast=True)
            self.assertEqual(hit, i > 0)
            self.assertLess(abs(estimate / reference - 1), .1)
            samples.append(estimate)
        self.assertGreater(samples[1], samples[0])
        self.assertAlmostEqual(samples[0], samples[2], places=14)
        self.assertEqual(fast.fast_plans.stats["decode_projections"], 2)
        self.assertIsNone(fast.fast_plans.programs.lookup(batch(10, [(0, 32768)] * 4)))

    def test_each_call_changes_critical_path(self):
        graph = OperatorGraph(((0, -1, -1, (), 0, 0), (1, -1, -1, (), 0, 1),
                               (2, 0, 1, (), 0, 2), (0, 2, -1, (), 1, 3)), frozenset(), ())
        self.assertEqual(graph.solve((2., 5., 1.)), 8.)
        self.assertEqual(graph.solve((7., 5., 1.)), 15.)

    def test_binary_join_solver_against_python(self):
        from unittest.mock import patch
        import random
        rng = random.Random(37)
        edges = []
        for i in range(700):
            deps = rng.sample(range(i), min(i, rng.randrange(6)))
            a, b, *rest = deps + [-1] * max(0, 2 - len(deps))
            edges.append((i % 47, a, b, tuple(rest), -1, i))
        graph = OperatorGraph(tuple(edges), frozenset(), ())
        with patch("astermind.engine.compute.fast_mode.programs.compile_local", return_value=None):
            python = OperatorGraph(tuple(edges), frozenset(), ())
        for _ in range(20):
            prices = tuple(rng.random()*1e-5 for _ in range(47))
            self.assertEqual(graph.solve(prices), python.solve(prices))

    def test_replay_against_detail(self):
        for cfg in (configuration(), configuration("qwen3-4b", "nvidia_a800")):
            baseline = runtime(cfg, False)
            accelerated = runtime(cfg, True)
            owners = {("main", rank): "s" for rank in (0, 1)}
            for i, rows in enumerate((
                    ((8, 0),), ((128, 0),), ((64, 128),), ((0, 512),),
                    ((0, 1024), (32, 0)), ((0, 4096), (0, 512)))):
                with self.subTest(hardware=cfg.hardware_id, rows=rows):
                    sample = batch(2*i, rows)
                    evaluate(accelerated, sample, owners, fast=True)
                    target = batch(2*i+1, [(q, k+31 if k else k) for q, k in rows])
                    expected, _ = evaluate(baseline, target, owners)
                    actual, reused = evaluate(accelerated, target, owners, fast=True)
                    if any(q and k for q, k in rows):
                        # Explicit inputs have no length-only projection. A new
                        # Prefill prefix must miss even in the same Decode tile.
                        self.assertFalse(reused)
                        self.assertAlmostEqual(actual, expected, places=12)
                        repeat = batch(100+i, [(q, k+31 if k else k) for q, k in rows])
                        actual, reused = evaluate(accelerated, repeat, owners, fast=True)
                    self.assertTrue(reused)
                    self.assertLess(abs(actual / expected - 1), .10)
            target.model_source_inputs = object()
            self.assertIsNone(accelerated.fast_plans.programs.lookup(target))

    def test_independent_releases_wait_for_live_completions(self):
        # Two concurrent paths have different release times. Only one of
        # them needs to finish for the third transfer to become runnable.
        graph = LiveGraph.compile((
            (0, -1, -1, (), -1, 0), (1, -1, -1, (), -1, 1),
            (2, 0, -1, (), -1, 2), (3, 1, -1, (), -1, 3),
            (4, 2, -1, (), -1, 4), (5, 3, 4, (), -1, 5),
        ), {2, 3, 4})
        ids = {2: "a", 3: "b", 4: "c"}
        schedule = LiveSchedule(graph, (3, 7, None, None, None, 5), ids)
        for delay, finish in ((2, 19), (30, 42)):
            loop = LocalQueue()
            starts = []
            done = []

            def submit(state, op, reply, task):
                starts.append((op, loop.now_s.ticks))
                cost = dict(a=delay, b=7, c=4)[op]
                loop.schedule(Time.from_ticks(loop.now_s.ticks + cost), 1, "reply",
                              lambda: reply(None))

            executor = SimpleNamespace(loop=loop, cell_id="cell",
                                       _operator=lambda call, *_: call, _submit_batch_task=submit)
            schedule.start(executor, "step", "main", None, {v: v for v in ids.values()},
                           {"alive": True}, lambda: done.append(loop.now_s.ticks))
            loop.run_before(None, lambda: False)
            self.assertEqual(sorted(starts), [("a", 3), ("b", 7), ("c", 3 + delay)])
            self.assertEqual(done, [finish])

    def test_dynamic_experts_are_repriced_on_the_current_step(self):
        cfg = configuration("qwen3-30b-a3b", ep=True)
        baseline, fast = runtime(cfg, False), runtime(cfg, True)
        fast.fast_plans.programs.approximate_decode = True
        owners = {("main", rank): "s" for rank in (0, 1)}
        for i in range(5):
            step = batch(i, [(0, 512 + i)])
            expected, _ = evaluate(baseline, step, owners)
            actual, _ = evaluate(fast, step, owners, fast=True)
            self.assertLess(abs(actual / expected - 1), .10)
        self.assertGreater(fast.fast_plans.stats["expert_rebinds"], 0)
        self.assertEqual(fast.fast_plans.stats["approximate_decode_steps"], 0)

    def test_novel_expert_loads_use_native_kernel_with_current_draw(self):
        from astermind.engine.clock import ticks
        from src.kernel.kernel_spec import KernelKind
        cfg = configuration("qwen3-30b-a3b", ep=True)
        reference, fast = runtime(cfg, False), runtime(cfg, True)
        programs = fast.fast_plans.programs
        owners = {("main", rank): str(rank) for rank in (0, 1)}
        for i, rows in enumerate(([(0, 512)], [(64, 0)], [(32, 128)], [(0, 128), (4, 0)])):
            lengths = tuple(q + length if q else 8 for q, length in rows)
            seed = batch(8*i, rows)
            self.assertIsNone(programs.lookup(seed))
            plan = prepare_scheduled_step(fast, seed, lengths)
            predict_device_plan(plan, fast, owners, summary=True)
            scheduled = batch(8*i+1, rows)
            actual = programs.lookup(scheduled)
            plan = prepare_scheduled_step(reference, scheduled, lengths)
            expected, _, _ = predict_device_plan(plan, reference, owners)
            prices = [(actual.logical.services[j], ticks(expected[c.call_id].t_total_s))
                      for j, c in enumerate(plan.calls) if c.kernel_spec.kind is KernelKind.FUSED_MOE]
            self.assertTrue(prices)
            self.assertTrue(all(x == y for x, y in prices))
        self.assertGreater(fast.fast_plans.stats["expert_kernel_predictions"], 0)
        self.assertEqual(fast.fast_plans.stats["program_misses"], 4)

    def test_live_transfers_are_unpriced_and_rebound(self):
        execution = runtime(configuration(pp=2), True)
        programs = execution.fast_plans.programs
        owners = {("main", rank): rank // 2 for rank in range(4)}
        step = batch(11, [(0, 512)])
        self.assertIsNone(programs.lookup(step))
        plan = prepare_scheduled_step(execution, step, (8,))
        _, remote, _ = predict_device_plan(plan, execution, owners, summary=True)
        self.assertTrue(remote)
        rebound = programs.lookup(batch(12, [(0, 513)]))
        self.assertEqual({k for k, v in rebound.calls.items() if v.duration is None},
                         {k.replace("vllm:11:", "vllm:12:") for k in remote})
        self.assertEqual(len(rebound.logical), plan.logical_call_count)
        self.assertFalse(rebound.native)
