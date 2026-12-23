"""Fast packed GQA calibration, changing prefixes and native fallbacks."""
from collections import Counter
from dataclasses import replace
from unittest import TestCase

from tests.unit.runtime.test_fast_phase_plans import synthetic
from tests.unit.runtime.test_fast_programs import (
    configuration, runtime, prepare_scheduled_step, predict_device_plan,
)
from astermind.engine.compute.fast_mode.gqa import _long_prompt
from astermind.engine.compute.fast_mode.fa3_stages import PanelSeries, _with_stage_solver
from src.kernel.predictors import flash_attn as fa


class PanelSeriesTests(TestCase):
    def test_native_task_order_matches_empty_splits_and_ties(self):
        from random import Random
        from astermind.engine.compute.fast_mode.native import schedule_ctas, _cta_queue
        from astermind.engine.compute.fast_mode.fa3_stages import _schedule
        if _cta_queue() is None:
            self.skipTest("optional Fast task queue not compiled")
        rng = Random(2342)
        for n, workers in ((1, 132), (131, 132), (256, 1), (1025, 115), (16384, 132)):
            costs = [rng.choice((0., 0., 1e-7, 1.5e-7, 9.2e-7)) for _ in range(n)]
            self.assertEqual(schedule_ctas(costs, workers), fa._fa3_list_schedule(costs, workers))
            prefix = [None if i % 3 else .3 for i in range(n)]
            self.assertEqual(_schedule(costs, workers, first_read_prefix_costs=prefix),
                             fa._fa3_list_schedule(costs, workers, first_read_prefix_costs=prefix))

    def test_decode_reuse_remains_bounded_and_cell_local(self):
        from types import SimpleNamespace
        from astermind.engine.compute.fast_mode.gqa import SplitService
        plain = SimpleNamespace(variant="decode")
        a = SplitService(plain, None, 1, {}, last=(23,), kv_tile=128)
        b = SplitService(plain, None, 1, {}, last=(224,), kv_tile=128)
        a.single_panels[128, 0] = a.last, (1.,), 128
        self.assertEqual(a.remaining(((1, 127, False),)), 0)
        self.assertLess(a.remaining(((1, 128, False),)), 0)
        self.assertEqual(a.remaining(((1, 4, False),)), 123)
        self.assertLess(a.remaining(((1, 23, True),)), 0)
        self.assertFalse(b.single_panels)
        a.last = (23, 61)
        self.assertEqual(a.remaining(((1, 23, False), (1, 61, False))), 0)
        self.assertLess(a.remaining(((1, 24, False), (1, 62, False))), 0)

    def test_small_tasks_require_the_same_solver_and_cold_operands(self):
        series = PanelSeries(Counter())
        calls = []
        def cost(n, rows, first, *, ready, nested):
            calls.append(n)
            return ready + n*first + rows + nested["mask"]
        series.original = cost
        nested = {"mask": 1}
        for ready in (1, 1, 2):
            self.assertEqual(series.cost(3, 10, 4, ready=ready, nested=nested), 23+ready)
        nested["mask"] = 2
        self.assertEqual(series.cost(3, 10, 4, ready=2, nested=nested), 26)
        series.original = lambda *a, **kw: 999
        self.assertEqual(series.cost(3, 10, 4, ready=2, nested=nested), 999)
        self.assertEqual(calls, [3, 3, 3])
        self.assertEqual(series.stats["gqa_short_task_hits"], 1)

    def test_private_solver_preserves_detail_and_cell_isolation(self):
        original = fa._fa3_gqa_observed_prediction
        first, second = PanelSeries(Counter()), PanelSeries(Counter())
        name = "_fa3_gqa_capacity_task_cost"
        self.assertIs(original, fa._fa3_gqa_observed_prediction)
        self.assertIs(original.__globals__[name], fa._fa3_gqa_capacity_task_cost)
        self.assertIs(first.predict.__globals__[name].__self__, first)
        self.assertIs(second.predict.__globals__[name].__self__, second)
        def unrelated(n):
            return n+1
        self.assertIs(_with_stage_solver(unrelated, first.cost), unrelated)

    def test_masked_tasks_and_fresh_operands(self):
        series = PanelSeries(Counter())
        calls = []
        def solve(n, rows, first, **kw):
            calls.append(n)
            return kw["ready"]+rows+n*first
        series.original = solve
        for n, rows, first, ready in [(16, 3, 2, 1), (71, 3, 2, 1), (64, 3, 2, 5),
                                      (32, 4, 2, 5), (19, 4, 3, 5)]:
            self.assertEqual(series.cost(n, rows, first, ready=ready), ready+rows+n*first)
        self.assertEqual(series.stats["gqa_stage_calibrations"], 4)
        self.assertEqual(series.stats["gqa_stage_projections"], 5)
        for n, mask in [(15, 1), (513, 0), (91, 3)]:
            series.cost(n, 3, 2, ready=1, causal_masked_panels=mask)
        self.assertEqual(calls[-3:], [15, 513, 91])
        series.original = lambda n, *args, **kw: n*n+1
        self.assertEqual(series.cost(128, 3, 2, ready=4), 128**2+1)
        self.assertEqual(series.cost(127, 3, 2, ready=4), 127**2+1)
        self.assertEqual(series.stats["gqa_stage_projections"], 5)


class PackedGQATests(TestCase):
    def test_a_long_decode_row_does_not_admit_a_short_prompt(self):
        tile = {"kv": 128}
        self.assertFalse(_long_prompt((1, 91), (16384, 347), tile))
        self.assertTrue(_long_prompt((1, 4094), (100, 8188), tile))

    def test_equal_prefix_and_query_do_not_scale_token_wise_vectors(self):
        cfg = replace(configuration("qwen3-30b-a3b", tp=2, pp=2, ep=True), max_requests=32)
        ex = runtime(cfg, True)
        p = ex.fast_plans.programs
        p.approximate_prefill = p.approximate_decode = True
        owners = {("main", i): 0 for i in range(4)}
        for i, k in enumerate((1024, 16384), 1):
            step, _ = synthetic(i, [(1024, k)])
            lengths = (1024+k,)
            self.assertIsNone(p.lookup(step))
            result = p.phase_plans.lookup(p, step, lengths, owners)
            if i == 1:
                self.assertIsNone(result)
                plan = prepare_scheduled_step(ex, step, lengths)
                predict_device_plan(plan, ex, owners, summary=True)
        self.assertEqual(p.stats["gqa_packed_rebinds"], 1)
        fresh = runtime(cfg, True)
        plan = prepare_scheduled_step(fresh, step, lengths)
        _, _, expected = predict_device_plan(plan, fresh, owners, summary=True)
        self.assertLess(abs(result.native["duration"]/expected["duration"]-1), .02)

    def test_rebind_uses_each_current_prefix_and_keeps_wire_live(self):
        for model, tp, pp in (("qwen3-4b", 1, 1), ("qwen3-30b-a3b", 2, 4)):
            with self.subTest(model=model):
                cfg = replace(configuration(model, tp=tp, pp=pp), max_requests=32,
                              expert_routing_seed=42 if pp > 1 else None)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                owners = {("main", i): i//tp for i in range(tp*pp)}
                p = fast.fast_plans.programs
                p.approximate_prefill = p.approximate_decode = True
                for n, prefix in enumerate((2046, 4092), 1):
                    step, _ = synthetic(n, [(0, 600), (0, 915), (2046, prefix)])
                    lengths = (40, 40, prefix+2046)
                    self.assertIsNone(p.lookup(step))
                    result = p.phase_plans.lookup(p, step, lengths, owners)
                    if n == 1:
                        self.assertIsNone(result)
                        plan = prepare_scheduled_step(fast, step, lengths)
                        _, _, initial = predict_device_plan(plan, fast, owners, summary=True)
                    else:
                        self.assertIsNotNone(result)
                self.assertEqual(p.stats["gqa_calibrations"], 1)
                self.assertEqual(p.stats["gqa_packed_rebinds"], 1)
                self.assertTrue(any(any(service.unique.values()) for service in
                                    fast.fast_plans.gqa_services.values() if service))
                actual = prepare_scheduled_step(detail, step, lengths)
                if pp == 1:
                    _, _, native = predict_device_plan(actual, detail, owners)
                    self.assertGreater(result.native["duration"], initial["duration"])
                    self.assertLess(abs(result.native["duration"]/native["duration"] - 1), .03)
                else:
                    from astermind.engine.compute.fast_mode.plans import _spans_satellites
                    expected = {c.call_id: c.kernel_spec.transfer for c in actual.calls
                                if c.kernel_spec.transfer and _spans_satellites(c, owners)}
                    self.assertTrue(expected)
                    self.assertEqual(expected, {k: c.transfer for k, c in result.calls.items()})

    def test_exact_mode_never_calibrates(self):
        fast = runtime(configuration("qwen3-4b", tp=1), True)
        step, _ = synthetic(1, [(0, 600), (2046, 2046)])
        p = fast.fast_plans.programs
        self.assertIsNone(p.lookup(step))
        plan = prepare_scheduled_step(fast, step, (40, 4092))
        predict_device_plan(plan, fast, {("main", 0): 0}, summary=True)
        self.assertFalse(fast.fast_plans.gqa_services)
