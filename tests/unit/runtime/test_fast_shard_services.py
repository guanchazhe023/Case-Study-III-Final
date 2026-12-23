"""Keep draw identity, ownership and device semantics across expert rebinds."""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from tests.unit.runtime.test_fast_phase_plans import configuration, runtime, synthetic, prepare_scheduled_step
from astermind.engine.compute.fast_mode.programs import ExpertServices
from src.kernel.kernel_spec import KernelKind


class ShardServices(TestCase):
    def test_routed_companions_follow_each_rank_after_context_rebind(self):
        from astermind.engine.compute.cell_compute import DetailCompute, TimedPlan
        from tests.unit.runtime.test_fast_programs import predict_device_plan

        for hw, pp, vectors in (("ascend_910b", 1, True), ("ascend_910b", 2, True),
                                ("metax_c500", 2, False)):
            with self.subTest(hw=hw, pp=pp):
                cfg = replace(configuration("qwen3-30b-a3b", hw, tp=2, pp=pp, ep=True),
                              max_requests=32)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                programs = fast.fast_plans.programs
                programs.approximate_decode = programs.approximate_prefill = True
                cell = DetailCompute.__new__(DetailCompute)
                cell.execution = fast
                cell.network = NS(request_mode=True)
                cell.owners = {("main", i): 0 for i in range(2*pp)}
                errors = []
                for n, k in enumerate((57, 412, 5760, 111, 80, 265, 11150, 593), 1):
                    step, lengths = synthetic(n, [(0, k), (0, 2*k+173)])
                    cell.requests = {r.request_id: NS(input_tokens=40)
                                     for r in step.schedule.requests}
                    result = cell.predict(step)
                    if isinstance(result, TimedPlan):
                        native = result.native
                    else:
                        _, _, native = predict_device_plan(result, fast, cell.owners, summary=True)
                    plan = prepare_scheduled_step(detail, step, lengths)
                    _, _, expected = predict_device_plan(plan, detail, cell.owners)
                    errors.append(abs(native["duration"]/expected["duration"]-1))
                self.assertGreater(programs.stats["attention_shard_rebinds"], 0)
                self.assertEqual(programs.stats["routed_vector_predictions"] > 0, vectors)
                self.assertEqual(programs.stats["routed_vector_hits"] > 0, vectors)
                self.assertLessEqual(max(errors), .05)
                self.assertLessEqual(sum(errors)/len(errors), .02)

    def test_checked_tiling_class_revalidates_and_does_not_seed_exact_cache(self):
        # Real native W1/W2 launches. Each histogram has six active experts
        # and eight rows in rank 0, but its ordered expert axis is distinct.
        for hw in ("metax_c500", "nvidia_a800"):
            with self.subTest(hw=hw):
                ex = runtime(configuration("qwen3-30b-a3b", hw, tp=2, pp=1, ep=True), True)
                step, prompts = synthetic(1, [(0, 85), (0, 388)])
                plan = prepare_scheduled_step(ex, step, prompts)
                spec = next(c.kernel_spec for c in plan.calls
                            if c.kernel_spec.kind is KernelKind.FUSED_MOE
                            and c.kernel_spec.variant == "w1" and c.kernel_spec.attributes["expert_rank"] == 0)
                k, n = spec.shape["topk"], spec.shape["experts"]
                width = n // 2
                def draw(offset):
                    local = (1,)*offset + (2, 2) + (1,)*(k-4-offset)
                    return local + (0,)*(width-k+2) + (1,)*k + (0,)*(width-k)
                services = ExpertServices()
                def price(draw, approx=True):
                    return services.price_projection(spec, draw, ex, False, approximate=approx)
                a, b, c, d = (draw(i) for i in range(4))
                first = price(a)
                price(a)
                self.assertFalse(ex.fast_plans.stats["projection_classes_checked"])
                price(b)
                self.assertEqual(ex.fast_plans.stats["projection_classes_checked"], 1)
                for _ in range(32):
                    self.assertEqual(price(c), first)
                self.assertEqual(len(services.projection_samples), 2)
                with patch("src.serving.kernel_lowering.kernel_predict._predict_with_memory",
                           return_value=NS(t_total_s=first*2)) as native:
                    self.assertEqual(price(c), first*2)
                    self.assertEqual(price(d), first*2)
                    self.assertEqual(native.call_count, 2)
                self.assertEqual(ex.fast_plans.stats["projection_classes_rejected"], 1)
                self.assertEqual(price(d, False), first*2)
                self.assertEqual(ex.fast_plans.stats["projection_class_hits"], 32)

    def test_immutable_draw_cannot_mask_a_domain_change(self):
        services = ExpertServices()
        draw = (0, 2, 1, 1)
        self.assertTrue(services._valid_draw(draw, 2, 2, 4))
        self.assertFalse(services._valid_draw(draw, 1, 4, 4))
        self.assertFalse(services._valid_draw(draw, 2, 2, 5))
        self.assertFalse(services._valid_draw(list(draw), 2, 2, 4))
        self.assertFalse(services._valid_draw((True, 1, 1, 1), 2, 2, 4))

    def test_physical_experts_follow_the_actual_per_rank_draw(self):
        from src.serving.kernel_lowering.kernel_predict import _predict_with_memory
        from astermind.engine.clock import ticks
        from astermind.engine.compute.cell_compute import DetailCompute, TimedPlan
        from tests.unit.runtime.test_fast_programs import evaluate, predict_device_plan

        for hardware, tp, pp in (("nvidia_a800", 2, 1), ("metax_c500", 2, 2)):
            with self.subTest(hardware=hardware, pp=pp):
                cfg = replace(configuration("qwen3-30b-a3b", hardware, tp=tp, pp=pp, ep=True),
                              max_requests=32)
                ex, detail = runtime(cfg, True), runtime(cfg, False)
                p = ex.fast_plans.programs
                p.approximate_decode = True
                cell = DetailCompute.__new__(DetailCompute)
                cell.execution = ex
                cell.network = NS(request_mode=True)
                cell.owners = {("main", i): 0 for i in range(tp * pp)}
                steps = [synthetic(i, [(0, 512 + i)]) for i in range(1, 7)]
                seed, lengths = steps[0]
                plan = prepare_scheduled_step(detail, seed, lengths)
                projections = {c.kernel_spec.variant: c.kernel_spec for c in plan.calls
                               if c.kernel_spec.kind is KernelKind.FUSED_MOE
                               and c.kernel_spec.attributes["expert_rank"] == 0}
                self.assertEqual(set(projections), {"w1", "w2"})
                for spec in projections.values():
                    draw = spec.attributes["tokens_per_expert"]
                    native = _predict_with_memory(spec, ex.hardware_by_id[hardware],
                                                  ex.prediction_method, None).t_total_s
                    self.assertEqual(p.experts.price_projection(spec, draw, ex, False), native)
                    self.assertEqual(p.experts.price_projection(spec, draw, ex, True), ticks(native))
                    with self.assertRaises(ValueError):
                        p.experts.price_projection(spec, (0,) * len(draw), ex, False)
                    with patch("src.kernel.launch_config.select_launch_config.select_launch_config",
                               return_value=object()), self.assertRaises(ValueError):
                        p.experts.price_projection(replace(spec), draw, ex, False)
                errors = []
                for step, _ in steps:
                    cell.requests = {r.request_id: NS(input_tokens=40) for r in step.schedule.requests}
                    plan = cell.predict(step)
                    if isinstance(plan, TimedPlan):
                        report = plan.native
                    else:
                        _, _, report = predict_device_plan(plan, ex, cell.owners, summary=True)
                    expected, _ = evaluate(detail, step, cell.owners)
                    errors.append(abs(report["duration"] / expected - 1))
                self.assertGreater(p.stats["attention_shard_rebinds"], 0)
                self.assertGreater(p.stats["projection_service_hits"], 0)
                self.assertLessEqual(max(errors), .05)
                self.assertLessEqual(sum(errors) / len(errors), .02)

    def test_relabel_two_real_rank_shards(self):
        for model in ("deepseek-v3-l32", "qwen3-30b-a3b"):
            with self.subTest(model=model):
                cfg = replace(configuration(model, tp=2, pp=2, ep=True), max_requests=32)
                ex = runtime(cfg, True)
                self.addCleanup(ex.fast_plans.programs.experts.shard_samples.clear)
                step, lengths = synthetic(10, [(0, 597)])
                plan = prepare_scheduled_step(ex, step, lengths)
                spec = next(c.kernel_spec for c in plan.calls
                            if c.kernel_spec.kind is KernelKind.FUSED_MOE
                            and c.kernel_spec.variant == "routed_experts"
                            and c.kernel_spec.attributes.get("expert_rank") == 0)
                n, k = spec.shape["experts"], spec.shape["topk"]
                def draw(offset):
                    return (0,) * offset + (1,) * k + (0,) * (n - k - offset)
                services = ex.fast_plans.programs.experts
                for remote in (False, True):
                    for i in range(4):
                        counts = draw(i)
                        expected = services._price(spec, counts, ex, remote)
                        self.assertEqual(services.price_shard(spec, counts, ex, remote), expected)
                    # Moving an expert over the rank boundary must reprice.
                    other = draw(n // 2 - k + 1)
                    self.assertEqual(services.price_shard(spec, other, ex, remote),
                                     services._price(spec, other, ex, remote))
                self.assertEqual(ex.fast_plans.stats["shard_class_hits"], 4)
                self.assertEqual(ex.fast_plans.stats["shard_classes_checked"], 2)
                self.assertEqual(len(services.shard_samples), 4)

    def test_unequal_witness_disables_class(self):
        ex = NS(hardware_by_id={"test": object()}, prediction_method="midlayer", fast_plans=NS(stats=Counter()))
        spec = NS(hardware_id="test", shape={"tokens": 1, "topk": 1},
                  attributes={"owned_experts": (0, 1), "tokens_per_expert": (1, 0, 0, 0),
                              "mathematical_program": "test"},
                  anonymous_l2_dirty_bytes=0, launch=None,
                  l2_execution_context=NS(same_program_operand_replays=0))
        s = ExpertServices()
        a, b = (1, 0, 0, 0), (0, 1, 0, 0)
        with patch.object(s, "_price", side_effect=[1., 2., 3., 4., 5.]) as native:
            values = [s.price_shard(spec, counts, ex, False) for counts in (a, b, a, b)]
            self.assertEqual(values, [1., 2., 3., 4.])
            self.assertEqual(ex.fast_plans.stats["shard_classes_rejected"], 1)
            spec.launch = object()
            self.assertEqual(s.price_shard(spec, a, ex, False), 5.)
            self.assertEqual(native.call_count, 5)
