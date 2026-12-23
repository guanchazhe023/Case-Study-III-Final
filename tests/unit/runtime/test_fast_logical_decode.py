"""Real KV shapes and live draws for unbound single-query programs."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import TestCase

from tests.unit.runtime.test_fast_phase_plans import (
    configuration, predict_device_plan, prepare_scheduled_step, runtime, synthetic,
)
from astermind.engine.compute.cell_compute import DetailCompute, TimedPlan
from astermind.engine.compute.fast_mode.decode_costs import DecodeGQA
from src.kernel.kernel_spec import KernelKind
from src.serving.kernel_lowering.kernel_predict import _predict_with_memory


class LogicalDecodeTests(TestCase):
    def test_mixed_attention_copy_resizes_after_large_prompt(self):
        for model, hw in (("qwen3-32b", "ascend_910b"), ("qwen3-4b", "ascend_910b"),
                          ("qwen3-32b", "nvidia_a800")):
            with self.subTest(model=model, hw=hw):
                cfg = replace(configuration(model, hw, tp=1, pp=2), max_requests=32)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                programs = fast.fast_plans.programs
                programs.approximate_decode = programs.approximate_prefill = True
                cell = DetailCompute.__new__(DetailCompute)
                cell.network = NS(request_mode=True)
                cell.execution = fast
                cell.owners = {("main", i): 0 for i in range(2)}
                for i, (lengths, context, q) in enumerate((
                        ((39, 10, 9946), (163, 52), 4094),
                        ((39, 10, 9946, 309), (170, 59, 9950), 309),
                        ((39, 10, 9946, 309, 33), (239, 128, 10019, 377), 33))):
                    step, _ = synthetic(i + 1, [(0, n) for n in context] + [(q, 0)])
                    rows = step.schedule.requests
                    step.generated_tokens[rows[-1].request_id] = int(lengths[-1] == q)
                    cell.requests = {r.request_id: NS(input_tokens=n) for r, n in zip(rows, lengths)}
                    result = cell.predict(step)
                    if isinstance(result, TimedPlan):
                        actual = result.native
                    else:
                        _, _, actual = predict_device_plan(result, fast, cell.owners, summary=True)
                    full = prepare_scheduled_step(detail, step, lengths)
                    _, _, reference = predict_device_plan(full, detail, cell.owners)
                    self.assertAlmostEqual(actual["duration"], reference["duration"], places=10)
                self.assertGreater(programs.stats["query_mixed_hits"], 0)

    def test_unbound_gqa_formula_matches_memory_bound_services(self):
        for hw in ("nvidia_a800", "metax_c500", "ascend_910b"):
            with self.subTest(hw=hw):
                ex = runtime(configuration("qwen3-32b", hw, tp=2, pp=2), False)
                formula = None
                for i, lengths in enumerate(((81, 216), (114, 249), (1591, 1726), (6711, 6846))):
                    step, prompts = synthetic(i + 1, [(0, n - 1) for n in lengths])
                    plan = prepare_scheduled_step(ex, step, prompts)
                    call = next(c for c in plan.calls if c.kernel_spec.kind is KernelKind.FLASH_ATTN)
                    spec = call.kernel_spec
                    device = ex.hardware_by_id[hw]
                    self.assertIsNotNone(call.memory_bindings)
                    cost = _predict_with_memory(spec, device, ex.prediction_method,
                                                call.memory_bindings).t_total_s
                    if formula is None:
                        formula = DecodeGQA.build(spec, device, lengths, cost)
                        self.assertIsNotNone(formula)
                        self.assertIsNone(DecodeGQA.build(spec, device, lengths, 2 * cost))
                    self.assertEqual(formula.seconds(lengths), cost)

    def test_context_changes_alongside_expert_draws(self):
        for model, hw in (("deepseek-v3-l32", "nvidia_h200"), ("qwen3-30b-a3b", "metax_c500")):
            with self.subTest(model=model, hw=hw):
                cfg = replace(configuration(model, hw, tp=2, pp=2, ep=True), max_requests=32)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                programs = fast.fast_plans.programs
                programs.approximate_decode = True
                cell = DetailCompute.__new__(DetailCompute)
                cell.network = NS(request_mode=True)
                cell.execution = fast
                cell.owners = {("main", i): 0 for i in range(4)}
                draws = set()
                for i, kv in enumerate((57, 412, 5760, 111)):
                    step, prompts = synthetic(i + 1, [(0, kv), (0, kv * 2 + 173)])
                    cell.requests = {r.request_id: NS(input_tokens=40) for r in step.schedule.requests}
                    plan = cell.predict(step)
                    if isinstance(plan, TimedPlan):
                        report = plan.native
                    else:
                        _, _, report = predict_device_plan(plan, fast, cell.owners, summary=True)
                    draws.add(tuple(programs.current_counts))
                    original = prepare_scheduled_step(detail, step, prompts)
                    _, _, ref = predict_device_plan(original, detail, cell.owners)
                    self.assertAlmostEqual(report["duration"], ref["duration"], places=11)
                self.assertGreater(len(draws), 1)
                self.assertGreater(programs.stats["routed_context_hits"], 0)
                self.assertEqual(programs.stats["program_misses"], 1)
                self.assertEqual(programs.repeat_limit(step, 12), 0)

    def test_exact_mode_does_not_prime_gqa(self):
        cfg = configuration("qwen3-8b", "nvidia_a800", tp=1, pp=2)
        fast = runtime(cfg, True)
        programs = fast.fast_plans.programs
        programs.approximate_decode = False
        step, prompts = synthetic(1, [(0, 90)])
        self.assertIsNone(programs.lookup(step))
        plan = prepare_scheduled_step(fast, step, prompts)
        predict_device_plan(plan, fast, {("main", 0): 0, ("main", 1): 0}, summary=True)
        self.assertFalse(programs.contexts.profiles)
        self.assertEqual(programs.stats["gqa_formula_calls"], 0)
