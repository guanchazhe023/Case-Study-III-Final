"""Fast uses the standard hardware and native attention contract."""
from dataclasses import replace
from unittest import TestCase

from tests.unit.runtime.test_fast_programs import configuration, runtime, batch, evaluate
from src.kernel.hardware_spec import HWSpec


class NativeKernelTests(TestCase):
    def test_no_device_override_or_shape_projection(self):
        for model, hw, tp, pp in (
            ("deepseek-v3-l32", "nvidia_h200", 2, 2),
            ("qwen3-4b", "nvidia_a800", 2, 1),
        ):
            with self.subTest(model=model, hw=hw):
                cfg = configuration(model, hw, tp=tp, pp=pp)
                if model.startswith("deepseek"):
                    cfg = replace(cfg, expert_routing_seed=42)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                self.assertIs(type(fast.hardware_by_id[hw]), HWSpec)
                owners = {("main", i): 0 for i in range(tp*pp)}
                for n, row in enumerate(((16, 0), (17, 0), (0, 512), (0, 513))):
                    step = batch(n, [row])
                    expected, _ = evaluate(detail, step, owners)
                    actual, reused = evaluate(fast, step, owners, fast=True)
                    self.assertFalse(reused)
                    self.assertAlmostEqual(actual, expected, places=12)
                self.assertEqual(fast.fast_plans.stats["program_misses"], 4)
