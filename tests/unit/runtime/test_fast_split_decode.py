"""Check live selection and split traffic against native sparse services."""
from dataclasses import replace
from unittest import TestCase

from tests.unit.runtime.test_fast_phase_plans import (
    configuration, runtime, synthetic, prepare_scheduled_step,
)
from astermind.engine.compute.fast_mode.kv_services import SparseSlot, SplitDecode
from src.kernel.kernel_spec import KernelKind


class SplitDecodeTests(TestCase):
    def test_vary_kv_across_split_boundaries_and_pipeline_layouts(self):
        for model, tp, pp in (("deepseek-v4-flash", 2, 2), ("deepseek-v4-pro", 1, 7)):
            with self.subTest(model=model):
                ex = runtime(replace(configuration(model, tp=tp, pp=pp),
                                     max_requests=32, expert_routing_seed=42), True)
                step, prompts = synthetic(1, [(0, 50), (0, 150)])
                plan = prepare_scheduled_step(ex, step, prompts)
                specs = {c.kernel_spec.shape["compress_ratio"]: c.kernel_spec for c in plan.calls
                         if c.kernel_spec.kind is KernelKind.SPARSE_ATTN}
                self.assertTrue({4, 128}.issubset(specs))
                for spec in specs.values():
                    slot = SparseSlot(spec, (0, 1), [])
                    for k in (50, 63, 64, 126, 127, 128, 255, 512, 1023, 1504, 1701):
                        inputs = ((1, k, False), (1, k+100, False))
                        native = SparseSlot(spec, (0, 1), [], checked=True)
                        # Exercise the new pricing path independently of
                        # the existing short-range duration approximation.
                        slot.last = ()
                        self.assertEqual(slot.price(ex, inputs), native.price(ex, inputs))
                        self.assertIsNotNone(slot.split)
                    self.assertIsNone(SplitDecode.build(
                        spec, ex.hardware_by_id[spec.hardware_id], ex.prediction_method, -1))
                self.assertGreater(ex.fast_plans.stats["split_traffic_hits"], 0)

    def test_logical_sparse_services_do_not_claim_split_storage(self):
        ex = runtime(replace(configuration("glm-5.3", tp=1, pp=7),
                             max_requests=32, expert_routing_seed=42), True)
        step, prompts = synthetic(1, [(0, 31), (0, 443)])
        plan = prepare_scheduled_step(ex, step, prompts)
        spec = next(c.kernel_spec for c in plan.calls if c.kernel_spec.kind is KernelKind.SPARSE_ATTN)
        slot = SparseSlot(spec, (0, 1), [])
        self.assertGreater(slot.price(ex, ((1, 31, False), (1, 443, False))), 0)
        self.assertIsNone(slot.split)
