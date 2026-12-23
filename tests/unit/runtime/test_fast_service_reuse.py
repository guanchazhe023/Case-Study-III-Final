"""The shared Cell policy must work without selecting a model or accelerator."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from tests.unit.runtime.test_fast_phase_plans import synthetic
from tests.unit.runtime.test_fast_programs import (
    configuration, runtime, prepare_scheduled_step, predict_device_plan,
)
from astermind.engine.compute.fast_mode.service_reuse import _stable_load
from astermind.engine.compute.fast_mode.decode_costs import mean_active_experts


class ServiceReuseTests(TestCase):
    def seed(self, execution, owners, index, rows):
        p = execution.fast_plans.programs
        p.approximate_decode = p.approximate_prefill = True
        step, lengths = synthetic(index, rows)
        self.assertIsNone(p.lookup(step))
        plan = prepare_scheduled_step(execution, step, lengths)
        predict_device_plan(plan, execution, owners, summary=True)
        return p

    def test_occupancy_guard_is_per_shard(self):
        model = SimpleNamespace(num_experts=128, num_experts_per_tok=8)
        self.assertIsNone(mean_active_experts(1, 128, 8, 64))
        self.assertAlmostEqual(mean_active_experts(1024, 128, 8, 64), 64)
        self.assertTrue(_stable_load(model, 1024, (((64,)*64, (64,)*64),)))
        self.assertFalse(_stable_load(model, 1024, (((100,)*64, (28,)*64),)))

    def test_sparse_decode_reuses_the_same_width_not_a_prior_routing_draw(self):
        for model, block in (("glm-5.3", 16), ("deepseek-v4-flash", 256),
                             ("kimi-k2.6", 16), ("kimi-k2.7-code", 16)):
            with self.subTest(model=model):
                cfg = replace(configuration(model, "nvidia_h200", tp=2), max_requests=32,
                              max_model_len=40960, max_batched_tokens=4096,
                              expert_routing_seed=42, kv_block_size_tokens=block)
                fast = runtime(cfg, True)
                p = self.seed(fast, {("main", i): 0 for i in range(2)}, 41, [(0, 1111), (0, 1177)])
                step, _ = synthetic(42, [(0, 1112), (0, 1178)])
                self.assertIsNotNone(p.lookup(step))
                self.assertGreater(p.repeat_limit(step, 256), 2)
                self.assertLess(p.repeat_limit(step, 256), 256)
                self.assertIsNotNone(p.lookup(synthetic(43, [(0, 1113), (0, 1179)])[0]))
                self.assertEqual(p.stats["decode_vector_hits"], 1)
                self.assertEqual(p.stats["decode_occupancy_binds"], 1)
                if model.startswith("kimi"):
                    self.assertGreater(p.stats["logical_context_rebinds"], 0)
                p.lookup(synthetic(44, [(0, 1114), (0, 1190)])[0])
                self.assertEqual(p.stats["decode_vector_hits"], 1)
                p.approximate_decode = False
                p.lookup(synthetic(45, [(0, 1115), (0, 1191)])[0])
                self.assertIsNone(p.decode_entry)

    def test_no_one_sample_prompt_across_launch_boundary(self):
        for hardware in ("nvidia_a800", "metax_c500"):
            with self.subTest(hardware=hardware):
                fast = runtime(configuration("qwen3-4b", hardware, tp=1), True)
                p = self.seed(fast, {("main", 0): 0}, 1, [(512, 0)])
                self.assertIsNone(p.lookup(synthetic(2, [(544, 0)])[0]))
                self.assertIsNone(p.lookup(synthetic(3, [(576, 0)])[0]))

    def test_width_interpolation_rebinds_pipeline_bytes(self):
        cfg = replace(configuration(tp=2, pp=2), max_requests=32)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", i): i//2 for i in range(4)}
        for width in (8, 10):
            p = self.seed(fast, owners, width, [(0, 300)]*width)
        step, lengths = synthetic(12, [(0, 300)]*9)
        actual = p.lookup(step)
        self.assertIsNotNone(actual)
        self.assertEqual(p.stats["service_width_hits"], 1)
        full = prepare_scheduled_step(detail, step, lengths)
        _, remote, _ = predict_device_plan(full, detail, owners)
        self.assertTrue(remote)
        self.assertEqual({c.call_id: c.kernel_spec.transfer for c in full.calls if c.call_id in remote},
                         {k: c.transfer for k, c in actual.calls.items()})
        self.assertEqual(p.stats["service_samples"], 2)
        p.approximate_decode = False
        self.assertIsNone(p.lookup(step))

    def test_prefill_uses_native_samples_only_and_keeps_transfer_slots(self):
        cfg = configuration("qwen3-4b", "nvidia_a800", tp=4)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", i): i // 2 for i in range(4)}
        for n in (529, 593):
            p = self.seed(fast, owners, n, [(n, 0)])
        current, lengths = synthetic(11, [(561, 0)])
        result = p.lookup(current)
        self.assertIsNotNone(result)
        self.assertEqual(p.stats["service_prefill_hits"], 1)
        self.assertEqual(p.stats["service_samples"], 2)
        plan = prepare_scheduled_step(detail, current, lengths)
        _, remote, _ = predict_device_plan(plan, detail, owners)
        self.assertTrue(remote)
        self.assertEqual({c.call_id: c.kernel_spec.transfer for c in plan.calls if c.call_id in remote},
                         {k: c.transfer for k, c in result.calls.items()})
        current.embedding_token_source = "vllm_explicit_request_token_ids"
        self.assertIsNone(p.lookup(current))

    def test_kv_interpolation_preserves_row_offsets(self):
        cfg = configuration(tp=2, pp=2)
        fast = runtime(cfg, True)
        owners = {("main", i): i//2 for i in range(4)}
        for n in (960, 1088):
            p = self.seed(fast, owners, n, [(0, n), (0, n+2)])
        self.assertIsNotNone(p.lookup(synthetic(3, [(0, 1024), (0, 1026)])[0]))
        self.assertEqual(p.stats["service_kv_hits"], 1)
        p.lookup(synthetic(4, [(0, 1024), (0, 1050)])[0])
        self.assertEqual(p.stats["service_kv_hits"], 1)

    def test_dynamic_shard_draw_never_folds(self):
        cfg = configuration("qwen3-30b-a3b", ep=True)
        fast = runtime(cfg, True)
        owners = {("main", i): 0 for i in (0, 1)}
        p = self.seed(fast, owners, 0, [(0, 513), (0, 512)])
        for n in range(1, 5):
            step, _ = synthetic(n, [(0, 513+n), (0, 512+n)])
            self.assertIsNotNone(p.lookup(step))
            self.assertEqual(p.repeat_limit(step, 64), 0)
        self.assertGreater(p.stats["service_shard_rebinds"], 0)
        self.assertEqual(p.stats["service_mean_load_hits"], 0)
