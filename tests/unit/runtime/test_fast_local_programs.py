"""Local reuse must leave device placement and the network live."""
from dataclasses import replace
from unittest import TestCase

from astermind.builder.config.communication import CommPolicy
from tests.unit.runtime.test_fast_programs import (
    batch, configuration, runtime, prepare_scheduled_step, predict_device_plan,
)


def step(index, lengths):
    result = batch(index, lengths)
    result.embedding_token_source = "vllm_length_only_simulation"
    result.generated_tokens = {r.request_id: 1 for r in result.schedule.requests}
    return result


class LocalProgramTests(TestCase):
    def test_mla_resumed_and_fresh_rows_keep_empty_context(self):
        from src.serving.workload.traced_deepseek_v3 import allow_empty_prefill_context

        cfg = replace(configuration("deepseek-v3", tp=8), expert_routing_seed=42)
        fast = runtime(cfg, True)
        p = fast.fast_plans.programs
        p.approximate_prefill = True
        current = step(8, [(0, 61), (52, 4096), (31, 0)])
        lengths = (60, 4148, 31)
        self.assertIsNone(p.lookup(current))
        native = prepare_scheduled_step(fast, current, lengths)
        self.assertFalse(allow_empty_prefill_context.get())
        self.assertEqual(len({c.call_id for c in native.calls}), len(native.calls))
        self.assertTrue(any(tuple(c.kernel_spec.attributes.get("kv_lens", ())) == (4096, 0)
                            for c in native.calls))
        owners = {("main", i): i//2 for i in range(8)}
        _, remote, _ = predict_device_plan(native, fast, owners, summary=True)
        self.assertTrue(remote)
        self.assertEqual(p.stats["mixed_context_prefill_steps"], 1)
        self.assertEqual(current.schedule.requests[-1].computed_tokens, 0)
        self.assertEqual(current.schedule.token_count, 84)
        with self.assertRaisesRegex(NotImplementedError, "every prefill request"):
            prepare_scheduled_step(runtime(cfg, False), current, lengths)

    def test_mixed_mla_updates_decode_lengths_and_live_wire_width(self):
        from astermind.engine.clock import ticks
        from src.kernel.kernel_spec import KernelKind

        cfg = replace(configuration("deepseek-v3", tp=8), expert_routing_seed=42)
        fast, detail = runtime(cfg, True), runtime(cfg, False)
        owners = {("main", i): i//2 for i in range(8)}
        p = fast.fast_plans.programs
        p.prompts.policy = CommPolicy()
        p.approximate_prefill = True
        initial = step(10, [(0, 309), (0, 88), (39, 0)])
        self.assertIsNone(p.lookup(initial))
        predict_device_plan(prepare_scheduled_step(fast, initial, (308, 87, 39)),
                            fast, owners, summary=True)
        self.assertIsNone(p.lookup(step(11, [(0, 412), (31, 0), (29, 0)])))
        current = step(12, [(0, 1025), (0, 361), (31, 0), (29, 0)])
        plan = p.lookup(current)
        self.assertIsNotNone(plan)
        native = prepare_scheduled_step(detail, current, (1024, 360, 31, 29))
        prices, remote, _ = predict_device_plan(native, detail, owners)
        self.assertEqual(set(plan.calls), remote)
        seen = 0
        for i, call in enumerate(native.topological_order()):
            spec = call.kernel_spec
            if call.call_id in remote:
                self.assertEqual(plan.calls[call.call_id].transfer, spec.transfer)
            if spec.kind is KernelKind.FLASH_ATTN and spec.variant == "mla_decode":
                self.assertEqual(plan.logical.services[i], ticks(prices[call.call_id].t_total_s))
                seen += 1
        self.assertGreater(seen, 0)
        self.assertEqual(p.stats["local_program_reuses"], 1)

    def test_mixed_prefill_is_private_and_preserves_transfer_bytes(self):
        cfg = replace(configuration("deepseek-v3", tp=8), expert_routing_seed=42)
        source, target, detail = runtime(cfg, True), runtime(cfg, True), runtime(cfg, False)
        policy = CommPolicy()
        owners = {("main", i): i//2 for i in range(8)}
        a, b = source.fast_plans.programs, target.fast_plans.programs
        a.prompts.policy = b.prompts.policy = policy
        a.approximate_prefill = b.approximate_prefill = True
        initial = step(1, [(0, 40), (31, 0), (22, 0)])
        self.assertIsNone(a.lookup(initial))
        predict_device_plan(prepare_scheduled_step(source, initial, (39,31,22)), source, owners, summary=True)
        self.assertIsNone(b.lookup(step(2, [(0, 69), (53, 0), (39, 0)])))
        self.assertFalse(b.prompts.samples)
        explicit = step(2, [(0, 69), (53, 0), (39, 0)])
        explicit.embedding_token_source = "vllm_explicit_request_token_ids"
        self.assertIsNone(a.lookup(explicit))
        self.assertIsNone(a.lookup(step(2, [(0, 41), (500, 0), (600, 0)])))
        self.assertIsNone(a.lookup(step(3, [(0, 41), (0, 43), (31, 0)])))
        current = step(4, [(0, 69), (53, 0), (39, 0)])
        a.prompts.policy = policy.model_copy(update={"runtime_protocol": "payload_only"})
        self.assertIsNone(a.lookup(current))
        a.prompts.policy = policy
        plan = a.lookup(current)
        self.assertIsNotNone(plan)
        native = prepare_scheduled_step(detail, current, (68,53,39))
        expected = {c.call_id: c.kernel_spec.transfer for c in native.calls if c.kernel_spec.transfer}
        self.assertTrue(expected)
        self.assertEqual(expected, {name: c.transfer for name, c in plan.calls.items()})
        self.assertEqual(a.stats["local_program_reuses"], 1)
        self.assertFalse(b.stats["local_program_reuses"])
