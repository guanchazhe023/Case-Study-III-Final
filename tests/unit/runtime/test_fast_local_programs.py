"""Local reuse must leave device placement and the network live."""
from dataclasses import replace
from unittest import TestCase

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
