"""Grouped schedulers and explicit schedulers must use the same Fast inputs."""
from dataclasses import replace
from unittest import TestCase
from types import SimpleNamespace

from tests.unit.runtime.test_fast_programs import (
    batch, configuration, prepare_scheduled_step, runtime,
)
from src.serving.backend.vllm import VLLMSchedulerConfig
from src.serving.schedule.schedule_step import BackendStep


def grouped(i, rows):
    original = batch(i, rows).schedule
    schedule = replace(original, attention_kv_layout="mla", requests=tuple(
        replace(r, raw_model_output_tokens=1) for r in original.requests))
    return BackendStep(schedule, generated_tokens={r.request_id: 1 for r in schedule.requests})


class LengthOnlyInputs(TestCase):
    def test_grouped_sources_match_native_embedding_fallback(self):
        for model, tp, pp, block in (("deepseek-v4-flash", 1, 2, 256), ("deepseek-v3-l32", 2, 2, 16)):
            cfg = replace(configuration(model, tp=tp, pp=pp), expert_routing_seed=42, kv_block_size_tokens=block)
            ex = runtime(cfg, True)
            progs = ex.fast_plans.programs
            for i, rows in enumerate(([(89, 0)], [(0, 768)], [(0, 256), (92, 0)])):
                with self.subTest(model=model, rows=rows):
                    step = grouped(i+1, rows)
                    progs.approximate_decode = progs.approximate_prefill = False
                    self.assertIs(progs.prediction_inputs(step), step)
                    progs.approximate_decode = progs.approximate_prefill = True
                    view = progs.prediction_inputs(step)
                    self.assertIsNone(step.embedding_token_ids)
                    self.assertIsNone(step.embedding_token_source)
                    self.assertIs(step.schedule, view.schedule)
                    self.assertEqual(view.embedding_token_ids, (VLLMSchedulerConfig.dummy_token_id,) * step.schedule.token_count)
                    self.assertEqual(view.embedding_token_source, "vllm_length_only_simulation")
                    prompt = tuple(q or 40 for q, _ in rows)
                    raw = prepare_scheduled_step(ex, step, prompt)
                    normalized = prepare_scheduled_step(ex, view, prompt)
                    self.assertEqual(len(raw.calls), len(normalized.calls))
                    for a, b in zip(raw.calls, normalized.calls):
                        self.assertEqual(a.kernel_spec, b.kernel_spec)
                        self.assertEqual(a.call_id, b.call_id)

    def test_no_inference_for_explicit_or_non_mla_inputs(self):
        step = grouped(1, [(0, 52)])
        explicit = replace(step, embedding_token_source="vllm_explicit_request_token_ids",
                           embedding_token_ids=(71,))
        gqa = runtime(configuration("qwen3-4b"), True).fast_plans.programs
        gqa.approximate_decode = True
        self.assertIs(gqa.prediction_inputs(step), step)
        cfg = replace(configuration("deepseek-v3-l32", tp=2, pp=2), expert_routing_seed=42)
        progs = runtime(cfg, True).fast_plans.programs
        progs.approximate_decode = True
        self.assertIs(progs.prediction_inputs(explicit), explicit)
        unspecified = replace(step, schedule=replace(step.schedule, attention_kv_layout=None))
        self.assertIs(progs.prediction_inputs(unspecified), unspecified)
        untyped = SimpleNamespace(embedding_token_ids=None)
        self.assertIs(progs.prediction_inputs(untyped), untyped)
