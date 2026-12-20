"""Operator graph calibration and replay against the unmodified Detail path."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from tests.unit.runtime.test_fast_compiled import (
    ROOT, MidlayerCellConfig, ScheduledRequest, ScheduleStep,
    create_midlayer_runtime, prepare_scheduled_step, predict_device_plan,
)
from astermind.engine.compute.fast_mode.programs import OperatorGraph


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
    def test_each_call_changes_critical_path(self):
        graph = OperatorGraph(((0, -1, -1, (), 0, 0), (1, -1, -1, (), 0, 1),
                               (2, 0, 1, (), 0, 2), (0, 2, -1, (), 1, 3)), frozenset(), ())
        self.assertEqual(graph.solve((2., 5., 1.)), 8.)
        self.assertEqual(graph.solve((7., 5., 1.)), 15.)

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
                    self.assertTrue(reused)
                    self.assertLess(abs(actual / expected - 1), .10)
            target.model_source_inputs = object()
            self.assertIsNone(accelerated.fast_plans.programs.lookup(target))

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
