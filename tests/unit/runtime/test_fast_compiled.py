"""Fast templates must preserve all native times and release live ISL calls."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from astermind.common.bootstrap import activate

ROOT = activate()
from astermind.engine.compute.cell_compute import predict_device_plan
from astermind.engine.compute.runtime import (
    MidlayerCellConfig, create_midlayer_runtime, prepare_scheduled_step,
)
from src.serving.kernel_lowering.execution_timeline import (
    _logical_schedule, _plan_schedule_inputs, call_reserved_resource_ids,
)
from src.serving.schedule.schedule_step import ScheduleStep, ScheduledRequest


def make_step(key, phase, length):
    req = ScheduledRequest("r", phase, length if phase == "prefill" else 0,
                           int(phase == "decode"), computed_tokens=length if phase == "decode" else 0)
    schedule = ScheduleStep(key, "main", (req,))
    return SimpleNamespace(schedule=schedule, embedding_token_ids=(42,) * schedule.token_count,
                           model_source_inputs=None, kv_cache_events=())


class CompiledFastTests(TestCase):
    def test_fast_and_detail_native_plans(self):
        for pp, ep in ((1, False), (2, False), (1, True)):
            model = "qwen3-30b-a3b" if ep else "qwen3-8b"
            cfg = MidlayerCellConfig(
                ROOT, model_file=f"configs/model/{model}.json",
                hardware_file="configs/hardware/nvidia_h200.yaml", hardware_id="nvidia_h200",
                tensor_parallel_size=2, pipeline_parallel_size=pp,
                enable_expert_parallel=ep, expert_routing_seed=42 if ep else None,
                scheduler_adapter="vllm_0_30", enable_chunked_prefill=True)
            _, detail, _ = create_midlayer_runtime(cfg, with_scheduler=False)
            _, fast, _ = create_midlayer_runtime(replace(cfg, compute_mode="fast_mode"), with_scheduler=False)
            self.assertFalse(hasattr(detail, "fast_plans"))
            local = {("main", r): "A" for r in range(2 * pp)}
            for ordinal, (phase, length) in enumerate((("prefill", 8), ("decode", 8), ("decode", 9))):
                with self.subTest(pp=pp, ep=ep, phase=phase, length=length):
                    step = make_step(f"run:{ordinal}", phase, length)
                    reference = prepare_scheduled_step(detail, step, (8,))
                    plan = prepare_scheduled_step(fast, step, (8,))
                    expected, _, timeline = predict_device_plan(reference, detail, local)
                    actual, external, result = predict_device_plan(plan, fast, local)
                    self.assertFalse(external)
                    self.assertEqual(result, timeline)
                    self.assertEqual(expected.keys(), actual.keys())
                    for key, prediction in actual.items():
                        self.assertEqual(prediction.t_total_s, expected[key].t_total_s, key)
                        self.assertEqual(prediction.t_per_resource, expected[key].t_per_resource, key)
                        self.assertEqual(prediction.t_per_group, expected[key].t_per_group, key)
                    if ordinal == 2:
                        self.assertGreater(fast.fast_plans.stats["plan_hits"], 0)
                        split = {key: key[1] // pp for key in local}
                        state = {}
                        mixed, remote, empty = predict_device_plan(
                            plan, fast, split, summary=True, batch_state=state)
                        inputs = _plan_schedule_inputs(reference)
                        last = {}
                        for native, compiled in zip(_logical_schedule(reference, *inputs),
                                                    state["fast_schedule"], strict=True):
                            item, deps, position, _ = native
                            parents = set(deps)
                            for resource in call_reserved_resource_ids(inputs[1][item[0]]):
                                if resource in last:
                                    parents.add(last[resource])
                                last[resource] = item
                            self.assertEqual((item, parents, position),
                                             (compiled[0], set(compiled[1]), compiled[2]))
                        baseline, live, _ = predict_device_plan(reference, detail, split)
                        self.assertFalse(empty)
                        self.assertTrue(remote)
                        self.assertEqual(live, remote)
                        for key in mixed:
                            if key in live:
                                self.assertEqual(mixed[key], baseline[key])
                            else:
                                self.assertEqual(mixed[key].t_total_s, baseline[key].t_total_s)
                        _, _, compact = predict_device_plan(plan, fast, local, summary=True)
                        self.assertEqual(compact, dict(duration=timeline["duration"], offsets={}))
            self.assertGreater(fast.fast_plans.stats["grouped_calls"], 0)
            self.assertGreater(fast.fast_plans.stats["spec_hits"], 0)
            self.assertGreater(fast.fast_plans.stats["call_hits"], 0)
