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
    def test_coordinated_plan_resamples_experts_and_rolls_back_rejected_source(self):
        from unittest.mock import patch
        from tests.unit.runtime.test_fast_programs import batch, configuration, runtime
        from astermind.engine.compute.cell_compute import TimedPlan
        from astermind.engine.compute.fast_mode.coordinated import CoordinatedPlans
        from astermind.engine.compute.fast_mode.phase_plans import PhasePlan

        for hw, pp in (("nvidia_h200", 1), ("nvidia_a800", 2)):
            with self.subTest(hw=hw, pp=pp):
                cfg = replace(configuration("qwen3-30b-a3b", hw, tp=1, pp=pp, ep=True),
                              data_parallel_size=2, max_requests=64)
                fast, ref = runtime(cfg, True), runtime(cfg, False)
                owners = {("main", i): "local" for i in range(2*pp)}
                plans = fast.fast_plans
                plans.sample_full_plan = True
                program = plans.coordinated = CoordinatedPlans(fast, owners)
                for i, kv in enumerate((1023, 1024, 1055, 1178)):
                    step = batch(i, [(0, kv), (0, kv+70)])
                    step.schedule = replace(step.schedule, requests=tuple(
                        replace(r, data_parallel_rank=j) for j, r in enumerate(step.schedule.requests)))
                    detail = prepare_scheduled_step(ref, step, (40, 40))
                    _, _, native = predict_device_plan(detail, ref, owners)
                    if i == 2:
                        # Reject *after* the source has already seen this ID.
                        with patch.object(PhasePlan, "bind", return_value=None) as reject:
                            plan = program.prepare(step, (40, 40))
                            reject.assert_called_once()
                    else:
                        plan = program.prepare(step, (40, 40))
                    self.assertEqual(isinstance(plan, TimedPlan), i == 1)
                    result = (plan.native if isinstance(plan, TimedPlan)
                              else predict_device_plan(plan, fast, owners, summary=True)[2])
                    self.assertEqual(result["duration"], native["duration"])
                self.assertEqual(plans.stats["coordinated_hits"], 1)
                self.assertEqual(plans.stats["coordinated_fallbacks"], 1)
                self.assertGreater(plans.stats["coordinated_logical_calls"],
                                   plans.stats["coordinated_source_calls"])

    def test_complete_rank_plan_keeps_experts_and_dependency_offsets(self):
        from tests.unit.runtime.test_fast_programs import batch, configuration, runtime

        # Both schedulers contribute. The second step moves one request to
        # a different replica. Reusing the first routing outcome is invalid.
        for hardware, pp in (("nvidia_h200", 1), ("nvidia_a800", 2)):
            with self.subTest(hardware=hardware, pp=pp):
                cfg = replace(configuration("qwen3-30b-a3b", hardware, tp=1, pp=pp, ep=True),
                              data_parallel_size=2, max_requests=64)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                local = {("main", r): "A" for r in range(2 * pp)}
                self.assertFalse(fast.fast_plans.sample_full_plan)
                fast.fast_plans.sample_full_plan = True
                for i, replica in enumerate((0, 1)):
                    step = batch(i, [(0, 512+i), (0, 340+i), (0, 860+i)])
                    step.schedule = replace(step.schedule, requests=tuple(
                        replace(row, data_parallel_rank=rank)
                        for row, rank in zip(step.schedule.requests, (0, 1, replica), strict=True)))
                    expected = prepare_scheduled_step(detail, step, (40, 40, 40))
                    current = prepare_scheduled_step(fast, step, (40, 40, 40))
                    ref, _, timeline = predict_device_plan(expected, detail, local)
                    actual, external, result = predict_device_plan(current, fast, local)
                    self.assertFalse(external)
                    self.assertEqual(set(actual), set(ref))
                    self.assertEqual(timeline, result)
                self.assertGreater(fast.fast_plans.stats["sampled_operators"], 0)
                self.assertFalse(fast.fast_plans.programs.entries)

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
