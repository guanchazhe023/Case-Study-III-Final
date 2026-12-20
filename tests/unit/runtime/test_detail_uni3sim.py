"""Device timeline regression against independent Uni3Sim ec4c797 on H200."""
from types import SimpleNamespace
from unittest import TestCase

from astermind.common.bootstrap import activate

ROOT = activate()
from astermind.engine.compute.cell_compute import predict_device_plan
from astermind.engine.compute.runtime import (
    MidlayerCellConfig, create_midlayer_runtime, prepare_scheduled_step,
)
from src.kernel.kernel_spec import KernelKind
from src.serving.schedule.schedule_step import ScheduleStep, ScheduledRequest


class NativeDeviceTests(TestCase):
    def test_native_timeline_and_cross_satellite_boundary(self):
        # Independent execute_step durations in seconds for a two-token
        # prefill, followed by a decode with two tokens already in KV.
        cases = (
            (2, 1, False, 0.002281061711504585, 0.0022756092726514384),
            (1, 2, False, 0.003716702482717861, 0.003710438182214939),
            (2, 2, False, 0.0022823338816265904, 0.0022768232839854687),
            (2, 1, True, 0.0024596522108393483, 0.0020944140232129144),
        )
        for tp, pp, ep, prefill, decode in cases:
            model = "qwen3-30b-a3b" if ep else "qwen3-8b"
            config = MidlayerCellConfig(
                ROOT, model_file=f"configs/model/{model}.json",
                hardware_file="configs/hardware/nvidia_h200.yaml", hardware_id="nvidia_h200",
                tensor_parallel_size=tp, pipeline_parallel_size=pp,
                enable_expert_parallel=ep, expert_routing_seed=42 if ep else None,
                scheduler_adapter="vllm_0_30")
            _, execution, _ = create_midlayer_runtime(config, with_scheduler=False)
            owners = {("main", rank): "A" for rank in range(tp * pp)}
            for phase, computed, seconds in (("prefill", 0, prefill), ("decode", 2, decode)):
                with self.subTest(tp=tp, pp=pp, ep=ep, phase=phase):
                    request = ScheduledRequest("r", phase, 0 if computed else 2,
                                               1 if computed else 0, computed_tokens=computed)
                    # Uni3Sim uses the step identifier when sampling expert routes.
                    prefix = "EP2" if ep else ("TP2PP2" if pp == tp else "TP2" if tp == 2 else "PP2")
                    schedule = ScheduleStep(f"{prefix}-{phase}", "main", (request,))
                    step = SimpleNamespace(schedule=schedule, model_source_inputs=None,
                                           embedding_token_ids=(42,) * schedule.token_count,
                                           kv_cache_events=())
                    plan = prepare_scheduled_step(execution, step, (2,))
                    predictions, external, native = predict_device_plan(plan, execution, owners)
                    self.assertFalse(external)
                    self.assertAlmostEqual(native["duration"], seconds, delta=1e-15)
                    self.assertEqual(len(native["offsets"]), plan.logical_call_count)
                    if ep and computed:
                        attention = next(predictions[c.call_id] for c in plan.calls
                                         if c.kernel_spec.kind is KernelKind.FLASH_ATTN)
                        self.assertGreater(attention.t_launch_s, 0)
                        for field in ("initial_K_ready", "initial_Q_ready", "initial_metadata",
                                      "parameter_read_service", "per_KV_full_notification",
                                      "per_KV_empty_notification"):
                            self.assertGreater(attention.t_per_group["fa3_gqa_" + field], 0)
                    if tp == pp == 2:
                        # Same-satellite TP stays native even in a cross-satellite PP plan.
                        split = {key: key[1] // tp for key in owners}
                        mixed, remote, timeline = predict_device_plan(plan, execution, split)
                        self.assertFalse(timeline)
                        sends = {c.call_id for c in plan.calls
                                 if c.kernel_spec.kind is KernelKind.COMMUNICATION
                                 and c.kernel_spec.transfer.operation == "send_recv"}
                        self.assertTrue(sends)
                        self.assertEqual(remote, sends)
                        for key in predictions.keys() - remote:
                            self.assertEqual(mixed[key].t_total_s, predictions[key].t_total_s)
