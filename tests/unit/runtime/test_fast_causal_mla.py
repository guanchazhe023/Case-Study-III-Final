"""Fast causal split boundaries and calibration against native split work."""
from types import SimpleNamespace
from unittest import TestCase

from astermind.common.bootstrap import activate
ROOT = activate()
from astermind.engine.compute.fast_mode.causal_mla import (
    FastMLAHardware, causal_splits, launch, split_main,
)
from astermind.engine.compute.runtime import (
    MidlayerCellConfig, create_midlayer_runtime, prepare_scheduled_step,
)
from src.kernel.hardware_spec import HWSpec
from src.kernel.predictors import flash_attn as fa
from src.serving.schedule.schedule_step import ScheduleStep, ScheduledRequest


def inputs(lengths, heads=16, causal=True):
    shape = dict(batch=len(lengths), q_len=max(lengths), kv_len=max(lengths),
                 num_query_heads=heads, qk_head_dim=192, v_head_dim=128, kv_lora_rank=512)
    attrs = dict(q_lens=lengths, kv_lens=lengths, causal=causal, kv_layout="mla", kv_dist="uniform",
                 full_cuda_graphs=False, max_cudagraph_capture_size=0)
    return shape, "bf16", "mla_prefill", attrs


class CausalSplitTests(TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "configs/hardware/nvidia_h200.yaml"
        cls.native = HWSpec(path)
        cls.fast = FastMLAHardware(path)

    def test_native_supported_domains_are_identical(self):
        for n in (15, 512, 769, 840, 4096):
            args = inputs((n,))
            self.assertEqual(self.native.fa3_mla_forward_specs(*args, scheduler_metadata_precomputed=False),
                             self.fast.fa3_mla_forward_specs(*args, scheduler_metadata_precomputed=False))
        # Same length, different head partition. Never choose by length alone.
        self.assertEqual(causal_splits(*inputs((597,), 32), self.fast), 1)
        for n in (513, 597, 640, 641, 768):
            args = inputs((n,))
            with self.assertRaises(NotImplementedError):
                self.native.fa3_mla_forward_specs(*args, scheduler_metadata_precomputed=False)
            self.assertGreater(causal_splits(*args, self.fast), 1)
            with self.assertRaises(NotImplementedError):
                self.fast.fa3_mla_forward_specs(*args, scheduler_metadata_precomputed=True)
        bad = inputs((597,))
        bad[3]["kv_lens"] = (596,)
        with self.assertRaises(ValueError):
            self.fast.fa3_mla_forward_specs(*bad, scheduler_metadata_precomputed=False)

    def test_noncausal_source_control_and_causal_scratch(self):
        for lengths in ((597,), (641,), (597, 17), (768, 768)):
            args = inputs(lengths, causal=False)
            parts = self.native.fa3_mla_forward_specs(*args, scheduler_metadata_precomputed=False)
            main = parts[1]
            self.assertEqual(main.launch.algorithm, launch.FA3_PREFILL_SPLIT_ALGORITHM)
            self.assertEqual(split_main(main, self.fast), fa._fa3_split_prefill_prediction(main, self.native))
            shape, dtype, variant, attrs = inputs(lengths)
            cap = causal_splits(shape, dtype, variant, attrs, self.fast)
            _, causal, combine = launch._select_fa3_split_prefill_specs(
                shape, dtype, attrs, self.fast, splits=cap, scheduler_metadata_precomputed=False)
            price = split_main(causal, self.fast)
            self.assertGreater(price.t_total_s, 0)
            self.assertGreater(fa._fa3_gqa_observed_prediction(combine, self.fast).t_total_s, 0)
            self.assertLess(price.t_per_group["fa3_split_prefill_l2"],
                            split_main(main, self.fast).t_per_group["fa3_split_prefill_l2"])

    def test_full_plan_prices_sampled_and_unsampled(self):
        cfg = MidlayerCellConfig(ROOT, model_file="configs/model/deepseek-v3.json",
            hardware_file="configs/hardware/nvidia_h200.yaml", hardware_id="nvidia_h200",
            scheduler_adapter="vllm_0_30", compute_mode="fast_mode", tensor_parallel_size=8,
            max_model_len=8192, max_batched_tokens=4096, expert_routing_seed=42)
        _, execution, _ = create_midlayer_runtime(cfg, with_scheduler=False)
        rows = tuple(ScheduledRequest(str(i), "prefill", n, 0, data_parallel_rank=0)
                     for i, n in enumerate((597, 17)))
        step = SimpleNamespace(schedule=ScheduleStep("main:dp-step-0", "main", rows),
                               embedding_token_ids=(42,)*614, model_source_inputs=None, kv_cache_events=())
        plan = prepare_scheduled_step(execution, step, (597, 17))
        fast = execution.fast_plans
        calls, layout = fast.bind(plan, execution, {("main", i): str(i//2) for i in range(8)})
        external = {calls[i].call_id for i in layout.remote}
        self.assertTrue(external)
        sampled = fast.price(execution, calls, layout, plan, external, sample=True)
        regular = fast.price(execution, calls, layout, plan, external)
        self.assertGreater(fast.stats["causal_split_prefills"], 0)
        self.assertEqual({k: v.t_total_s for k, v in sampled.items() if k not in external},
                         {k: v.t_total_s for k, v in regular.items() if k not in external})
        execution._prediction_memo = None
        fallback, live, _ = fast.evaluate(plan, execution, {("main", i): str(i//2) for i in range(8)},
                                          summary=False)
        self.assertEqual(live, external)
        self.assertEqual({k: v.t_total_s for k, v in regular.items() if k not in live},
                         {k: v.t_total_s for k, v in fallback.items() if k not in live})
