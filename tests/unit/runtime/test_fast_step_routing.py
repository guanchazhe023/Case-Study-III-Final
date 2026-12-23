"""The fast scalar adapter must match every native layer and routing record."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from tests.unit.runtime.test_fast_phase_plans import configuration, runtime, synthetic
from astermind.engine.compute.fast_mode.step_routing import group_trace_inputs
from src.serving.workload.runtime_inputs import ExpertRoutingInput


class StepRoutingTests(TestCase):
    def test_exact_direct_draws_bind_each_rank_group_and_layer(self):
        from astermind.engine.compute.fast_mode import step_routing
        for model, tp, pp, ep in (("deepseek-v4-flash", 2, 4, False), ("qwen3-30b-a3b", 2, 2, True)):
            with self.subTest(model=model):
                cfg = replace(configuration(model, tp=tp, pp=pp, ep=ep), expert_routing_seed=81,
                              kv_block_size_tokens=256 if "v4" in model else 16)
                ex = runtime(cfg, True)
                pool = ex.deployment.worker_pools["main"]
                p = pool.parallel_plan
                step = synthetic(93, [(1081, 0)])[0].schedule
                source = ex.runtime_inputs.expert_routing
                bound = group_trace_inputs(ex.runtime_inputs, ex, step).expert_routing
                layers = []
                for i, stage in enumerate(p.layer_to_pipeline_stage):
                    if ex.model.layer_uses_moe(i):
                        ranks = pool.physical_ranks_for_pipeline_stage(stage)
                        layers.append((i, f"{step.step_id}:layer-{i}:moe", ex.model.moe_layer_ordinal(i),
                                       tuple(ranks if ep else ranks[:1])))
                layers = tuple(layers)
                args = dict(step_id=step.step_id, tokens=step.token_count, pool_name=step.pool_name,
                            tensor_parallel_size=tp, expert_parallel_size=p.config.expert_parallel_size,
                            expert_placement_strategy="linear", num_experts=ex.model.num_experts,
                            topk=ex.model.num_experts_per_tok, schedule_step_sha256="d"*64,
                            model_config_sha256=ex.model.config_sha256, assumption_model_semantics_sha256="f"*64)
                expected = source.resolve_layers(layers, **args)
                with patch.object(step_routing, "uniform_counts", wraps=step_routing.uniform_counts) as native:
                    result = bound.resolve_layers(layers, **args)
                    self.assertTrue(native.called)
                    if ex.fast_plans.stats["trace_uniform_layers"]:
                        self.assertEqual(native.call_count, len({v[3] for v in layers}))
                for got, ref in zip(result, expected, strict=True):
                    self.assertEqual(got.tokens_per_expert, ref.tokens_per_expert)
                    self.assertEqual(dict(got.routing_provenance), dict(ref.routing_provenance))
                with patch.object(step_routing, "uniform_counts", return_value=None):
                    self.assertEqual(bound.resolve_layers(layers, **args), expected)
                with self.assertRaises(ValueError):
                    bound.resolve_layers(layers, **dict(args, schedule_step_sha256="invalid"))
                with self.assertRaises(ValueError):
                    bound.resolve_layers(layers, **dict(args, expert_parallel_size=3))
                self.assertIs(ex.runtime_inputs.expert_routing, source)

    def test_grouped_resolutions_are_identical_and_scoped_to_one_trace(self):
        for model, tp, pp, ep in (("deepseek-v3", 2, 3, True), ("glm-5.3", 1, 7, False)):
            with self.subTest(model=model):
                cfg = replace(configuration(model, tp=tp, pp=pp, ep=ep), expert_routing_seed=73)
                ex = runtime(cfg, True)
                source = ex.runtime_inputs.expert_routing
                pool = ex.deployment.worker_pools["main"]
                p = pool.parallel_plan
                for number in (1, 2):
                    step = synthetic(number, [(55, 0)])[0].schedule
                    bound = group_trace_inputs(ex.runtime_inputs, ex, step).expert_routing
                    self.assertIsNot(bound, source)
                    self.assertFalse(bound.records)
                    for i, stage in enumerate(p.layer_to_pipeline_stage):
                        if not ex.model.layer_uses_moe(i):
                            continue
                        ranks = pool.physical_ranks_for_pipeline_stage(stage)
                        kw = dict(step_id=step.step_id, layer_index=i, tokens=step.token_count,
                                  schedule_step_sha256="a" * 64, model_config_sha256=ex.model.config_sha256,
                                  pool_name=step.pool_name, tensor_parallel_size=tp,
                                  expert_parallel_size=p.config.expert_parallel_size,
                                  expert_rank_group=tuple(ranks if ep else ranks[:1]),
                                  expert_placement_strategy="linear", topk=ex.model.num_experts_per_tok,
                                  num_experts=ex.model.num_experts, moe_layer_ordinal=ex.model.moe_layer_ordinal(i),
                                  moe_invocation_id=f"{step.step_id}:layer-{i}:moe")
                        got, expected = bound.resolve(**kw), source.resolve(**kw)
                        self.assertEqual(got.tokens_per_expert, expected.tokens_per_expert)
                        self.assertEqual(dict(got.routing_provenance), dict(expected.routing_provenance))
                    self.assertEqual(len(bound.records), pp)
                    self.assertGreater(ex.fast_plans.stats["grouped_routing_hits"], 0)
                    with self.assertRaises(ValueError):
                        bound.resolve(**dict(kw, moe_invocation_id="wrong-layer"))
                    self.assertIs(ex.runtime_inputs.expert_routing, source)

    def test_dense_and_small_steps_preserve_original_routing(self):
        for model, q in (("qwen3-4b", 70), ("qwen3-30b-a3b", 1)):
            cfg = replace(configuration(model), expert_routing_seed=4 if q == 1 else None)
            ex = runtime(cfg, True)
            self.assertIs(group_trace_inputs(ex.runtime_inputs, ex, synthetic(5, [(q, 0)])[0].schedule),
                          ex.runtime_inputs)
            self.assertIs(type(ex.runtime_inputs.expert_routing), ExpertRoutingInput)
