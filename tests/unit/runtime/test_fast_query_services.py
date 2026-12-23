"""Cell-private, scalar witnesses and prompt repricing under expert sharding."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from tests.unit.runtime.test_fast_phase_plans import synthetic
from tests.unit.runtime.test_fast_programs import (
    configuration, runtime, prepare_scheduled_step, predict_device_plan,
)
from astermind.engine.compute.cell_compute import DetailCompute, TimedPlan
from astermind.engine.compute.fast_mode.row_curve import RowCurve, VectorResponse


class BoundProjectionTests(TestCase):
    def test_validated_rank_projection_is_local_and_preserves_prices(self):
        from collections import Counter
        from unittest.mock import patch
        from astermind.engine.compute.fast_mode import plans
        from src.kernel.kernel_spec import KernelKind

        for model, hw in (("qwen3-32b", "ascend_910b"), ("qwen3-4b", "metax_c500"),
                          ("qwen3-32b", "nvidia_a800")):
            with self.subTest(model=model, hw=hw):
                ex = runtime(configuration(model, hw, tp=2, pp=2), True)
                step, lengths = synthetic(1, [(0, 90), (1180, 0)])
                plan = prepare_scheduled_step(ex, step, lengths)
                calls = [c for c in plan.calls if c.kernel_spec.kind is KernelKind.GEMM
                         and c.memory_bindings is not None and c.kernel_spec.launch is not None]
                first = calls[0]
                other = next(c for c in calls if c.rank != first.rank
                             and c.kernel_spec == first.kernel_spec)
                self.assertNotEqual(first.memory_bindings, other.memory_bindings)
                device, method = ex.hardware_by_id[hw], ex.prediction_method
                cache, stats = {}, Counter()
                native = plans.kernel._predict_with_memory
                for c in (first, other):
                    expected = native(c.kernel_spec, device, method, memory_bindings=c.memory_bindings)
                    result = plans._bound_price(c, device, method, cache, stats)
                    self.assertEqual(result.t_total_s, expected.t_total_s)
                    self.assertEqual(result.t_per_group, expected.t_per_group)
                self.assertEqual(stats["bound_projection_hits"], 1)
                self.assertEqual(stats["bound_projection_samples"], 1)
                # A missing or rejected projection must not reuse a price.
                with patch.object(plans, "prediction_memory_numeric_projection", return_value=None), \
                        patch.object(plans.kernel, "_predict_with_memory", wraps=native) as predict:
                    plans._bound_price(other, device, method, cache, stats)
                    predict.assert_called_once()
                with patch.object(plans, "bound_prediction_memory_program", side_effect=ValueError), \
                        patch.object(plans.kernel, "_predict_with_memory", side_effect=ValueError("native")):
                    with self.assertRaisesRegex(ValueError, "native"):
                        plans._bound_price(other, device, method, cache, stats)
                self.assertEqual(stats["bound_projection_hits"], 1)


class RowCurveTests(TestCase):
    def test_trace_port_names_can_change_but_aliases_and_scalar_inputs_cannot(self):
        from astermind.engine.compute.fast_mode.row_curve import _row_source
        def source(step):
            return dict(layout="row_major", symbolic_tensor_inputs=(step+":a", step+":b"),
                        symbolic_parameter_inputs=(step+":b",), symbolic_tensor_outputs=(step+":c",))
        first, second = source("run:1"), source("run:2")
        self.assertEqual(_row_source(first), _row_source(second))
        for changes in (dict(layout="column_major"),
                        dict(symbolic_parameter_inputs=("run:2:a",)),
                        dict(symbolic_tensor_inputs=("run:2:b", "run:2:b")),
                        dict(symbolic_tensor_outputs=("run:2:a",)),
                        dict(symbolic_tensor_controls=("run:2:a",))):
            self.assertNotEqual(_row_source(first), _row_source(dict(second, **changes)))
        self.assertEqual(second, source("run:2"))

    def test_gemm_requires_same_physical_launch_tile_and_alignment(self):
        from src.kernel.kernel_spec import KernelKind
        from astermind.engine.compute.fast_mode.row_curve import _Family, tile_response
        curves = _Family()
        def get(rows, *, grid=123, program="a", b=1):
            launch = SimpleNamespace(grid=grid, tiling=SimpleNamespace(tile_shape={"m":128}),
                                     source_program=program)
            return tile_response(curves, SimpleNamespace(kind=KernelKind.GEMM, variant="gemm",
                                  launch=launch, shape=dict(m=rows, b=b)))
        seed = get(1013)
        seed.observe(1013, 2037.)
        self.assertIs(get(1022), seed)
        self.assertAlmostEqual(seed.estimate(1022), 2046.)
        self.assertIsNone(get(1022, grid=124))
        self.assertIsNone(get(1022, program="b"))
        self.assertIsNone(get(1022, b=2))
        self.assertIsNone(get(320))
        for n in (960, 972, 1025, 1024):
            self.assertIsNone(get(n).estimate(n))
        for _ in range(10):
            self.assertIsNotNone(seed.estimate(1014))
        self.assertIsNone(seed.estimate(1014))
        seed.observe(1014, 2300.)
        self.assertIsNone(seed.estimate(1015))
        self.assertIsNone(tile_response(None, None))

    def test_vector_projection_requires_consistent_work_and_a_third_sample(self):
        rows = VectorResponse()
        for x in (512, 2048):
            rows.observe(x, (x, 3, 8*x), 20 + x/4)
        self.assertIsNone(rows.estimate(1024, (1024, 3, 8192)))
        rows.observe(1536, (1536, 3, 12288), 404)
        self.assertIsNone(rows.estimate(1024, (1024, 2, 8192)))
        self.assertIsNone(rows.estimate(1024, (1024, 3, 7200)))
        self.assertIsNone(rows.estimate(2400, (2400, 3, 19200)))
        for _ in range(11):
            self.assertEqual(rows.estimate(1024, (1024, 3, 8192)), 276)
        self.assertIsNone(rows.estimate(1024, (1024, 3, 8192)))
        rows.observe(1024, (1024, 3, 8192), 324)
        self.assertIsNone(rows.estimate(768, (768, 3, 6144)))
        rows.observe(1024, (1024, 3, 8192), 276)
        self.assertTrue(rows.closed)

    def test_vector_work_is_interpolated_within_an_observed_grid(self):
        for grid in (32, 48, 80):
            with self.subTest(grid=grid):
                def fields(n):
                    return (grid, 1, 1, (n+grid-1)//grid, n*1024, 11)
                response = VectorResponse()
                for x in (grid*10-1, grid*20-5, grid*34-2):
                    response.observe(x, fields(x), 3 + fields(x)[3])
                # One more row starts another wave.
                n = grid*14+1
                self.assertAlmostEqual(response.estimate(n, fields(n)), 18)
                self.assertIsNone(response.estimate(n, fields(n)[:-1]+(0,)))
                self.assertIsNone(response.estimate(grid*48, fields(grid*48)))

    def test_affine_vector_gap_needs_an_independent_witness(self):
        for vector in (True, False):
            c = RowCurve(proportional=vector)
            c.observe(500, 3.)
            c.observe(1100, 5.4)
            self.assertIsNone(c.estimate(700))
            c.observe(250, 2.)
            if vector:
                self.assertAlmostEqual(c.estimate(700), 3.8)
            else:
                self.assertIsNone(c.estimate(700))
            c.observe(1400, 14.)
            self.assertIsNone(c.estimate(700))

    def test_interpolation_never_extrapolates_and_conflicts_disable_it(self):
        c = RowCurve()
        for rows, value in ((100, 1.), (120, 1.1), (180, 1.1), (200, 2.1)):
            c.observe(rows, value)
        self.assertAlmostEqual(c.estimate(110), 1.05)
        self.assertEqual(c.estimate(120), 1.1)
        for rows in (99, 150, 190, 201):
            self.assertIsNone(c.estimate(rows))
        c.observe(120, 1.11)
        self.assertIsNone(c.estimate(110))
        self.assertIsNone(c.estimate(120))

    def test_no_cross_cell_observations(self):
        first, second = RowCurve(), RowCurve()
        for i in range(1, 1001):
            first.observe(i, .001 * i)
        self.assertLessEqual(len(first.rows), 256)
        self.assertEqual(first.estimate(1), .001)
        self.assertEqual(first.estimate(1000), 1.)
        self.assertIsNone(second.estimate(1000))


class QueryServicesTests(TestCase):
    def test_private_source_checked_on_entry_and_exit_even_on_shutdown_failure(self):
        from unittest.mock import patch
        from astermind.engine.compute.native_cell_storage import StorageControlPlane
        from src.kernel import memory_access_builder as memory
        control = StorageControlPlane.__new__(StorageControlPlane)
        with patch.object(memory, "_live_memory_prediction_source_epoch",
                          return_value=object()) as observe:
            control.begin_fast_prediction()
            self.assertEqual(observe.call_count, 0)
            control._omit_record_history = True
            control.scheduler = SimpleNamespace(shutdown=lambda: 1/0)
            control.begin_fast_prediction()
            control.begin_fast_prediction()
            for _ in range(8):
                self.assertIs(memory.memory_prediction_source_epoch(), observe.return_value)
            self.assertEqual(observe.call_count, 1)
            with self.assertRaises(ZeroDivisionError):
                control.close()
            self.assertEqual(observe.call_count, 2)
            memory.memory_prediction_source_epoch()
            self.assertEqual(observe.call_count, 3)

    def test_query_service_across_partial_and_final_prompts(self):
        for model in ("deepseek-v3", "qwen3-32b"):
            with self.subTest(model=model):
                cfg = replace(configuration(model, tp=2, pp=2), max_requests=32,
                              expert_routing_seed=42 if model == "deepseek-v3" else None)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                cell = DetailCompute.__new__(DetailCompute)
                cell.execution, cell.owners = fast, {("main", i): 0 for i in range(4)}
                cell.network = SimpleNamespace(request_mode=True)
                programs = fast.fast_plans.programs
                programs.approximate_decode = programs.approximate_prefill = True
                for i, (q, emit) in enumerate(((256, 0), (121, 1), (352, 0)), 1):
                    step, _ = synthetic(i, [(q, 0)])
                    rid = step.schedule.requests[0].request_id
                    step.generated_tokens[rid] = emit
                    length = q if emit else q+320
                    cell.requests = {rid: SimpleNamespace(input_tokens=length)}
                    plan = cell.predict(step)
                    if isinstance(plan, TimedPlan):
                        result = plan.native
                    else:
                        _, _, result = predict_device_plan(plan, fast, cell.owners, summary=True)
                    full = prepare_scheduled_step(detail, step, (length,))
                    _, _, expected = predict_device_plan(full, detail, cell.owners)
                    self.assertLessEqual(abs(result["duration"]/expected["duration"]-1), .02)
                    self.assertEqual(step.generated_tokens[rid], emit)
                self.assertGreaterEqual(programs.stats["query_service_hits"], 2)

    def test_bf16_uses_native_emitter_and_validation(self):
        for model, hardware, tp, pp in (
                ("qwen3-30b-a3b", "ascend_910b", 2, 1),
                ("glm-5.2", "metax_c500", 8, 4),
                ("glm-5.2", "nvidia_a800", 8, 4)):
            with self.subTest(model=model, hardware=hardware):
                cfg = replace(configuration(model, hardware, tp, pp), expert_routing_seed=42,
                              kv_block_size_tokens=256 if model.startswith("glm") else 16)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                self.assertEqual(fast.runtime_inputs, detail.runtime_inputs)
                self.assertEqual(fast.prediction_method, detail.prediction_method)
                self.assertFalse(hasattr(detail, "fast_plans"))

    def test_sharded_query_rebind_draws_every_stage_at_new_size(self):
        for model, rows in (("deepseek-v3-l32", ((112, 0), (198, 0))),
                            ("qwen3-30b-a3b", ((295, 732), (367, 1024)))):
            with self.subTest(model=model):
                cfg = replace(configuration(model, tp=2, pp=2, ep=True), max_requests=32)
                fast, detail = runtime(cfg, True), runtime(cfg, False)
                cell = DetailCompute.__new__(DetailCompute)
                owners = {("main", i): 0 for i in range(4)}
                cell.execution, cell.owners = fast, owners
                cell.network = SimpleNamespace(request_mode=True)
                programs = fast.fast_plans.programs
                programs.approximate_decode = programs.approximate_prefill = True
                for i, (q, k) in enumerate(rows, 1):
                    step, _ = synthetic(i, [(q, k)])
                    rid = step.schedule.requests[0].request_id
                    cell.requests = {rid: SimpleNamespace(input_tokens=q+k)}
                    plan = cell.predict(step)
                    if isinstance(plan, TimedPlan):
                        result = plan.native
                    else:
                        _, _, result = predict_device_plan(plan, fast, owners, summary=True)
                    full = prepare_scheduled_step(detail, step, (q+k,))
                    _, _, expected = predict_device_plan(full, detail, owners)
                    self.assertLessEqual(abs(result["duration"]/expected["duration"]-1), .02)
                self.assertEqual(programs.stats["query_shard_hits"], 1)
                self.assertEqual(len(programs.current_counts), 2)
                for counts in programs.current_counts:
                    self.assertEqual(sum(counts), q * fast.model.num_experts_per_tok)
