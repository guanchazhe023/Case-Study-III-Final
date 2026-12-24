"""Operator graph calibration and replay against the unmodified Detail path."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from tests.unit.runtime.test_fast_compiled import (
    ROOT, MidlayerCellConfig, ScheduledRequest, ScheduleStep,
    create_midlayer_runtime, prepare_scheduled_step, predict_device_plan,
)
from astermind.engine.compute.fast_mode.programs import OperatorGraph
from astermind.engine.compute.fast_mode.live import LiveGraph, LiveSchedule
from astermind.engine.compute.request_worker import LocalQueue
from astermind.engine.clock import Time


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
    def test_identical_moe_rows_do_not_skip_routing(self):
        cfg = replace(configuration("qwen3-30b-a3b"), expert_routing_seed=42)
        fast = runtime(cfg, True)
        owners = {("main", i): "s" for i in range(2)}
        for n in range(2):
            _, hit = evaluate(fast, batch(n, [(0, 512)]), owners, fast=True)
            self.assertFalse(hit)
        self.assertFalse(fast.fast_plans.programs.entries)
        self.assertGreater(fast.fast_plans.stats["plan_hits"], 0)

    def test_calibration_does_not_retain_full_source_bindings(self):
        worker = runtime(configuration(), True)
        owners = {("main", rank): "s" for rank in (0, 1)}
        full = worker._prediction_memo
        before = full.entry_count
        for i, rows in enumerate(([(97, 0)], [(0, 234)], [(0, 230), (63, 128)])):
            price, hit = evaluate(worker, batch(i, rows), owners, fast=True)
            self.assertFalse(hit)
            self.assertGreater(price, 0)
        self.assertEqual(full.entry_count, before)
        self.assertLessEqual(worker.fast_plans.calibration.entry_count, 256)
        self.assertEqual(worker.fast_plans.stats["program_misses"], 3)

    def test_each_call_changes_critical_path(self):
        graph = OperatorGraph(((0, -1, -1, (), 0, 0), (1, -1, -1, (), 0, 1),
                               (2, 0, 1, (), 0, 2), (0, 2, -1, (), 1, 3)), frozenset(), ())
        self.assertEqual(graph.solve((2., 5., 1.)), 8.)
        self.assertEqual(graph.solve((7., 5., 1.)), 15.)

    def test_binary_join_solver_against_python(self):
        from unittest.mock import patch
        import random
        rng = random.Random(37)
        edges = []
        for i in range(700):
            deps = rng.sample(range(i), min(i, rng.randrange(6)))
            a, b, *rest = deps + [-1] * max(0, 2 - len(deps))
            edges.append((i % 47, a, b, tuple(rest), -1, i))
        graph = OperatorGraph(tuple(edges), frozenset(), ())
        with patch("astermind.engine.compute.fast_mode.programs.compile_local", return_value=None):
            python = OperatorGraph(tuple(edges), frozenset(), ())
        for _ in range(20):
            prices = tuple(rng.random()*1e-5 for _ in range(47))
            self.assertEqual(graph.solve(prices), python.solve(prices))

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
                    if any(k for q, k in rows):
                        # Any change in context must miss, even within one KV tile.
                        self.assertFalse(reused)
                        self.assertAlmostEqual(actual, expected, places=12)
                        repeat = batch(100+i, [(q, k+31 if k else k) for q, k in rows])
                        actual, reused = evaluate(accelerated, repeat, owners, fast=True)
                    self.assertTrue(reused)
                    self.assertAlmostEqual(actual, expected, places=12)
            target.model_source_inputs = object()
            self.assertIsNone(accelerated.fast_plans.programs.lookup(target))

    def test_independent_releases_wait_for_live_completions(self):
        # Two concurrent paths have different release times. Only one of
        # them needs to finish for the third transfer to become runnable.
        graph = LiveGraph.compile((
            (0, -1, -1, (), -1, 0), (1, -1, -1, (), -1, 1),
            (2, 0, -1, (), -1, 2), (3, 1, -1, (), -1, 3),
            (4, 2, -1, (), -1, 4), (5, 3, 4, (), -1, 5),
        ), {2, 3, 4})
        ids = {2: "a", 3: "b", 4: "c"}
        schedule = LiveSchedule(graph, (3, 7, None, None, None, 5), ids)
        for delay, finish in ((2, 19), (30, 42)):
            loop = LocalQueue()
            starts = []
            done = []

            def submit(state, op, reply, task):
                starts.append((op, loop.now_s.ticks))
                cost = dict(a=delay, b=7, c=4)[op]
                loop.schedule(Time.from_ticks(loop.now_s.ticks + cost), 1, "reply",
                              lambda: reply(None))

            executor = SimpleNamespace(loop=loop, cell_id="cell",
                                       _operator=lambda call, *_: call, _submit_batch_task=submit)
            schedule.start(executor, "step", "main", None, {v: v for v in ids.values()},
                           {"alive": True}, lambda: done.append(loop.now_s.ticks))
            loop.run_before(None, lambda: False)
            self.assertEqual(sorted(starts), [("a", 3), ("b", 7), ("c", 3 + delay)])
            self.assertEqual(done, [finish])

    def test_dynamic_experts_are_repriced_on_the_current_step(self):
        cfg = configuration("qwen3-30b-a3b", ep=True)
        baseline, fast = runtime(cfg, False), runtime(cfg, True)
        owners = {("main", rank): "s" for rank in (0, 1)}
        for i in range(5):
            step = batch(i, [(0, 512 + i)])
            expected, _ = evaluate(baseline, step, owners)
            actual, _ = evaluate(fast, step, owners, fast=True)
            self.assertAlmostEqual(actual, expected, places=12)
        self.assertFalse(fast.fast_plans.programs.entries)
        self.assertEqual(fast.fast_plans.stats["approximate_decode_steps"], 0)

    def test_live_transfers_are_unpriced_and_rebound(self):
        execution = runtime(configuration(pp=2), True)
        programs = execution.fast_plans.programs
        owners = {("main", rank): rank // 2 for rank in range(4)}
        step = batch(11, [(0, 512)])
        self.assertIsNone(programs.lookup(step))
        plan = prepare_scheduled_step(execution, step, (8,))
        _, remote, _ = predict_device_plan(plan, execution, owners, summary=True)
        self.assertTrue(remote)
        self.assertIsNone(programs.lookup(batch(12, [(0, 513)])))
        rebound = programs.lookup(batch(12, [(0, 512)]))
        self.assertEqual({k for k, v in rebound.calls.items() if v.duration is None},
                         {k.replace("vllm:11:", "vllm:12:") for k in remote})
        self.assertEqual(len(rebound.logical), plan.logical_call_count)
        self.assertFalse(rebound.native)
