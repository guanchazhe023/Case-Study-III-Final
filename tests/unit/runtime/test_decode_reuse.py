"""Fast timing reuse must never short-circuit scheduling or extend a stale sample."""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from astermind.common.bootstrap import activate

activate()
from astermind.engine.clock import Time
from astermind.engine.compute.fast_mode.batch_reuse import BatchReuse
from astermind.engine.compute.request_worker import LocalBackend
from astermind.engine.compute.cell_compute import TimedPlan
from src.serving.schedule.schedule_step import BackendStep, ScheduledRequest, ScheduleStep
from src.serving.kv_cache.kv_cache_events import KVCacheAction, KVCacheEvent


def batch(k, ids=("a",)):
    rows = tuple(ScheduledRequest(rid, "decode", 0, 1, computed_tokens=k + ord(rid), raw_model_output_tokens=1)
                 for rid in ids)
    return BackendStep(ScheduleStep(f"main:{k}", "main", rows),
                       generated_tokens={rid: 1 for rid in ids})


def prompt(rid, q=4096, kv=0, emit=0, decode=(), reverse=False):
    rows = [ScheduledRequest(f"d{i}", "decode", 0, 1, computed_tokens=k, raw_model_output_tokens=1)
            for i, k in enumerate(decode)]
    rows.append(ScheduledRequest(rid, "prefill", q, 0, computed_tokens=kv, raw_model_output_tokens=emit))
    if reverse:
        rows.reverse()
    return BackendStep(ScheduleStep("main:" + rid, "main", rows),
                       generated_tokens={row.request_id: row.raw_model_output_tokens for row in rows})


class DecodeReuseTests(TestCase):
    def setUp(self):
        self.stats = Counter()
        self.cache = BatchReuse(128, None, self.stats)

    def advance(self, step, measured=10000):
        result = self.cache.lookup(step, Time())
        if result is None and self.cache.private:
            self.cache.private.reuses += 1
            self.cache.private.operators += 6
        duration = result.native["duration"] if result else Time.from_ticks(measured)
        self.cache.completed(step, duration)
        return result is not None

    def test_adaptive_limit_reprices_even_a_stable_run(self):
        misses = [k for k in range(225) if not self.advance(batch(k, ("a", "b")))]
        self.assertEqual(misses, [0, 32, 96, 224])
        self.assertEqual(self.stats["decode_reuse_hits"], 221)

    def test_real_step_and_completion_per_token_even_across_a_full_window(self):
        planned, predicted, completed = [], [], []

        def schedule(now):
            step = batch(len(planned))
            planned.append(step)
            return step

        def predict(step):
            predicted.append(step)
            return TimedPlan({}, (), None, {"duration": Time.from_ticks(10000)})

        def complete(step, end, **flags):
            self.assertFalse(any(flags.values()))
            completed.append((step, end.ticks))

        backend = LocalBackend(SimpleNamespace(plan_step=schedule, complete_step=complete),
                               SimpleNamespace(predict=predict))
        backend.batch_reuse = self.cache
        now = Time()
        for _ in range(225):
            step, plan = backend.plan_cell_batch(now)
            now += plan.native["duration"]
            backend.complete_step(step, now)
        self.assertEqual(predicted, [planned[k] for k in (0, 32, 96, 224)])
        self.assertEqual(completed, [(step, (i + 1) * 10000) for i, step in enumerate(planned)])

    def test_slow_drift_shortens_next_window(self):
        for k in range(32):
            self.advance(batch(k))
        self.assertFalse(self.advance(batch(32), 10100))
        self.assertEqual(self.cache.anchor.window, 16)

    def test_changed_rows_or_unexpected_kv_progress(self):
        self.assertFalse(self.advance(batch(0, ("a", "b"))))
        self.assertTrue(self.advance(batch(1, ("a", "b"))))
        self.assertFalse(self.advance(batch(2, ("b", "a"))))
        self.assertFalse(self.advance(batch(3, ("b",))))
        self.assertFalse(self.advance(batch(5, ("b",))))
        self.assertFalse(self.advance(batch(6, ("c",))))
        self.assertFalse(self.advance(batch(7, ("c", "d"))))
        self.assertFalse(self.advance(batch(7, ("c", "d"))))

    def test_drift_and_incomplete_measurement(self):
        self.cache = BatchReuse(2, None, self.stats)
        self.assertFalse(self.advance(batch(0)))
        self.assertTrue(self.advance(batch(1)))
        self.assertFalse(self.advance(batch(2), 12000))
        self.assertEqual(self.stats["decode_reuse_resets"], 1)
        self.assertFalse(self.advance(batch(3), 12000))
        self.assertTrue(self.advance(batch(4)))
        self.assertIsNone(self.cache.lookup(batch(5), Time()))
        self.assertFalse(self.advance(batch(6)))

    def test_non_decode_and_unsafe_inputs(self):
        for field in ("resumed_from_preemption", "recomputed_tokens"):
            self.assertFalse(self.advance(batch(0)))
            row = replace(batch(1).schedule.requests[0], **{field: True if field.startswith("resumed") else 1})
            step = SimpleNamespace(**vars(batch(1)))
            step.schedule = replace(step.schedule, requests=(row,))
            self.assertFalse(self.advance(step))
            self.assertIsNone(self.cache.anchor)
        for key, value in (("model_source_inputs", object()), ("embedding_token_source", "explicit"),
                           ("kv_cache_events", (SimpleNamespace(action=SimpleNamespace(value="load")),))):
            self.assertFalse(self.advance(batch(0)))
            step = SimpleNamespace(**vars(batch(1)))
            setattr(step, key, value)
            self.assertFalse(self.advance(step))
            self.assertIsNone(self.cache.anchor)
        pre = ScheduledRequest("a", "prefill", 8, 0)
        self.assertFalse(self.advance(BackendStep(ScheduleStep("main:P", "main", (pre,)),
                                                  generated_tokens={"a": 0})))
        self.assertIsNone(self.cache.anchor)

    def test_idle_frame_only_and_strict_fences(self):
        net = SimpleNamespace(version=1, reuses=0, operators=0, until=None, end=None,
                              runtime=SimpleNamespace(tasks={}, active={}))
        net.state_version = lambda: net.version
        self.cache = BatchReuse(64, net, self.stats)
        self.assertFalse(self.advance(batch(0)))
        self.assertTrue(self.advance(batch(1)))
        self.assertEqual(self.stats["decode_reuse_isl_operators"], 6)
        net.version += 1
        self.assertFalse(self.advance(batch(2)))
        net.runtime.active["busy"] = True
        self.assertFalse(self.advance(batch(3)))
        net.runtime.active.clear()
        self.assertFalse(self.advance(batch(4)))
        net.until = Time.from_ticks(10000)
        self.assertFalse(self.advance(batch(5)))
        self.assertIsNone(self.cache.anchor)
        net.until = None
        self.assertFalse(self.advance(batch(6)))
        net.end = Time.from_ticks(9999)
        self.assertFalse(self.advance(batch(7)))
        self.assertEqual(self.stats["decode_reuse_fences"], 2)

    def test_live_allocator_does_not_seed_reuse(self):
        net = SimpleNamespace(state_version=lambda: 1, reuses=0, operators=0,
                              runtime=SimpleNamespace(tasks={}, active={}))
        self.cache = BatchReuse(32, net, self.stats)
        step = batch(0)
        self.cache.lookup(step, Time())
        self.cache.completed(step, Time.from_ticks(100))
        self.assertIsNone(self.cache.anchor)

    def test_prompt_reuse_is_opt_in_and_independent_of_decode(self):
        self.assertFalse(self.advance(prompt("a")))
        self.assertFalse(self.advance(prompt("b")))
        self.cache = BatchReuse(0, None, self.stats, prefill=True)
        self.assertFalse(self.advance(prompt("a")))
        self.assertFalse(self.advance(batch(0)))
        self.assertFalse(self.advance(batch(1)))
        self.assertTrue(self.advance(prompt("b")))
        self.assertEqual(self.stats["prefill_reuse_hits"], 1)

    def test_local_prompt_accounting_does_not_mask_eviction_or_explicit_input(self):
        self.cache = BatchReuse(0, None, self.stats, prefill=True)
        miss = KVCacheEvent("a", KVCacheAction.MISS, "hbm", 0, 4096, 4096)
        step = replace(prompt("a"), kv_cache_events=(miss,))
        self.assertFalse(self.advance(step))
        self.assertTrue(self.advance(step))
        eviction = replace(miss, action=KVCacheAction.EVICT, source_tier="hbm",
                           destination_tier="host", ready_event="evicted")
        self.assertFalse(self.advance(replace(step, kv_cache_events=(eviction,))))
        explicit = SimpleNamespace(**vars(step))
        explicit.embedding_token_source = "vllm_explicit_request_token_ids"
        self.assertFalse(self.advance(explicit))

    def test_prompt_chunk_context_and_terminal_flags_are_exact(self):
        self.cache = BatchReuse(128, None, self.stats, prefill=True)
        self.assertFalse(self.advance(prompt("a")))
        self.assertFalse(self.advance(prompt("a", kv=4096)))
        self.assertFalse(self.advance(prompt("a", kv=8192)))
        self.assertFalse(self.advance(prompt("b", kv=4096, emit=1)))
        self.assertFalse(self.advance(prompt("c", q=4095, kv=4096)))
        self.assertTrue(self.advance(prompt("d", kv=4096)))
        self.assertFalse(self.advance(prompt("e", q=1)))
        self.assertFalse(self.advance(prompt("f", q=1)))

    def test_mixed_limits_are_per_row_and_relative_to_measured_step(self):
        self.cache = BatchReuse(128, None, self.stats, prefill=True)
        self.assertFalse(self.advance(prompt("a", decode=(100, 200))))
        self.assertTrue(self.advance(prompt("b", decode=(132, 220))))
        self.assertFalse(self.advance(prompt("c", decode=(133, 220))))
        self.assertFalse(self.advance(prompt("d", decode=(133, 220), kv=1)))
        self.assertFalse(self.advance(prompt("e", decode=(133, 220), reverse=True)))
        self.assertFalse(self.advance(prompt("f", decode=(133,))))
        self.assertEqual(self.stats["mixed_reuse_hits"], 1)

    def test_prompt_requires_current_idle_frame_and_new_measurement_after_failure(self):
        net = SimpleNamespace(version=4, reuses=0, operators=0, until=None, end=None,
                              runtime=SimpleNamespace(tasks={}, active={}))
        net.state_version = lambda: net.version
        self.cache = BatchReuse(0, net, self.stats, prefill=True)
        self.assertFalse(self.advance(prompt("a")))
        self.assertTrue(self.advance(prompt("b")))
        self.assertEqual(self.stats["prefill_reuse_isl_operators"], 6)
        net.version += 1
        self.assertFalse(self.advance(prompt("c")))
        self.assertIsNotNone(self.cache.lookup(prompt("d"), Time()))
        self.assertFalse(self.advance(prompt("e")))
        net.until = Time.from_ticks(10000)
        self.assertFalse(self.advance(prompt("f")))
        self.assertEqual(self.stats["prefill_reuse_fences"], 1)

    def test_prompt_cache_is_bounded_and_refreshes(self):
        self.cache = BatchReuse(0, None, self.stats, prefill=True)
        for k in range(70):
            self.assertFalse(self.advance(prompt(str(k), q=k + 2)))
        self.assertEqual(len(self.cache.prompts), self.cache.PROMPT_CAPACITY)
        self.assertFalse(self.advance(prompt("new", q=2)))
        for k in range(31):
            self.assertTrue(self.advance(prompt(str(k), q=2)))
        self.assertFalse(self.advance(prompt("refresh", q=2)))
