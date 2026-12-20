"""Private scheduling boundaries using deterministic 10 ns model steps."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

from astermind.common.bootstrap import activate
activate()
from astermind.engine.cell_events import CellRequest
from astermind.engine.clock import Time
from astermind.engine.compute.cell_compute import CellTiming
from astermind.engine.compute.placement import RankPlacement
from astermind.engine.compute.request_worker import LocalQueue, RequestWorker
from astermind.engine.request_driver import select_request_paths


class Scheduler:
    def __init__(self):
        self.remaining, self.plans = {}, []

    def has_work(self):
        return bool(self.remaining)

    def add_request(self, spec):
        self.remaining[spec.request_id] = spec.output_tokens

    def plan_step(self, now):
        if not self.remaining:
            return None
        rows = []
        for rid in self.remaining:
            first = all(rid not in ids for _, ids in self.plans)
            rows.append(NS(request_id=rid, phase="prefill" if first else "decode",
                           input_tokens=int(first), output_tokens=int(not first),
                           scheduler_prefix_hit_tokens=0, content_prefix_hit_tokens=0))
        schedule = NS(step_id=len(self.plans), pool_name="main", token_count=len(rows),
                      requests=rows, preempted_request_ids=())
        self.plans.append((now, tuple(self.remaining)))
        return NS(schedule=schedule, generated_tokens=dict.fromkeys(self.remaining, 1),
                  finished_request_ids=tuple(k for k, n in self.remaining.items() if n == 1),
                  kv_cache_events=())

    def complete_step(self, step, now, **options):
        assert not any(options.values())
        for rid in step.generated_tokens:
            self.remaining[rid] -= 1
            if self.remaining[rid] == 0:
                del self.remaining[rid]


def arrival(rid, at, count):
    return CellRequest(rid, Time.from_ns(at), 1, count), None


class LocalQueueTests(TestCase):
    def test_single_event_promotion_preserves_priority_and_fifo(self):
        q = LocalQueue()
        seen = []
        def add(tick, priority, tag):
            q.schedule(Time.from_ticks(tick), priority, tag, lambda: seen.append(tag))
        add(10, 1, "first")
        q.run_before(Time.from_ticks(10), lambda: False)
        self.assertEqual(seen, [])
        self.assertEqual(q.next_at.ticks, 10)
        add(10, 1, "second")
        add(10, 0, "early_priority")
        add(9, 2, "earlier")
        q.run_before(None, lambda: bool(seen))
        self.assertEqual(seen, ["earlier"])
        q.run_before(None, lambda: len(seen) > 1)
        self.assertEqual(seen, ["earlier", "early_priority", "first", "second"])
        self.assertIsNone(q.next_at)
        add(10, 1, "same_tick")
        q.run_before(None, lambda: True)
        self.assertEqual(seen[-1], "same_tick")


class RequestWorkerTests(TestCase):
    def setUp(self):
        self.control = Scheduler()
        net = NS(cell_id="c", placements=[RankPlacement("c","main",0,"sat","gpu")],
                 live=False, network=None, policy=None)
        compute = NS(network=net, predict=lambda step: CellTiming(
            (step.schedule.token_count,), (), (1e-8,), 0., None))
        self.audit = Mock()
        self.worker = RequestWorker(self.control, compute,
                                    dict(max_model_len=1024, capacity=100, storage=False), self.audit)

    def test_long_decode_in_one_call(self):
        packet = self.worker.advance(Time(), None, [arrival("a", 0, 128)], [])
        self.assertEqual(packet["starts"], [("a", Time())])
        self.assertEqual(packet["counts"]["batches"], 128)
        self.assertEqual(self.audit.call_count, 128)
        self.assertIsNone(packet["next_at"])
        self.assertEqual(packet["releases"], [])
        end, = packet["completed"]
        self.assertEqual(end.first_token_time_s, Time.from_ns(10))
        self.assertEqual(end.completion_time_s, Time.from_ns(1280))

    def test_private_and_recorded_execution_match_across_admissions(self):
        def run(compact):
            worker = self.worker
            if not compact:
                worker.batch_executor.private_completion = None
            packets = []
            for now, limit, arrivals in [(0, 5, [arrival("a", 0, 5)]),
                                         (5, 10, [arrival("b", 5, 2)]),
                                         (10, 20, [arrival("c", 10, 2)]),
                                         (20, 31, []), (30, None, [])]:
                packets.append(worker.advance(Time.from_ns(now), Time.from_ns(limit) if limit else None,
                                              arrivals, []))
            self.assertFalse(worker.batch_executor._active)
            self.assertEqual(self.audit.call_count, 5)
            return packets, self.control.plans
        compact = run(True)
        self.setUp()
        self.assertEqual(run(False), compact)

    def test_local_load_samples_use_live_pool_through_mid_batch_arrival(self):
        self.worker.storage_enabled = True
        self.worker.backend.read_kv_bytes = Mock(side_effect=[0, 16, 16, 16, 32, 0])
        self.control.storage_snapshot = Mock(side_effect=AssertionError("unexpected queue copy"))
        first = self.worker.advance(Time(), Time.from_ns(3), [arrival("a", 0, 2)], [])
        self.assertEqual((first["kv"], first["peak"], first["counts"]["load_samples"]), (16, 16, 2))
        second = self.worker.advance(Time.from_ns(3), Time.from_ns(5), [arrival("b", 3, 1)], [])
        self.assertEqual(self.worker._waiting, {"b"})
        self.assertEqual(second["kv"], 16)
        last = self.worker.advance(Time.from_ns(5), None, [], [])
        self.assertEqual((last["kv"], last["peak"], last["counts"]["load_samples"]), (0, 32, 3))
        self.assertEqual(self.worker._waiting, set())

    def test_arrival_exactly_at_batch_end(self):
        boundary = Time.from_ns(10)
        first = self.worker.advance(Time(), boundary, [arrival("a", 0, 3)], [])
        self.assertEqual(first["next_at"], boundary)
        self.assertEqual(first["counts"]["batches"], 0)
        second = self.worker.advance(boundary, None, [arrival("b", 10, 1)], [])
        self.assertEqual(second["starts"], [("b", boundary)])
        self.assertEqual(self.control.plans[-1], (boundary, ("a", "b")))
        self.assertEqual(second["completed"][0].request_id, "b")
        third = self.worker.advance(Time.from_ns(20), None, [], [])
        self.assertEqual(third["completed"][0].completion_time_s, Time.from_ns(30))

    def test_mid_batch_admissions_and_simultaneous_completions(self):
        first = self.worker.advance(Time(), Time.from_ns(3), [arrival("a", 0, 2)], [])
        self.assertEqual(first["next_at"], Time.from_ns(10))
        second = self.worker.advance(Time.from_ns(3), None, [arrival("b", 3, 1), arrival("c", 3, 1)], [])
        self.assertEqual(second["starts"], [("b", Time.from_ns(10)), ("c", Time.from_ns(10))])
        self.assertEqual([r.request_id for r in second["completed"]], ["a", "b", "c"])
        self.assertEqual(len(self.control.plans), 2)

    def test_detail_engine_placement_cannot_run_private_steps(self):
        cfg = NS(timeline_granularity="request", compute_mode="detail_mode", compute_placement="engine")
        with self.assertRaisesRegex(ValueError, "colocated"):
            select_request_paths(NS(config=cfg))
        cfg.timeline_granularity = "auto"
        self.assertIsNone(select_request_paths(NS(config=cfg)))

    def test_detail_dag_streams_without_yielding_each_token(self):
        from astermind.engine.compute.cell_compute import DetailCompute, TimedCall, TimedPlan
        from src.kernel.kernel_spec import KernelKind

        pool = NS(parallel_plan=NS(config=NS(data_parallel_size=1)),
                  physical_ranks_for_pipeline_stage=lambda stage: (0,))
        compute = DetailCompute.__new__(DetailCompute)
        compute.config = NS(data_parallel_size=1)
        compute.network = self.worker.transport.net
        compute.execution = NS(deployment=NS(worker_pools={"main": pool}),
                               host_runtime_prepare_profiles=None, host_launch_profiles=None)
        call = TimedCall("v", "main", 0, KernelKind.VECTOR, ("gpu",), 1e-8, "card", None)
        compute.predict = lambda step: TimedPlan({"v": call}, ((("v", 0), (), 0, None),),
                                                 {"step": step.schedule.step_id}, {})
        for stream in (True, False):
            worker = RequestWorker(Scheduler(), compute, dict(
                max_model_len=128, capacity=100, storage=False, stream_outputs=stream), self.audit)
            packet = worker.advance(Time(), None, [arrival("a", 0, 3)], [])
            self.assertEqual(packet["counts"]["batches"], 3)
            self.assertEqual(packet["worker_stats"], {"step": 2})
            self.assertEqual(packet["completed"][0].completion_time_s, Time.from_ns(30))
            self.assertEqual([o.produced_time_s for o in packet["outputs"]],
                             [Time.from_ns(i) for i in (10, 20, 30)] if stream else [])
            self.assertFalse(worker.batch_executor.records)

