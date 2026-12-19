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
from astermind.engine.compute.request_worker import RequestWorker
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

    def test_explicit_request_mode_does_not_silently_change_detail(self):
        cfg = NS(timeline_granularity="request", compute_mode="detail_mode")
        with self.assertRaisesRegex(ValueError, "Fast"):
            select_request_paths(NS(config=cfg))
        cfg.timeline_granularity = "auto"
        self.assertIsNone(select_request_paths(NS(config=cfg)))

