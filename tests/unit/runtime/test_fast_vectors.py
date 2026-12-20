"""Kernel resources determine whether two operators overlap in a Cell."""
from types import SimpleNamespace as NS
from unittest import TestCase

from astermind.common.bootstrap import activate
activate()
from astermind.engine.clock import Time
from astermind.engine.compute.cell_compute import TimedCall, TimedPlan
from astermind.engine.compute.placement import RankPlacement
from astermind.engine.compute.request_worker import RequestWorker
from src.kernel.kernel_spec import KernelKind
from tests.unit.runtime.test_fast_request_driver import Scheduler, arrival


class DetailGraphTests(TestCase):
    def test_fork_join_and_resource_order_at_large_ticks(self):
        for shared, elapsed in ((False, 10), (True, 13)):
            with self.subTest(shared=shared):
                pool = NS(parallel_plan=NS(config=NS(data_parallel_size=1)),
                          physical_ranks_for_pipeline_stage=lambda stage: (0,))
                execution = NS(deployment=NS(worker_pools={"main":pool}),
                               host_launch_profiles=None, host_runtime_prepare_profiles=None)
                net = NS(cell_id="c", placements=[RankPlacement("c","main",0,"sat","gpu")],
                         network=None, policy=None)
                calls = {key: TimedCall(key, "main", 0, KernelKind.VECTOR, (lane,), seconds,
                                        "card", None)
                         for key, lane, seconds in [
                             ("a","one",3e-9), ("b","one" if shared else "two",7e-9),
                             ("join","three",3e-9)]}
                logical = ((("a",0),(),0,None), (("b",0),(),1,None),
                           (("join",0),(("a",0),("b",0)),2,None))
                compute = NS(config=NS(), network=net, execution=execution,
                             predict=lambda step: TimedPlan(calls, logical, {}, {}))
                worker = RequestWorker(Scheduler(), compute,
                                       dict(max_model_len=64, capacity=100, storage=False), lambda: None)
                worker.batch_executor.records = []
                start = 86400 * 10**9
                packet = worker.advance(Time.from_ns(start), None, [arrival("a", start, 1)], [])
                self.assertEqual(packet["completed"][0].completion_time_s.ticks,
                                 Time.from_ns(start + elapsed).ticks)
                records = worker.batch_executor.records[0]["calls"]
                self.assertEqual(records[-1]["start_time_ticks"], str(Time.from_ns(start+elapsed-3).ticks))
                for row in records:
                    self.assertEqual(row["host_ready_time_ticks"], str(Time.from_ns(start).ticks))
                    self.assertEqual(row["launch_gap_ticks"], "0")
