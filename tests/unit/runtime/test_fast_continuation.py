"""Independent ISL contention domains survive per-token scheduling."""
from unittest import TestCase
from unittest.mock import Mock, patch

from astermind.common.bootstrap import activate

activate()

from astermind.builder.config import SimulationConfig
from astermind.engine.comm.operator import CommunicationOperator
from astermind.engine.compute.fast_mode.cell_isl import CellISL, project
from astermind.engine.compute.request_worker import LocalQueue, RequestWorker
from astermind.engine.network_host import DeviceRuntimeHost, DeviceCommunicationRuntime
from examples.native.compute_comm_matrix import scene


class ContinuationTests(TestCase):
    def test_legacy_switches_cannot_enable_operator_approximations(self):
        from scripts.run_fast_offline import describe_run

        data = scene("DS03", compute_mode="fast_mode")
        data.update(requests=[], compute_placement="cell", timeline_granularity="request",
                    fast_approximate_decode=True, fast_approximate_prefill=True)
        settings = describe_run(SimulationConfig.model_validate(data))
        self.assertFalse(settings["fast_approximate_decode"])
        self.assertFalse(settings["fast_approximate_prefill"])
        self.assertTrue(any("Decode folding" in text for text in settings["warnings"]))

    def test_each_completion_returns_to_the_scheduler(self):
        worker = RequestWorker.__new__(RequestWorker)
        worker.completed, worker.failures = [], []
        worker._closed = worker._dispatch_pending = False
        worker._requests, worker._completed, worker._failed = {"r": object()}, {}, {}
        worker._native_fast_plan = True
        worker._dispatch = Mock()
        for n in range(1, 5):
            worker._continue_batch()
            self.assertEqual(worker._dispatch.call_count, n)
            worker._dispatch.assert_called_with(continuing=True)
        worker.completed.append("r")
        worker._continue_batch()
        self.assertEqual(worker._dispatch.call_count, 4)

    def test_two_inference_domains_compete_only_with_their_own_flows(self):
        from pickle import loads, dumps
        data = scene("DS03", compute_mode="fast_mode")
        data["requests"] = []
        cfg = SimulationConfig.model_validate(data)
        topology = cfg.topology()
        host = DeviceRuntimeHost(topology, cfg)
        network = DeviceCommunicationRuntime(host, topology)
        try:
            main = network.communication_policy
            a, b = "satA-gpu-0", "satB-gpu-0"
            routes = main._refresh()
            packet = dumps(project(routes, (a, b)))
            from astermind.engine.compute.fast_mode.relay import transfer_fields
            private = CellISL(LocalQueue(), main.policy, None)
            private.refresh(loads(packet))
            for pair in ((a, b), (b, a)):
                with patch.object(private, "_probe", wraps=private._probe) as probe:
                    for n in (1, 127, 1536, 8192, 1_952_736, 10_000_000):
                        fields = transfer_fields(CommunicationOperator(
                            "send_recv", None, pair, n, "payload", cell_id="c"))
                        self.assertEqual(private.measure(fields), CellISL._probe(private, fields))
                    self.assertEqual(probe.call_count, 1)
            self.assertFalse(private.runtime.tasks or private.runtime.isl.usage)
            private.refresh(loads(packet))
            self.assertFalse(private.point_paths)
            def run(n):
                loop = LocalQueue()
                cell = CellISL(loop, main.policy, None)
                cell.refresh(loads(packet))
                self.assertEqual(cell.router.route(a, b, 1), routes.route(a, b, 1))
                result = []
                for i in range(n):
                    op = CommunicationOperator("send_recv", None, (a,b), 10000000, "payload",
                                               cell_id="c", task_id=str(i))
                    cell.submit(op, lambda _: result.append(loop.now_s.ticks), self.fail, str(i))
                loop.run_before(None, lambda: False)
                self.assertFalse(cell.runtime.isl.usage or cell.runtime.tasks)
                self.assertEqual(len(result), n)
                return max(result)
            one = run(1)
            self.assertGreater(run(2), one)
            self.assertEqual(run(1), one)
            self.assertFalse(main.tasks or main.isl.usage or main.used_ids)
        finally:
            network.close()
            host.close()
