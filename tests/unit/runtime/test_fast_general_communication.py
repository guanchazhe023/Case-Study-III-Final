"""Differential checks at the shared communication boundary, without vLLM."""
import ctypes
import random
from dataclasses import asdict
from unittest import TestCase

from astermind.builder.config import SimulationConfig
from astermind.engine.comm.flow_allocator import FlowAllocator
from astermind.engine.comm.operator import CommunicationOperator as Op
from astermind.engine.comm.task import CommunicationTask
from astermind.engine.network_host import DeviceRuntimeHost, DeviceCommunicationRuntime
from examples.native.compute_comm_matrix import scene


def dense_rates(allocator, demands, capacities):
    """Original packing order, same native progressive-filling implementation."""
    if not demands:
        return {}
    keys = list(dict.fromkeys(k for d in demands.values() for k in d))
    def pack(values):
        return (ctypes.c_double * len(values))(*values)
    result = pack([0.] * len(demands))
    status = allocator.lib.comm_allocate(len(demands), len(keys),
        pack([capacities[k] for k in keys]),
        pack([d.get(k, 0.) for d in demands.values() for k in keys]), result)
    if status:
        raise RuntimeError(status)
    return dict(zip(demands, result))


class GeneralCommunicationTests(TestCase):
    def test_sparse_reallocation_preserves_flow_and_resource_order(self):
        from astermind.engine.comm.fast_allocation import PathAllocation
        from astermind.engine.comm.isl_service import ISLService
        rng = random.Random(1841)
        allocator = FlowAllocator()
        table = PathAllocation(allocator)
        link = ISLService()
        keys = [("link", j) for j in range(77)]
        def paths(n):
            return [{k: rng.choice([.5, 1., 1.05, rng.random()+1.])
                     for k in rng.sample(keys, rng.randint(1, 8))} for _ in range(n)]
        base = paths(181)
        for step in range(18):
            order = rng.sample(base, 123) + paths(37)
            order.extend([order[7], order[4]])
            demands = dict(enumerate(order))
            caps = {k: rng.choice([0., .25, 10., rng.random()*10])
                    for k in dict.fromkeys(k for path in order for k in path)}
            expected = dense_rates(allocator, demands, caps)
            link.publish(demands, expected)
            rates, usage = table.solve(demands, caps)
            self.assertEqual(list(rates.items()), list(expected.items()))
            self.assertEqual(list(usage.items()), list(link.usage.items()))
        self.assertIsNone(table.solve({42: {keys[0]: 1.}}, {}))
        self.assertEqual(table.solve({42: {keys[1]: 1.}}, {keys[1]: 8.})[0], {42: 8.})

    def test_resource_order_and_floating_point_identity(self):
        rng = random.Random(431)
        allocator = FlowAllocator()
        for n, m in ((1, 1), (4, 3), (9, 17), (32, 80), (128, 300)):
            for _ in range(10):
                keys = [("pool", str(i)) for i in range(m)]
                caps = {k: rng.choice([0., .25, 2.7, 25., rng.random()*80]) for k in keys}
                demands = {f"f{i}": {k:rng.choice([1., 1.12, 2., rng.random()+.1])
                             for k in rng.sample(keys, rng.randint(1, min(20,m)))} for i in range(n)}
                expected = dense_rates(allocator, demands, caps)
                self.assertEqual(list(allocator.rates(demands, caps).items()), list(expected.items()))

    def run_traffic(self, card, reference, trace, *, fast=False, count_only=False):
        data = scene("DS03", compute_mode="fast_mode")
        data["requests"] = []
        data["physical"]["links"][-1]["capacity_schedule_ns"] = [(350,.25),(1800,1.)]
        for cell in data["cells"]:
            cell.update(hardware_id=card, hardware=f"configs/hardware/{card}.yaml",
                        fast_link_contention=True)
        data["communication"].update(default_hardware_id=card, trace_service=trace)
        config = SimulationConfig.model_validate(data)
        topology = config.topology()
        host = DeviceRuntimeHost(topology, config)
        network = DeviceCommunicationRuntime(host, topology)
        comm = network.communication_policy
        self.assertTrue(comm.shared_bandwidth)
        done = []
        if reference:
            comm.allocator.rates = lambda d,c: dense_rates(comm.allocator, d, c)
        if fast:
            comm.prepare_fast_frames()
        if count_only:
            from astermind.engine.compute.offline.summary import _CountOnly
            comm.trace = _CountOnly()
        a, b, c, d = ranks = ("satA-gpu-0","satA-gpu-1","satB-gpu-0","satB-gpu-1")
        ops = [
            Op("send_recv", None, (a,c), 32000,"payload"),
            Op("all_reduce","ring",(b,d),16384,"per_rank_input",reduction="sum"),
            Op("all_gather","ring",(a,b),2048,"per_rank_input"),
            Op("all_reduce","ring",ranks,32768,"per_rank_input",reduction="sum"),
        ]
        for x,y in ((2048,45056),(8192,0)):
            matrix = ((0,0,x,0),(0,0,0,y),(0,0,0,0),(0,0,x,0))
            ops.append(Op("all_to_all","pairwise",ranks,2*x+y,"aggregate_input",
                          traffic_matrix_bytes=matrix))
        try:
            comm.submit_transfer("input",a,c,64000,lambda:done.append(("input",host.now.ticks)),self.fail)
            for i, op in enumerate(ops):
                if reference:
                    op = CommunicationTask(**asdict(op))
                comm.submit(op, lambda result,i=i:done.append((i,host.now.ticks,result)), self.fail)
            host.run()
            self.assertEqual(len(done), 1+len(ops))
            self.assertGreaterEqual(comm.stats["peak_active_flows"], 3)
            self.assertFalse(comm.active or comm.flows or comm.tasks)
            return done, comm.trace.count if count_only else list(comm.trace)
        finally:
            network.close()
            host.close()

    def test_pp_tp_ep_and_input_on_a_shared_link(self):
        for card in ("nvidia_h200","nvidia_a800","metax_c500","ascend_910b"):
            with self.subTest(card=card):
                expected = self.run_traffic(card, True, True)
                self.assertEqual(self.run_traffic(card, False, True), expected)
                self.assertEqual(self.run_traffic(card, False, False)[0], expected[0])
                self.assertEqual(self.run_traffic(card, False, True, fast=True), expected)
                self.assertEqual(self.run_traffic(card, False, True, fast=True, count_only=True),
                                 (expected[0], len(expected[1])))

