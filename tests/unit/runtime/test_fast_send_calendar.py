"""Verify the multi-Cell send calendar against the live shared allocator."""
from collections import deque
from unittest import TestCase

from astermind.builder.config import SimulationConfig
from astermind.engine.clock import Time
from astermind.engine.compute.fast_mode.idle_windows import IdleWindows
from astermind.engine.compute.fast_mode.relay import ActiveTransfers, TransferPlan
from astermind.engine.compute.fast_mode.wave_windows import WaveWindows
from astermind.engine.compute.offline.summary import _CountOnly
from astermind.engine.network_host import DeviceCommunicationRuntime, DeviceRuntimeHost
from examples.native.compute_comm_matrix import scene
from tests.unit.runtime.test_fast_relay import dag, driver


class SendCalendarTests(TestCase):
    def test_only_independent_sends_can_skip_internal_overlaps(self):
        from types import SimpleNamespace as NS
        import numpy as np
        from astermind.engine.compute.fast_mode.send_calendar import safe_cut
        def lane(starts):
            cal = NS(starts=starts, slots=[1, 2, 3], arrivals=[t+10 for t in starts],
                     samples=[NS(ticks=2)]*3,
                     sends=np.array([starts, [t+2 for t in starts]], dtype=np.int64))
            return NS(calendar=cal, first=0, shift=0, slot=1)
        lanes = [lane([0, 10, 20]), lane([1, 11, 22])]
        self.assertIsNone(safe_cut(lanes, 100, independent=False))
        self.assertEqual(safe_cut(lanes, 100, independent=True), 29)
        self.assertEqual(safe_cut(lanes, 19, independent=True), 18)
        self.assertIsNone(safe_cut(lanes, 11, independent=True))
        self.assertIsNone(safe_cut(lanes, 100, independent=True, max_concurrent=1))
        self.assertEqual(safe_cut(lanes, 100, independent=True, max_concurrent=2), 29)
        # Equal end/start ticks count as overlapping. Ignore the much
        # longer propagation tails of the two previous rounds.
        lanes = [lane([0, 10, 20]), lane([3, 13, 22])]
        self.assertEqual(safe_cut(lanes, 100, independent=True, max_concurrent=1), 19)
        lanes = [lane([0, 10, 20]), lane([3, 13, 23])]
        self.assertEqual(safe_cut(lanes, 100, independent=True, max_concurrent=1), 29)

    def test_separate_links_can_share_a_capacity_gate(self):
        from types import SimpleNamespace as NS
        from astermind.engine.compute.fast_mode.send_calendar import separate_pools
        def lane(*keys):
            return NS(calendar=NS(resources=frozenset(keys), peak=2))
        a, b, gate = ("link", "a"), ("link", "b"), ("pool", "bus")
        self.assertTrue(separate_pools([lane(a), lane(b)], 4))
        self.assertFalse(separate_pools([lane(a, gate), lane(b, gate)], 4))
        self.assertFalse(separate_pools([lane(a), lane(b)], 3))
        self.assertFalse(separate_pools([lane(a), lane()], 4))

    def test_calendar_repricing_reconstructs_all_integer_intervals(self):
        from dataclasses import replace
        from types import SimpleNamespace as NS
        from astermind.engine.compute.fast_mode.send_calendar import compile_calendar
        from astermind.engine.compute.fast_mode.relay import CellTransfers, TransferUpdate
        waves = tuple([(i, 5)] for i in range(3))
        frame = NS(known_collective=lambda fields: NS(waves=waves, local_runtime=None, startup_ns=0))
        samples = {id(w): (w, NS(ticks=i+1, pending=((10+i, ()),), delivered=(),
                                 callbacks=1, records=3, allocations=1, peak=1, links=2))
                   for i, w in enumerate(waves)}
        ops = (None,) + tuple((f":op{i}", (), 0) for i in range(4))
        def chain(gaps):
            return TransferPlan(ops, tuple(((i+1, gap),) for i, gap in enumerate(gaps)) + ((),),
                                (0, 1, 1, 1, 1), (0, 0, 0, 0, 1))
        store = CellTransfers(capacity=1)
        plan = chain((0, 9, 3, 6))
        self.assertIs(store.encode(0, plan), plan)
        cal = compile_calendar(plan, frame, samples)
        for gaps in [(7, 1 << 56, 0, 17), (3, 8, 4, 2), (0, 0, 0, 0)]:
            current = chain(gaps)
            packet = store.encode(0, current)
            self.assertIsInstance(packet, TransferUpdate)
            self.assertEqual(packet.expand(plan), current)
            plan = packet.expand(plan)
            cal = cal.reprice(plan)
            expected = compile_calendar(plan, frame, samples)
            self.assertEqual(cal.starts, expected.starts)
            self.assertEqual(cal.arrivals, expected.arrivals)
            self.assertEqual(cal.sends.tolist(), expected.sends.tolist())
        self.assertIsNone(cal.reprice(chain((1, 1 << 62, 0, 0))))
        self.assertIsNone(cal.reprice(chain((0, 0, -1, 0))))
        changed = replace(plan, descriptors=ops[:-1] + ((":op3", ("different",), 0),))
        self.assertIsNone(cal.reprice(changed))
        self.assertIs(store.encode(1, changed), changed)

    def replay(self, optimized, *, gap_ns=350000, interrupt=None, outage=None, trace=True, approx=False):
        data = scene("DS03", compute_mode="fast_mode")
        data["requests"] = []
        data["communication"]["trace_service"] = trace
        link = data["physical"]["links"][-1]
        link["latency_ns"] = 1_000_000
        if outage is not None:
            link["capacity_schedule_ns"] = [(outage, 0.), (outage+10000, 1.)]
        cfg = SimulationConfig.model_validate(data)
        topology = cfg.topology()
        host = DeviceRuntimeHost(topology, cfg)
        self.addCleanup(host.close)
        host.use_integer_keys()
        host.log = _CountOnly()
        network = DeviceCommunicationRuntime(host, topology)
        self.addCleanup(network.close)
        comm = network.communication_policy
        comm.loop.events = deque(maxlen=0)
        d = host.request_driver = driver(host, network)
        d.sim.config = cfg.model_copy(update={"fast_approximate_decode": approx})
        if optimized:
            comm.trace = _CountOnly()
            comm.prepare_fast_frames()
            d.idle_windows = IdleWindows(comm)
            comm.fast_frame.wave_windows = WaveWindows(d)

        completed = []
        n = 26
        for i, key in enumerate(("a", "b")):
            ranks = (f"satA-gpu-{i}", f"satB-gpu-{i}")
            fields = ("all_reduce", "ring", ranks, 4096, "per_rank_input", (), "sum", (), (), key)
            graph = dag([[]] + [[j] for j in range(n-1)], set(range(n)))
            plan = TransferPlan.compile(graph, (None,)*n, {j: (":"+str(j), fields) for j in range(n)})
            d.ready[key] = Time.from_ns(gap_ns*i)
            d.transfers[key] = ActiveTransfers(plan, key, key+"/main/s", "s", d.ready[key].ticks)

        advance = d.advance

        def dispatch(bound):
            for key in list(d.replies):
                completed.extend(d.replies.pop(key))
                d.ready.pop(key)
            return advance(bound)
        d.advance = dispatch
        if interrupt is not None:
            def upload():
                comm.submit_transfer("kv", "satA-gpu-0", "satB-gpu-0", 120000,
                                     lambda: completed.append(("kv", host.now.ticks)), self.fail)
            host.push(Time.from_ticks(interrupt), 31, "external_callback", payload=upload)
        host.run()
        self.assertFalse(comm.tasks or comm.flows or comm.active or comm.isl.usage)
        self.assertEqual(d.counts["isl_operations"], 2*n)
        if optimized:
            self.assertFalse(comm.fast_frame.wave_windows.pending)
        state = (completed, host.log.count, host.sequence, next(comm.loop._sequence),
                 comm.loop.pending_count, comm.generation, comm.serial, comm.isl.version,
                 set(comm.used_ids), dict(comm.delivery_paths), comm.stats["rate_allocations"],
                 comm.stats["retries"], comm.stats["peak_active_flows"], comm.stats["max_path_links"],
                 comm.trace.count if optimized else len(comm.trace))
        return state, d.counts, comm.trace

    def test_completed_history_shares_only_equal_contiguous_paths(self):
        from types import SimpleNamespace
        from astermind.engine.compute.fast_mode.task_history import UsedTasks, DeliveryPaths

        used = UsedTasks({"application"})
        paths = DeliveryPaths({"application": ("g", "a")}, used)
        plan = SimpleNamespace(descriptors=(None, (":op", (), 0)))
        expected = dict(paths)
        for step in ("0", "1", "2", "3", "5", "4", "07", "other"):
            handle = "sat/main/t:" + step
            prefix = handle + "/t:" + step
            entry = handle + "/input/0"
            name = prefix + ":op/0"
            replica = SimpleNamespace(handle=handle, plan=plan, prefix=prefix,
                                      entry=SimpleNamespace(task_id=entry))
            used.update([name, entry])
            paths[entry] = expected[entry] = ("a", "b")
            paths[name] = expected[name] = ("a", "c" if step == "2" else "d")
            used.fold(replica, paths.live)
            self.assertEqual(dict(paths), expected)
            self.assertEqual(set(used), set(expected))
            self.assertEqual(len(used), len(expected))
            self.assertEqual(used.live, {"application"})
            self.assertIn(name, used)
        self.assertEqual(used.runs.series["sat/main/t"][1], [1, 2, 3, 5])
        self.assertNotIn("sat/main/t:7/t:7:op/0", used)
        self.assertNotIn("sat/main/t:01/t:01:op/0", used)
        self.assertEqual(len(used.runs.ordinary), 3)

    def test_exact_boundaries(self):
        baseline, _, rows = self.replay(False)
        optimized, counts, _ = self.replay(True)
        self.assertEqual(baseline, optimized)
        self.assertGreater(counts["calendar_sends"], 0, counts)
        tick = [int(r["time_ticks"]) for r in rows if r["kind"] == "admit"][100]
        for point in (tick-1, tick, tick+1):
            with self.subTest(point=point):
                live, _, _ = self.replay(False, interrupt=point)
                compact, counts, _ = self.replay(True, interrupt=point)
                self.assertEqual(live, compact)
                self.assertGreater(counts["calendar_sends"], 0)
        arrival = [int(r["time_ticks"]) for r in rows if r["kind"] == "p2p_complete"][100]
        cut = arrival//10**9-5000
        live, _, _ = self.replay(False, outage=cut)
        compact, counts, _ = self.replay(True, outage=cut)
        self.assertEqual(live, compact)
        self.assertGreater(live[11], 0)
        self.assertGreater(counts["calendar_sends"], 0)

    def test_colliding_sends_still_compete(self):
        for gap in (0, 1, 500000):
            with self.subTest(gap=gap):
                live, _, _ = self.replay(False, gap_ns=gap, trace=False)
                compact, _, _ = self.replay(True, gap_ns=gap, trace=False)
                self.assertEqual(live, compact)
                approx, counts, _ = self.replay(True, gap_ns=gap, trace=False, approx=True)
                self.assertEqual(live, approx)
                self.assertEqual(counts["independent_pool_windows"], 0)
