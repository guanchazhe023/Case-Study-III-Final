"""Differential tests of the Fast request worker's ISL dependency projection."""
from collections import Counter, defaultdict
from heapq import heapify
from random import Random
from types import SimpleNamespace as NS
from unittest import TestCase

from astermind.builder.config import SimulationConfig
from astermind.engine.clock import Time
from astermind.engine.comm.operator import CommunicationOperator
from astermind.engine.compute.fast_mode.live import LiveGraph
from astermind.engine.compute.fast_mode.relay import ActiveTransfers, CellTransfers, TransferPlan
from astermind.engine.network_host import DeviceRuntimeHost, DeviceCommunicationRuntime
from astermind.engine.request_driver import RequestDriver
from examples.native.compute_comm_matrix import scene


def dag(parents, remote):
    edges = [(i, *(deps + [-1, -1])[:2], deps[2:], -1, i) for i, deps in enumerate(parents)]
    return LiveGraph.compile(edges, remote)


def driver(host, network):
    runtime = RequestDriver.__new__(RequestDriver)
    runtime.sim = NS(network=network, _parent_waiters={}, cells={})
    runtime.host = host
    runtime.idle_windows = None
    runtime.transfers, runtime.ready, runtime.arrivals = {}, {}, {}
    runtime.heap, runtime.replies, runtime.counts = [], defaultdict(list), Counter()
    return runtime


class TransferTests(TestCase):
    def test_count_only_decode_preserves_first_output_and_fenced_counts(self):
        from astermind.engine.compute.offline.summary import _CountOnly
        from astermind.engine.compute.request_worker import RequestWorker
        worker = NS(group_outputs=True, outputs=[])
        for rid, start, ns in (("a", 0, 7), ("b", 2, 7), ("c", 3, 7), ("d", 1, 8)):
            RequestWorker._token_output(worker, NS(request_id=rid, token_start=start,
                                                produced_time_s=Time.from_ns(ns)))
        self.assertEqual(len(worker.outputs), 3)
        self.assertEqual(worker.outputs[1].count_request_ids, ["b", "c"])
        actions, first = [], []
        def push(at, priority, kind, payload):
            host.sequence += 1
            actions.append((host.sequence, payload))
        host = NS(sequence=0, push=push, log=_CountOnly())
        d = driver(host, None)
        d.sim.outputs = _CountOnly()
        d.sim._attempt_current = lambda rid, attempt: rid != "c"
        d.sim._output = first.append
        for output in worker.outputs:
            d._publish_output(output)
        self.assertEqual([x[0] for x in actions], [1, 2, 4])
        for _, action in actions:
            host.log.count += 1
            action()
        self.assertEqual(first, [worker.outputs[0]])
        self.assertEqual(d.sim.outputs.count, 2)
        self.assertEqual(host.log.count, 4)

    def test_repriced_edges_follow_maxima_and_decline_changed_dependencies(self):
        from astermind.engine.compute.fast_mode.transfer_costs import TransferCosts
        graph = dag([[], [], [0, 1], [2], [0, 3]], {2, 4})
        wires = {i: (i, ()) for i in (2, 4)}
        costs = (3, 3, None, 0, None)
        tape = TransferCosts.learn(TransferPlan, graph, costs, wires)
        self.assertIsNone(tape.evaluate((3, 4, None, 0, None)))
        graph = dag([[], [], [0], [2], [1, 3]], {2, 4})
        tape = TransferCosts.learn(TransferPlan, graph, (9, 5, None, 1, None), wires)
        self.assertIsNone(tape.evaluate((1, 5, None, 1, None)))
        rng = Random(23489)
        for _ in range(100):
            parents = [rng.sample(range(i), rng.randint(0, min(i, 4))) for i in range(65)]
            remote = set(rng.sample(range(65), 12))
            graph = dag(parents, remote)
            wires = {i: (i, ()) for i in remote}
            costs = tuple(None if i in remote else rng.randrange(10) for i in range(65))
            tape = TransferCosts.learn(TransferPlan, graph, costs, wires)
            for scale in (1, 1 << 78):
                current = tuple(None if x is None else x * scale for x in costs)
                self.assertEqual(tape.evaluate(current), TransferPlan.compile(graph, current, wires))
            current = tuple(None if x is None else 10-x for x in costs)
            result = tape.evaluate(current)
            if result is not None:
                self.assertEqual(result, TransferPlan.compile(graph, current, wires))

    def test_equivalent_to_full_dag_with_variable_service(self):
        rng = Random(2154)
        base = 2**78
        for _ in range(180):
            n = rng.randint(6, 100)
            parents = [rng.sample(range(i), rng.randint(0, min(i, 4))) for i in range(n)]
            remote = set(rng.sample(range(n), rng.randint(1, n)))
            costs = tuple(None if i in remote else rng.randrange(20) for i in range(n))
            plan = TransferPlan.compile(dag(parents, remote), costs, {i: (i, ()) for i in remote})
            self.assertIsNotNone(plan)
            for _ in range(3):
                elapsed, issued = [], {}
                durations = [rng.randrange(40) if i in remote else costs[i] for i in range(n)]
                for i, deps in enumerate(parents):
                    now = max((elapsed[j] for j in deps), default=base)
                    if i in remote:
                        issued[i] = now
                    elapsed.append(now + durations[i])
                active = ActiveTransfers(plan, "c", "c/main/step", "step", base)
                # Network replies may arrive in any causal order.
                while active.events:
                    tick, _, slot = active.events.pop(rng.randrange(len(active.events)))
                    heapify(active.events)
                    i = plan.descriptors[slot][0]
                    self.assertEqual(issued.pop(i), tick)
                    active.finish(slot, tick + durations[i])
                self.assertFalse(issued)
                self.assertEqual(active.remaining, 0)
                self.assertEqual(active.end, max(elapsed))

    def test_cold_projection_requires_an_ordered_transfer_chain(self):
        from astermind.engine.compute.fast_mode.programs import OperatorGraph
        def ordered(last):
            edges = ((0, -1, -1, (), -1, 0), (1, 0, -1, (), -1, 1),
                     (2, 0, -1, (), -1, 2), (3, 2, last, (), -1, 3))
            return OperatorGraph(edges, frozenset((1, 3)), ()).ordered_transfers()
        self.assertFalse(ordered(-1))
        self.assertTrue(ordered(1))

    def test_fifo_matches_suspended_walk_across_joins(self):
        rng = Random(774)
        for _ in range(100):
            n = 50
            deps = [rng.sample(range(i), rng.randint(0, min(i, 3))) for i in range(n)]
            remote = set(rng.sample(range(n), 13))
            graph = dag(deps, remote)
            plan = TransferPlan.compile(graph, (0,)*n, {i: (i, ()) for i in remote})
            pending = list(graph.counts)
            active = ActiveTransfers(plan, "c", "c/main/s", "s", 0)
            queue = list(graph.roots)
            waiting = []
            for step in range(len(remote) + 1):
                for i in queue:
                    if i in remote:
                        waiting.append(i)
                        continue
                    for j in graph.successors[i]:
                        pending[j] -= 1
                        if not pending[j]:
                            queue.append(j)
                ordered = sorted(active.events)
                self.assertEqual([plan.descriptors[k][0] for _, _, k in ordered], waiting)
                if not waiting:
                    break
                pick = rng.randrange(len(waiting))
                finished = waiting.pop(pick)
                active.events.remove(ordered[pick])
                heapify(active.events)
                active.finish(ordered[pick][2], 0)
                queue = []
                for j in graph.successors[finished]:
                    pending[j] -= 1
                    if not pending[j]:
                        queue.append(j)
            self.assertFalse(active.remaining)

    def test_cell_grants_end_before_competition_and_first_token(self):
        from astermind.engine.compute.fast_mode.grants import Grant, CellGrants
        worker = NS(outputs=[], starts=[], completed=[], failures=[], transport=NS(releases=[]))
        grants = CellGrants()
        # Third operation waits on both predecessors. A long local branch
        # remains the final sink even after the last transfer finishes.
        ops = [(3, (), 4, 30), (1, (), 2, 0), (0, ((1, 7),), 2, 0)]
        updates = {4: (ops, None, 0)}
        def grant(end=38, epoch=1, fresh=False, payload=None):
            value = Grant([], epoch, updates if fresh else {}, end)
            self.assertEqual(grants.begin(worker, value), [])
            return grants.accept(4, payload, "c/main/s", "s", 0, None)
        self.assertIsNone(grant(37, fresh=True))
        self.assertEqual(grant(), 37)
        self.assertEqual(grants.receipts, [(4, "c/main/s", "s", 0, 37)])
        # Shift the origin well past 64-bit ticks. Reusing the duration
        # must still test the exclusive bound for this occurrence.
        origin = 10**22
        grants.begin(worker, Grant([], 1, {}, origin+37))
        self.assertIsNone(grants.accept(4, None, "c/main/t", "t", origin, None))
        grants.begin(worker, Grant([], 1, {}, origin+38))
        self.assertEqual(grants.accept(4, None, "c/main/t", "t", origin, None), origin+37)
        worker.outputs = [NS(token_start=0)]
        self.assertIsNone(grant())
        worker.outputs = [NS(token_start=1)]
        self.assertEqual(grant(), 37)
        self.assertIsNone(grant(epoch=2))
        self.assertIsNone(grant(epoch=2, fresh=True, payload=object()))
        self.assertIsNone(grant(epoch=2))
        grants.begin(worker, [])
        self.assertIsNone(grants.accept(4, None, "c/main/s", "s", 0, None))

    def test_task_history_compacts_only_unambiguous_handles(self):
        from astermind.engine.compute.fast_mode.task_history import DeliveryPaths, UsedTasks
        used = UsedTasks({"c/main/s/other"})
        paths = DeliveryPaths({}, used)
        table = {None: ("a", "b"), ":layer/1/0": ("b", "a")}
        layout = NS(ids=list(table), paths=list(table.values()), by_name=table, distinct=True)
        self.assertFalse(used.insert("c/main/s", "c/main/s/s", "c/main/s/input/0", layout))
        self.assertTrue(used.insert("c/main/t", "c/main/t/t", "c/main/t/input/0", layout))
        self.assertFalse(used.insert("c/main/t", "c/main/t/t", "c/main/t/input/0", layout))
        self.assertIn("c/main/t/input/0", used)
        self.assertNotIn("c/main/t/x:layer/1/0", used)
        self.assertEqual(paths["c/main/t/t:layer/1/0"], ("b", "a"))
        used.add("kv")
        paths["kv"] = ("a", "c")
        self.assertEqual(set(used), {"kv", "c/main/s/other", "c/main/t/input/0", "c/main/t/t:layer/1/0"})
        self.assertEqual(len(paths), 3)

    def test_slot_replacement_and_step_rebinding(self):
        store = CellTransfers(capacity=32)
        graph = dag([[], [0]], {1})
        executor = NS(comm=NS(policy=None), cell_id="c",
                      _operator=lambda call, _, s: CommunicationOperator(
                          "send_recv", None, ("a","b"), 10, "payload", task_id=f"c/main/{s}/{call}"))
        for i in range(36):
            for step in ("x", "y"):
                name = step + ":send"
                schedule = NS(program=graph, services=(i, None), ids={1: name})
                tag, plan = store.prepare(schedule, executor, step, "main", None, {name:name})
                self.assertEqual(tag, i % 32)
                self.assertEqual(plan is None, step == "y")
        self.assertEqual(len(store.programs), 32)
        for price, expected in ((4, (4, None)), (36, 5), (4, (4, None))):
            schedule.services = (price, None)
            binding = store.prepare(schedule, executor, step, "main", None, {name:name})
            self.assertEqual(binding[0] if price == 36 else binding, expected)
        executor.comm.policy = NS(intra_mode="IntraSatelliteRoofline")
        self.assertIsNone(store.prepare(schedule, executor, step, "main", None, {}))

    def test_exclusive_limit_sibling_and_late_failure(self):
        pending = []
        host = NS(end=None, now=Time(), push=lambda *args, payload: pending.append(payload))
        submitted = []
        network = NS(communication_policy=NS(submit=lambda op, done, fail, task_id:
                                            submitted.append((task_id, done, fail))))
        d = driver(host, network)
        fields = ("send_recv", None, ("a","b"), 10, "payload", (), None, (), (), "c")
        plan = TransferPlan.compile(dag([[], [0], [0], [1]], {1, 2, 3}), (17, None, None, None),
                                    {i: (":"+str(i), fields) for i in (1, 2, 3)})
        d.transfers["c"] = ActiveTransfers(plan, "c", "c/main/s", "s", 0)
        d.ready["c"] = Time()
        self.assertTrue(d.advance(Time.from_ticks(17)))
        self.assertFalse(d.advance(Time.from_ticks(17)))
        self.assertFalse(pending)
        self.assertTrue(d.advance(Time.from_ticks(18)))
        host.now = Time.from_ticks(17)
        for run in pending:
            run()
        self.assertEqual([row[0] for row in submitted], ["c/main/s/s:1/-1","c/main/s/s:2/-1"])
        submitted[0][2]("failed")
        submitted[1][1](None)
        self.assertNotIn("c", d.transfers)
        self.assertEqual(d.replies["c"], [("c/main/s", 0, "failed")])

    def run_link(self, compete, projected):
        data = scene("DS03", compute_mode="fast_mode")
        data["requests"] = []
        data["physical"]["links"][-1]["capacity_schedule_ns"] = [(350, .25), (1800, 1.)]
        for cell in data["cells"]:
            cell.update(fast_link_contention=True)
        data["communication"].update(trace_service=True)
        cfg = SimulationConfig.model_validate(data)
        topology = cfg.topology()
        host = DeviceRuntimeHost(topology, cfg)
        network = DeviceCommunicationRuntime(host, topology)
        comm = network.communication_policy
        a, b = "satA-gpu-0", "satB-gpu-0"
        fields = ("all_reduce", "ring", (a,b), 16384, "per_rank_input", (), "sum", (), (), "c")
        try:
            if compete:
                for k in ("kv", "request_input"):
                    comm.submit_transfer(k, a, b, 64000, lambda: None, self.fail)
            if projected:
                comm.prepare_fast_frames()
                d = driver(host, network)
                plan = TransferPlan.compile(dag([[]], {0}), (None,), {0: (":op", fields)})
                d.transfers["c"] = ActiveTransfers(plan, "c", "c/main/s", "s", 0)
                d._grant_transfers("c", None)
            else:
                done = []
                name = "c/main/s/s:op"
                host.push(Time(), 31, "external_callback", payload=lambda: comm.submit(
                    CommunicationOperator(*fields, name), lambda _: done.append(host.now.ticks),
                    self.fail, task_id=name+"/-1"))
            host.run()
            end = d.replies["c"][0][1] if projected else done[0]
            self.assertFalse(comm.active or comm.flows or comm.tasks)
            return end, list(comm.trace)
        finally:
            network.close()
            host.close()

    def test_frame_templates_rebind_identity_and_live_usage(self):
        data = scene("DS03", compute_mode="fast_mode")
        data["requests"] = []
        for cell in data["cells"]:
            cell.update(fast_link_contention=True)
        cfg = SimulationConfig.model_validate(data)
        topology = cfg.topology()
        host = DeviceRuntimeHost(topology, cfg)
        network = DeviceCommunicationRuntime(host, topology)
        comm = network.communication_policy
        try:
            comm.prepare_fast_frames()
            frame = comm.fast_frame
            a, b = "satA-gpu-0", "satB-gpu-0"
            def submit(name, size):
                op = CommunicationOperator("send_recv", None, (a, b), size, "payload",
                                           cell_id="c", task_id=name)
                return frame.plan(comm.network, comm.policy, op, host.now, comm._refresh())
            x = submit("a", 4000)
            y = submit("b", 4000)
            self.assertIs(x.waves, y.waves)
            self.assertEqual(x.selection["task_id"], "a")
            self.assertEqual(y.selection["task_id"], "b")
            self.assertNotEqual(x.waves, submit("c", 4001).waves)
            def budget():
                routes = comm._refresh()
                route = routes.route(a, b, 4000)
                return comm.isl.budget(routes, route, 4000, comm.policy, comm.capacities)
            original = budget()
            demand = original["demand"]
            saved = original["tail"]
            original["tail"] = -1
            comm.isl.publish({"other": demand}, {"other": 1.})
            updated = budget()
            self.assertEqual(updated["tail"], saved)
            self.assertNotEqual(updated["link_version"], original["link_version"])
            self.assertTrue(all(v["active_flows"] == 1 for v in updated["link_state"].values()))
            self.assertEqual(len(frame.budgets), 1)
            comm.routes = None
            self.assertIsNot(x.waves, submit("d", 4000).waves)
            self.assertFalse(frame.budgets)
            for delay in (0, 1, 2.3, 1.00000000001, 1e-10, 1e9):
                now = Time.from_ticks(2**79)
                self.assertEqual(frame.deadline(now, delay), now + Time.from_ns(delay))
        finally:
            network.close()
            host.close()

    def run_chain(self, enabled, interrupt=None, trace=True, horizon=True, sinks=None, waves=False,
                  mixed=False, wait_for_route=False):
        from collections import deque
        from astermind.engine.compute.fast_mode.idle_windows import IdleWindows
        from astermind.engine.record_store import CompressedRecords
        data = scene("DS03", compute_mode="fast_mode")
        data["requests"] = []
        data["horizon_ns"] = 600_000_000_000 if horizon else None
        if mixed:
            data["physical"]["links"][-1]["capacity_schedule_ns"] = [(350, .25), (1800, 1.)]
        data["communication"].update(trace_service=trace)
        cfg = SimulationConfig.model_validate(data)
        topology = cfg.topology()
        host = DeviceRuntimeHost(topology, cfg)
        host.use_integer_keys()
        host.log = CompressedRecords(chunk_size=64)
        network = DeviceCommunicationRuntime(host, topology)
        comm = network.communication_policy
        if sinks:
            from astermind.engine.compute.offline.summary import _CountOnly
            host.log = _CountOnly()
            if sinks == 'both':
                comm.trace = _CountOnly()
        comm.loop.events = deque(maxlen=0)
        comm.prepare_fast_frames()
        d = driver(host, network)
        host.request_driver = d
        if waves:
            from astermind.engine.compute.fast_mode.wave_windows import WaveWindows
            comm.fast_frame.wave_windows = WaveWindows(d)
        a, b = "satA-gpu-0", "satB-gpu-0"
        ranks = (a,"satA-gpu-1",b,"satB-gpu-1") if mixed else (a,b)
        fields = ("all_reduce", "ring" if mixed else None, ranks, 16384, "per_rank_input", (), "sum", (), (), "c")
        n = 15
        plan = TransferPlan.compile(dag([[]]+[[i] for i in range(n-1)], set(range(n))),
                                    (None,)*n, {i: (":"+str(i), fields) for i in range(n)})
        d.transfers["c"] = ActiveTransfers(plan, "c", "c/main/s", "s", 0)
        d.ready["c"] = Time()
        if enabled:
            d.idle_windows = IdleWindows(comm)
        advance = d.advance
        completed = []
        def grant(boundary):
            if d.replies.get("c"):
                completed.append(d.replies.pop("c")[0])
                if len(completed) == 2:
                    d.ready.clear()
                    return False
                d.transfers["c"] = ActiveTransfers(plan, "c", "c/main/t", "t", host.now.ticks)
            return advance(boundary)
        d.advance = grant
        done = []
        if interrupt is not None:
            def inject():
                comm.submit_transfer("kv", a, b, 65536, lambda: done.append(host.now.ticks), self.fail)
            if wait_for_route:
                attempt = comm._attempt
                def offline(flow, initial_route=None):
                    if flow["task"] == "kv" and host.now.ticks < interrupt:
                        flow["state"] = "waiting"
                        return
                    return attempt(flow, initial_route)
                comm._attempt = offline
                inject()
                host.push(Time.from_ticks(interrupt), 0, "external_callback", payload=comm.network_changed)
            else:
                host.push(Time.from_ticks(interrupt), 31, "external_callback", payload=inject)
        try:
            host.run()
            if enabled:
                self.assertGreater(d.counts["isolated_isl_operations"], 0)
                self.assertLess(d.counts["isolated_isl_operations"], 2*n)
                if interrupt is None:
                    self.assertTrue(d.idle_windows.layouts)
            self.assertEqual(d.counts["isl_operations"], 2*n)
            if waves:
                self.assertGreater(d.counts["isolated_wave_prefixes"], 0)
                if mixed and interrupt is None:
                    self.assertGreater(d.counts["merged_collective_waves"], 0)
            self.assertFalse(comm.tasks or comm.active or comm.flows)
            self.assertEqual(bool(done), interrupt is not None)
            if sinks == 'both':
                self.assertEqual(list(comm.trace), [])
                rows = comm.trace.count
            else:
                rows = list(comm.trace)
                self.assertEqual(rows, list(comm.trace[:]))
                self.assertEqual(rows[-1], comm.trace[-1])
            return (rows, host.log.count if sinks else list(host.log), host.sequence, next(comm.loop._sequence),
                    completed, done, comm.generation, comm.serial, comm.isl.version,
                    comm.used_ids, comm.delivery_paths, comm.stats["rate_allocations"])
        finally:
            network.close()
            host.close()

    def test_isolated_runs_match_live_with_and_without_kv_interrupt(self):
        live = self.run_chain(False)
        self.assertEqual(live, self.run_chain(True))
        times = [int(r["time_ticks"]) for r in live[0] if r["kind"] == "comm_plan"]
        for tick in (times[4], times[6]+1, times[9]-1, times[20]+1):
            with self.subTest(tick=tick):
                expected = self.run_chain(False, tick)
                self.assertEqual(expected, self.run_chain(True, tick))
        self.assertEqual(self.run_chain(True, trace=False, horizon=False),
                         self.run_chain(False, trace=False, horizon=False))

    def test_route_wait_rejoins_competition_on_network_update(self):
        times = [int(r["time_ticks"]) for r in self.run_chain(False)[0] if r["kind"] == "comm_plan"]
        for tick in (times[18], times[20]+1):
            with self.subTest(tick=tick):
                expected = self.run_chain(False, tick, wait_for_route=True)
                self.assertEqual(expected, self.run_chain(True, tick, wait_for_route=True))
                self.assertEqual((len(expected[0]), len(expected[1]), *expected[2:]),
                                 self.run_chain(False, tick, sinks="both", waves=True, wait_for_route=True))

    def test_summary_retains_live_counts_and_competition(self):
        live = self.run_chain(False)
        tick = [int(r["time_ticks"]) for r in live[0] if r["kind"] == "comm_plan"][6] + 1
        for interrupt in (None, tick):
            expected = self.run_chain(False, interrupt)
            for sinks in ("host", "both"):
                with self.subTest(interrupt=interrupt, sinks=sinks):
                    rows = len(expected[0]) if sinks == "both" else expected[0]
                    self.assertEqual((rows, len(expected[1]), *expected[2:]),
                                     self.run_chain(True, interrupt, sinks=sinks))

    def test_competes_with_request_and_kv_under_link_updates(self):
        reference = self.run_link(True, False)
        self.assertEqual(self.run_link(True, True), reference)
        self.assertGreater(reference[0], self.run_link(False, True)[0])

    def run_shared_collectives(self, optimized, refresh=None, cancel=False, outage=None):
        """Overlapping ring operations, a request upload and a KV transfer."""
        from astermind.engine.compute.fast_mode.wave_windows import WaveWindows
        from astermind.engine.compute.offline.summary import _CountOnly
        from collections import deque

        data = scene("DS03", compute_mode="fast_mode")
        data["requests"] = []
        data["communication"].update(trace_service=True)
        if outage:
            data["physical"]["links"][-1]["capacity_schedule_ns"] = [(outage, 0.), (outage + 600, 1.)]
        cfg = SimulationConfig.model_validate(data)
        topology = cfg.topology()
        host = DeviceRuntimeHost(topology, cfg)
        host.use_integer_keys()
        host.log = _CountOnly()
        network = DeviceCommunicationRuntime(host, topology)
        comm = network.communication_policy
        comm.loop.events = deque(maxlen=0)
        d = host.request_driver = driver(host, network)
        if optimized:
            comm.trace = _CountOnly()
            comm.prepare_fast_frames()
            comm.fast_frame.wave_windows = windows = WaveWindows(d)
        a, b = "satA-gpu-0", "satB-gpu-0"
        ranks = (a, "satA-gpu-1", b, "satB-gpu-1")
        fields = ("all_reduce", "ring", ranks, 4096, "per_rank_input", (), "sum", (), (), "c")
        done = []
        def issue(label):
            op = CommunicationOperator(*fields, label)
            comm.submit(op, lambda _: done.append((label, host.now.ticks)),
                        lambda err: done.append((err.reason, host.now.ticks)), task_id=label)
        def inject(label):
            comm.submit_transfer(label, a, b, 12000, lambda: done.append((label, host.now.ticks)), self.fail)
        for ns, label in ((0, "warm"), (40000, "alpha"), (40400, "beta"), (80000, "gamma")):
            host.push(Time.from_ns(ns), 31, "external_callback", payload=lambda k=label: issue(k))
        for ns, label in ((40000, "upload"), (44100, "kv")):
            host.push(Time.from_ns(ns), 31, "external_callback", payload=lambda k=label: inject(k))
        if refresh is not None:
            def update():
                if optimized:
                    self.assertTrue(windows.pending)
                if cancel:
                    comm.cancel("gamma")
                else:
                    comm.network_changed()
            host.push(Time.from_ticks(refresh), 0, "external_callback", payload=update)
        try:
            host.run()
            if optimized:
                self.assertGreater(d.counts["inlined_wave_prefixes"], 0)
                self.assertFalse(windows.pending)
            self.assertFalse(comm.active or comm.tasks or comm.flows or comm.isl.usage)
            self.assertGreater(comm.stats["peak_active_flows"], 2)
            self.assertEqual(comm.loop.pending_count, 0)
            return (comm.trace.count if optimized else len(comm.trace), host.log.count, host.sequence,
                    next(comm.loop._sequence), done, comm.generation, comm.serial, comm.isl.version,
                    comm.used_ids, comm.delivery_paths, comm.stats["peak_active_flows"],
                    comm.stats["rate_allocations"], comm.stats["retries"])
        finally:
            network.close()
            host.close()

    def test_finite_network_can_stop_at_last_delivery_with_ties(self):
        data = scene("DS03", compute_mode="fast_mode")
        data.update(requests=[], horizon_ns=100000)
        cfg = SimulationConfig.model_validate(data)
        host = DeviceRuntimeHost(cfg.topology(), cfg)
        self.addCleanup(host.close)
        host.use_integer_keys()
        done = []
        for at in (100, 250, 250, 900):
            host.push(Time.from_ns(at), 31, "external_callback", payload=lambda at=at: done.append(at))
        host.run(stop_when=lambda: len(done) >= 2)
        self.assertEqual(done, [100, 250, 250])
        self.assertEqual(host.now, Time.from_ns(250))

    def test_summary_horizon_preserves_live_failures_and_fifo(self):
        from collections import deque
        from astermind.engine.compute.fast_mode.wave_windows import WaveWindows
        from astermind.engine.compute.offline.summary import _CountOnly

        def measure(compact):
            data = scene("DS03", compute_mode="fast_mode")
            data.update(requests=[], horizon_ns=100000)
            cfg = SimulationConfig.model_validate(data)
            topology = cfg.topology()
            host = DeviceRuntimeHost(topology, cfg)
            host.use_integer_keys()
            host.log = _CountOnly()
            network = DeviceCommunicationRuntime(host, topology)
            comm = network.communication_policy
            comm.loop.events = deque(maxlen=0)
            comm.trace = _CountOnly()
            comm.prepare_fast_frames()
            d = host.request_driver = driver(host, network)
            if compact:
                comm.fast_frame.wave_windows = windows = WaveWindows(d)
            order = []
            def send(label, size, deadline=None):
                def failed(error):
                    event = comm.loop.current_event
                    order.append((label, error.reason, event.sequence, event.priority, host.now.ticks))
                comm.submit_transfer(label, "satA-gpu-0", "satB-gpu-0", size,
                                     lambda: order.append((label, "ok")), failed, deadline_s=deadline)
            try:
                # A zero-byte acknowledgement is independent of startup
                # latency and completes at the current tick.
                send("early", 0)
                send("left", 10000000)
                host.push(host.end, 130, "external_callback", payload=lambda: order.append(("middle",)))
                send("right", 10000000)
                send("explicit", 10000000, Time.from_ns(50000))
                if compact:
                    self.assertEqual(windows.cleanup.reserved, 3)
                    self.assertEqual(sum(q[1] == 130 for q in host.heap), 2)
                host.run()
                self.assertEqual([x[0] for x in order], ["early", "explicit", "left", "middle", "right"])
                self.assertEqual(order[0], ("early", "ok"))
                self.assertEqual([order[i][3] for i in (1, 2, 4)], [0, 100, 100])
                self.assertFalse(comm.tasks or comm.active or comm.flows)
                if compact:
                    self.assertFalse(windows.cleanup.reserved)
                return (order, host.log.count, host.sequence, next(comm.loop._sequence),
                        comm.loop.pending_count, comm.trace.count, comm.generation)
            finally:
                network.close()
                host.close()
        self.assertEqual(measure(False), measure(True))

    def test_interleaved_waves_match_full_allocator_across_interruptions(self):
        expected = self.run_shared_collectives(False)
        self.assertEqual(self.run_shared_collectives(True), expected)
        # At the last arrival and one tick earlier, the last wave is still
        # in flight. Test both restoration to native flows and cancellation.
        finish = dict(expected[4])["gamma"]
        for tick in (finish - 1, finish):
            for cancel in (False, True):
                with self.subTest(tick=tick, cancel=cancel):
                    self.assertEqual(self.run_shared_collectives(False, tick, cancel),
                                     self.run_shared_collectives(True, tick, cancel))
        cut = finish // 10**9 - 100
        lost = self.run_shared_collectives(False, outage=cut)
        self.assertGreater(lost[-1], 0)
        self.assertEqual(lost, self.run_shared_collectives(True, outage=cut))

    def test_wave_serialization_preserves_competition_and_tail_arrivals(self):
        rows = self.run_chain(False)[0]
        # Inject new traffic at admission, during serialization and in flight.
        by_kind = {k: [int(r["time_ticks"]) for r in rows if r["kind"] == k]
                   for k in ("admit", "p2p_complete")}
        tick = by_kind["admit"][13]
        for interrupt in (None, tick, tick+1, by_kind["p2p_complete"][13]-1):
            with self.subTest(interrupt=interrupt):
                expected = self.run_chain(False, interrupt, sinks="both")
                self.assertEqual(expected, self.run_chain(False, interrupt, sinks="both", waves=True))

    def test_mixed_wave_across_capacity_changes(self):
        for trace in (True, False):
            options = dict(trace=trace, mixed=True, sinks="both", interrupt=Time.from_ns(7000).ticks)
            self.assertEqual(self.run_chain(False, **options),
                             self.run_chain(False, waves=True, **options))

    def test_coarse_collective_stops_before_external_release(self):
        options = dict(mixed=True, sinks="both")
        self.assertEqual(self.run_chain(False, **options),
                         self.run_chain(False, waves=True, **options))
        rows = self.run_chain(False, mixed=True)[0]
        # Late enough to have a calibrated suffix on the current frame.
        arrivals = [int(r["time_ticks"]) for r in rows if r["kind"] == "p2p_complete"]
        for tick in sorted(set(arrivals[-42:]))[::5]:
            for offset in (-1, 0, 1):
                with self.subTest(tick=tick, offset=offset):
                    options["interrupt"] = tick + offset
                    self.assertEqual(self.run_chain(False, **options),
                                     self.run_chain(False, waves=True, **options))
