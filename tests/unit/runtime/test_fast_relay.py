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

    def run_chain(self, enabled, interrupt=None, trace=True, horizon=True):
        from collections import deque
        from astermind.engine.compute.fast_mode.idle_windows import IdleWindows
        from astermind.engine.record_store import CompressedRecords
        data = scene("DS03", compute_mode="fast_mode")
        data["requests"] = []
        data["horizon_ns"] = 600_000_000_000 if horizon else None
        data["communication"].update(trace_service=trace)
        cfg = SimulationConfig.model_validate(data)
        topology = cfg.topology()
        host = DeviceRuntimeHost(topology, cfg)
        host.use_integer_keys()
        host.log = CompressedRecords(chunk_size=64)
        network = DeviceCommunicationRuntime(host, topology)
        comm = network.communication_policy
        comm.loop.events = deque(maxlen=0)
        comm.prepare_fast_frames()
        d = driver(host, network)
        host.request_driver = d
        a, b = "satA-gpu-0", "satB-gpu-0"
        fields = ("all_reduce", None, (a,b), 16384, "per_rank_input", (), "sum", (), (), "c")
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
            host.push(Time.from_ticks(interrupt), 31, "external_callback", payload=inject)
        try:
            host.run()
            if enabled:
                self.assertGreater(d.counts["isolated_isl_operations"], 0)
                self.assertLess(d.counts["isolated_isl_operations"], 2*n)
                if interrupt is None:
                    self.assertTrue(d.idle_windows.layouts)
            self.assertEqual(d.counts["isl_operations"], 2*n)
            self.assertFalse(comm.tasks or comm.active or comm.flows)
            self.assertEqual(bool(done), interrupt is not None)
            rows = list(comm.trace)
            self.assertEqual(rows, list(comm.trace[:]))
            self.assertEqual(rows[-1], comm.trace[-1])
            return (rows, list(host.log), host.sequence, next(comm.loop._sequence),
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

    def test_competes_with_request_and_kv_under_link_updates(self):
        reference = self.run_link(True, False)
        self.assertEqual(self.run_link(True, True), reference)
        self.assertGreater(reference[0], self.run_link(False, True)[0])
