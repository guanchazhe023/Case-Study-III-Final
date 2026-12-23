"""Boundary tests for the Fast offline path; no model downloads or simulators."""
from pathlib import Path
import pickle
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

from astermind.common.bootstrap import activate
activate()
from astermind.engine.clock import Time
from astermind.engine.events import _EventEngine
from astermind.engine.timeline import GlobalTimeline
from astermind.engine.comm.legacy_orbital_routes import OrbitalHopTimes
from astermind.engine.compute.cell_storage import SessionHistoryStore, history_block_hashes
from astermind.engine.compute.offline.continuation import AdmissionFence
from astermind.engine.compute.native_cell_storage import _single_decode
from astermind.engine.policies.admission import legacy_cell_history
from astermind.engine.state.device_network import DeviceNetworkState
from astermind.engine.state.physical_dataset import _write_metadata, PhysicalAttributes, SCHEMA
from src.serving.schedule.schedule_step import ScheduledRequest


class FastDynamicTests(TestCase):
    def test_fence_does_not_pass_inflight_or_equal_time_arrival(self):
        arrivals = (NS(arrival_ns=t) for t in (1000, 0, 500, 500))
        fence = AdmissionFence(arrivals, Time.from_ns(1200))
        self.assertFalse(fence.permits("a", Time.from_ns(1)))
        fence.select("a")
        self.assertFalse(fence.permits("a", Time.from_ns(499)))
        self.assertTrue(fence.permits("b", Time.from_ns(499)))
        self.assertFalse(fence.permits("b", Time.from_ns(500)))
        fence.admit("a")
        self.assertTrue(fence.permits("a", Time.from_ns(499)))
        self.assertFalse(fence.permits("a", Time.from_ns(500)))
        fence.select("a")
        fence.admit("a")
        self.assertFalse(fence.permits("a", Time.from_ns(999)))
        fence.select("a")
        fence.admit("a")
        self.assertTrue(fence.permits("a", Time.from_ns(999)))
        fence.select("a")
        fence.admit("a")
        self.assertFalse(fence.permits("a", Time.from_ns(1201)))

    def test_integer_queue_at_simultaneous_ticks(self):
        def run(enabled):
            host = _EventEngine(NS(time_horizon_s=None), NS(network=NS(), time={"end_s": None}))
            timeline = GlobalTimeline(host=host)
            result = []
            start = 86_400 * 10**18
            def push(i, p, name):
                timeline.schedule(Time.from_ticks(start+i), p, name, lambda: result.append(
                    (name, timeline.current_event.sequence, timeline.now_s.ticks)))
            push(2, 0, "last")
            push(1, 2, "second")
            if enabled:
                host.use_integer_keys()
            push(1, 1, "first")
            push(1, 2, "third")
            host.run()
            self.assertEqual([x[0] for x in result], ["first", "second", "third", "last"])
            return result
        self.assertEqual(run(False), run(True))

    def test_reserved_observers_keep_real_sequence(self):
        host = _EventEngine(NS(time_horizon_s=None), NS(network=NS(), time={"end_s": None}))
        loop = GlobalTimeline(host=host)
        loop.reserve_observer_ids(30)
        row = loop.schedule(Time(1), 1, "delivery", lambda: None)
        self.assertEqual(row.sequence, 30)
        self.assertEqual(loop.pending_count, 1)

    def test_local_history_stays_cold_on_overlap_or_mismatch(self):
        req = NS(id="r2", session_id="s", parent_context_id="r1")
        store = NS(tips={"s": "r1"}, pending={})
        self.assertEqual(legacy_cell_history(store, req), ("s", "r1"))
        store.pending["s", "r3"] = ()
        self.assertIsNone(legacy_cell_history(store, req)[1])
        store.pending.clear()
        store.tips["s"] = "earlier"
        self.assertNotEqual(legacy_cell_history(store, req)[0], "s")

    def test_runs_preserve_all_symbolic_keys_and_digests(self):
        ref, fast = SessionHistoryStore(), SessionHistoryStore()
        fast.compact_history = True
        parent = None
        for j, (length, output) in enumerate(((19, 13), (32, 1), (256, 50), (989, 8))):
            rid = "ctx:hello:" + str(j)
            req = NS(request_id=rid, session_id="sid", context_id=rid, parent_context_id=parent,
                     input_tokens=length, prefix_hit_tokens=0)
            a, b = ref.prepare(req), fast.prepare(req)
            keys = pickle.loads(pickle.dumps(b["token_keys"]))
            self.assertEqual(a["token_keys"], tuple(keys))
            self.assertEqual(a["token_keys"][-1], keys[-1])
            for size in (1, 16, 128, 768):
                self.assertEqual(history_block_hashes(a, size), history_block_hashes(b, size))
            for store in (ref, fast):
                store.complete(req, output)
            parent = rid

    def test_single_decode_validated_template(self):
        for n in (1, 2, 4096, 131071):
            ref = ScheduledRequest("r", "decode", 0, 1, computed_tokens=n, raw_model_output_tokens=1)
            row = _single_decode("r", n)
            self.assertEqual(vars(row), vars(ref))
            self.assertIsNot(vars(row), vars(_single_decode("r", n)))
        with self.assertRaises(ValueError):
            _single_decode("r", -1)

    def test_physical_chunks_round_trip(self):
        with TemporaryDirectory() as root:
            f = Path(root)/"state.sqlite"
            meta = dict(schema_version=SCHEMA, trace_id="x", events=[dict(i=i) for i in range(4112)],
                        link_frames={str(i): [dict(state="UP", time_s=i)] for i in range(195)})
            with sqlite3.connect(f) as db:
                db.execute("CREATE TABLE metadata(value TEXT)")
                db.execute("CREATE TABLE attributes(link TEXT,time REAL,value BLOB)")
                _write_metadata(db, meta, threshold=3)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM metadata_parts").fetchone(), (4,))
            db.close()
            attrs = PhysicalAttributes(f)
            try:
                self.assertEqual(attrs.metadata, meta)
            finally:
                attrs.close()

    def test_hop_snapshot_validity(self):
        net = NS(revision=0, active_faults={}, manual_disabled_links=set(), calendars={},
                 shared_load={}, shared_pool_load={}, added_edge_ids=set(), faulted=lambda edge:False,
                 environment_times=(0.,60.,120.), end_s=120., edge_by_id={"e":{}},
                 attribute_boundaries={"e":(15.,)})
        def quote(link, a, b, at, size, wait, bandwidth_fraction):
            rate = (8 if at < 15 else 16)*bandwidth_fraction
            end = at + 8.*size/rate
            return dict(start_s=at, end_s=120., finish_s=end, propagation_delay_s=.25,
                        arrival_s=end+.25, segments=[dict(bandwidth_bps=rate)])
        net._edge_transfer=Mock(side_effect=quote)
        memo=OrbitalHopTimes(net)
        def arrive(t, size=1, factor=1.):
            return memo.arrival("e","a","b",t,size,factor)
        self.assertEqual(arrive(0),1.25)
        self.assertEqual(arrive(2,2),4.25)
        self.assertEqual(memo.hits,1)
        self.assertEqual(arrive(14),15.25)
        self.assertEqual(memo.crossings,1)
        self.assertEqual(arrive(15),15.75)
        self.assertEqual(arrive(16,1,.5),17.25)
        arrive(60)
        net.revision += 1
        arrive(61)
        net.calendars["busy"]=[(62.,63.)]
        arrive(62)
        self.assertEqual(net._edge_transfer.call_count,7)

    def test_only_same_cell_declared_links(self):
        physical=NS(edge_by_id={"x":dict(endpoint_a="a",endpoint_b="b",kind="cell_isl")},
                    distance=Mock(return_value=1.000000000001))
        net=NS(physical=physical, _bindings={"one":"x"}, metadata=lambda _:dict(physical_link_id="x"))
        cfg=NS(ground_owners=(), fast_formation_distances_km={"x":1.},
               cells=[NS(id="c",placements=[NS(device="a0"),NS(device="b0")])])
        topo=NS(devices={"a0":NS(satellite="a"),"b0":NS(satellite="b")})
        DeviceNetworkState.bind_formation_distances(net,cfg,topo)
        self.assertEqual(DeviceNetworkState.distance(net,{},0.),1.)
        physical.distance.return_value=1.15
        self.assertEqual(DeviceNetworkState.distance(net,{},60.),1.15)
        cfg.cells.append(NS(id="other",placements=[NS(device="b0")]))
        with self.assertRaises(ValueError):
            DeviceNetworkState.bind_formation_distances(net,cfg,topo)
        cfg.cells.pop()
        physical.edge_by_id["x"]["kind"]="sgl"
        with self.assertRaises(ValueError):
            DeviceNetworkState.bind_formation_distances(net,cfg,topo)

    def test_offline_stream_matches_unsorted_and_equal_time(self):
        from astermind.engine.compute.offline.summary import _CountOnly
        def run(stream):
            host = _EventEngine(NS(time_horizon_s=None), NS(network=NS(), time={"end_s": None}))
            loop = GlobalTimeline(host=host)
            host.use_integer_keys()
            records = []
            def observe():
                records.append((loop.current_event.kind, loop.current_event.sequence,
                                host.now.ticks, loop.pending_count))
            def arrive(request):
                observe()
                loop.schedule(host.now, 2, "after:" + request.id, observe)
            loop.schedule(Time.from_ns(7), 2, "early", observe)
            reqs = [NS(id=str(i), arrival_ns=t) for i,t in enumerate([8,7,7,9,3])]
            if stream:
                loop.events = _CountOnly()
                loop.events.count_only = True
                loop.enqueue_offline_arrivals(reqs, 2, arrive)
                self.assertEqual(len(host.heap), 2)
            else:
                for req in reqs:
                    loop.schedule(Time.from_ns(req.arrival_ns), 2, "arrival:" + req.id,
                                  lambda r=req: arrive(r))
            loop.schedule(Time.from_ns(7), 2, "late", observe)
            host.run()
            self.assertEqual(loop.pending_count, 0)
            return records, loop.events.count if stream else len(loop.events)
        self.assertEqual(run(False), run(True))

    def test_mixed_decode_transport_preserves_complete_record(self):
        from astermind.engine.compute.native_cell_storage import _WireStep
        from src.serving.schedule.schedule_step import BackendStep, ScheduleStep
        a = _single_decode("a", 12288)
        b = ScheduledRequest("b", "prefill", 16, 0, computed_tokens=0)
        original = BackendStep(ScheduleStep("s", "p", (a,b)), generated_tokens={"a":1,"b":0})
        message = _WireStep(original, [("a",12288),b])
        received = pickle.loads(pickle.dumps(message))
        self.assertEqual(original, received)
        self.assertEqual(vars(a), vars(received.schedule.requests[0]))
        self.assertIsNot(received.schedule.requests[0], a)


    def test_replica_tag_does_not_rewrite_kv_or_mtp(self):
        from dataclasses import replace
        from astermind.engine.compute.offline.dp_session import SessionDataParallel
        rows = [_single_decode("a", 37), ScheduledRequest("b", "prefill", 16, 0, computed_tokens=64,
                trace_prefix_hit_tokens=64, scheduler_prefix_hit_tokens=32)]
        for old in rows:
            for i in (0,1,7):
                new = SessionDataParallel._fast_ranked(old, data_parallel_rank=i)
                self.assertEqual(vars(new), vars(replace(old, data_parallel_rank=i)))
                self.assertIsNot(new, old)
                self.assertEqual(old.data_parallel_rank, 0)
            with self.assertRaises((ValueError, TypeError)):
                SessionDataParallel._fast_ranked(old, data_parallel_rank=-1)

    def test_repeated_wait_list_rebuilds_distinct_snapshots(self):
        from src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess
        worker = NS()
        receive = VLLM030SchedulerProcess._restore_waiters
        first = {"waiting_request_ids": list(range(24))}
        second = {"waiting_request_ids": None}
        receive(worker, first)
        first["waiting_request_ids"].clear()
        receive(worker, second)
        self.assertEqual(second["waiting_request_ids"], list(range(24)))
        second["waiting_request_ids"].pop()
        self.assertEqual(worker._last_waiters, list(range(24)))
        receive(worker, {"waiting_request_ids": []})
        self.assertIsNone(worker._last_waiters)

    def test_scope_rechecks_router_after_version_change(self):
        from astermind.engine.comm.target_network import TargetRoutes
        from astermind.engine.state.route_cache import PathRouteCache
        cache = PathRouteCache()
        at = Time(1)
        net = NS(fast_device_index=True, _path_route_cache=cache, revision=3,
                 edges={}, link_frames={}, nodes={"a", "b"}, select_route=Mock(return_value=1))
        cache.marker = net.revision, id(net.edges), id(net.link_frames)
        cache.start = at
        cache.remember(("a", "b", "min_hops", None, frozenset()), 1)
        host = NS(now=at, net=net)
        r = NS(network=NS(host=host, resolve_pair=lambda a,b: (a,b)), routing_policy="min_hops")
        for i in range(2):
            self.assertEqual(TargetRoutes._select_route(r,"a","b"), 1)
        self.assertEqual(net.select_route.call_count, 1)
        net.revision += 1
        net.select_route.return_value = 2
        self.assertEqual(TargetRoutes._select_route(r,"a","b"), 2)
        host.now = Time(2)
        net.select_route.return_value = 3
        self.assertEqual(TargetRoutes._select_route(r,"a","b"), 3)

    def test_cleanup_reports_the_original_fast_failure(self):
        from astermind.engine.simulation import Simulation
        obj = NS(config=NS(compute_mode="fast_mode"), close=Mock(side_effect=RuntimeError("pending")))
        error = RuntimeError("horizon")
        if hasattr(error, "add_note"):
            self.assertIsNone(Simulation.__exit__(obj, RuntimeError, error, None))
            self.assertIn("pending", error.__notes__[0])
        else:
            with self.assertRaisesRegex(RuntimeError, "horizon"):
                Simulation.__exit__(obj, RuntimeError, error, None)
        with self.assertRaisesRegex(RuntimeError, "pending"):
            Simulation.__exit__(obj, None, None, None)

    def test_only_adjacent_fully_retained_waves_share_delay(self):
        from unittest.mock import patch
        from astermind.engine.comm.target_network import TargetRoutes
        from astermind.engine.state.route_cache import PathRouteCache
        from astermind.engine.comm import static_quote as quote
        a = ({"path": ("a", "b")}, 8)
        b = ({"path": ("b", "a")}, 8)
        c = ({"path": ("a", "b")}, 9)
        waves = ((a, b), (a, b), (b, a), (a, c), (a, c))
        policy = NS(model_dump_json=lambda: "{}")
        plan = NS(estimate=NS(mode="explicit_layered", model_inputs={}), waves=waves,
                  startup_ns=0, policy=policy, selection={})
        for capacity, expected in [(8, 2), (1, 1)]:
            cache = PathRouteCache(capacity)
            at = Time(7)
            cache.start, cache.deadline = Time(1), Time(8)
            net = NS(fast_device_index=True, revision=0, edges={}, link_frames={},
                     _path_route_cache=cache)
            cache.marker = (0, id(net.edges), id(net.link_frames))
            routes = object.__new__(TargetRoutes)
            routes.edges = {}
            routes.network = NS(host=NS(net=net, now=at))
            routes.routing_policy = "min_hops"
            routes._checked_supply = cache, cache.snapshot_builds
            def route(x, y, size):
                found, r = cache.get((x,y))
                if not found:
                    r = dict(path=(x,y))
                    cache.remember((x,y), r)
                return r
            routes.route = route
            route("a","b",8)
            route("b","a",8)
            obj = object.__new__(quote.BatchCommunication)
            obj.routes = routes
            obj.runtime = NS(network=None,policy=policy)
            obj.time, obj.signature, obj.repeated_waves = at, [], 0
            obj._path_signature = lambda r,size:(r['path'],size)
            obj._p2p = lambda p,r,size,op:Time.from_ns(size)
            task = NS(operation="all_reduce", participants=("a","b"), bytes=17)
            with patch.object(quote,"plan_communication",return_value=plan):
                self.assertEqual(obj._price(task).ticks, Time.from_ns(42).ticks)
            self.assertEqual(obj.repeated_waves,expected)
            self.assertEqual(obj.signature[0][-2],
                             tuple(tuple((r['path'],n) for r,n in w) for w in waves))
            self.assertEqual(list(cache.entries),[("b","a"),("a","b")][-capacity:])


    def test_retired_batch_cache_cannot_override_detail(self):
        from astermind.engine.compute.offline.summary import FastSummary
        with self.assertRaisesRegex(ValueError, "removed"):
            FastSummary.for_offline(NS(), cache_estimates=True)

    def test_count_only_communication_is_explicit_and_exclusive(self):
        from unittest.mock import patch
        from astermind.engine.compute.offline.summary import FastSummary
        from astermind.engine.comm.event_runtime import TickTrace
        with self.assertRaisesRegex(ValueError, "either"):
            FastSummary.for_offline(NS(), compress_trace=True, count_communication_events=True)
        policy = NS(trace=TickTrace(None))
        sim = NS(host=NS(controller=None), network=NS(communication_policy=policy),
                 config=NS(migrations=()))
        with patch.object(FastSummary, "__init__", lambda self, *a, **kw: setattr(self, "sinks", {})):
            FastSummary.for_offline(sim)
            self.assertIs(type(policy.trace), TickTrace)
            result = FastSummary.for_offline(sim, count_communication_events=True)
            policy.trace.append({"kind": "comm_plan"})
            self.assertTrue(policy.trace.discard_rows)
            self.assertEqual(result.sinks["communication_events"].count, 1)
            self.assertEqual(list(policy.trace), [])
            with self.assertRaisesRegex(ValueError, "empty native"):
                FastSummary.for_offline(sim, count_communication_events=True)

    def test_compact_queue_does_not_infer_membership_from_count(self):
        from astermind.engine.compute.serving import ServingScheduler
        cell = object.__new__(ServingScheduler)
        ids = list(range(24))
        cell._sync_waiting(ids)
        first = cell._waiting
        cell._sync_waiting(ids.copy())
        self.assertIs(cell._waiting, first)
        cell._sync_waiting(ids[1:] + [55])
        self.assertNotIn(0, cell._waiting)
        self.assertIn(55, cell._waiting)
        cell._waiting.discard(55)
        cell._sync_waiting(ids[1:] + [55])
        self.assertIn(55, cell._waiting)
        cell._waiting = set(ids)
        cell._sync_waiting(ids[1:] + [55])
        self.assertNotIn(0, cell._waiting)

    def test_transport_snapshot_keeps_free_blocks_live_and_explicit_ids_fresh(self):
        from astermind.engine.compute.native_cell_storage import StorageControlPlane
        worker = object.__new__(StorageControlPlane)
        pool = NS(num_gpu_blocks=100, get_num_free_blocks=Mock(return_value=90))
        worker.scheduler = NS(requests={}, kv_cache_manager=NS(block_pool=pool))
        worker.config = NS(kv_block_size_tokens=16, kv_bytes_per_token=4)
        worker._parked = dict.fromkeys(range(24))
        a = worker.compact_transport_snapshot()
        worker.pool.get_num_free_blocks.return_value = 82
        b = worker.compact_transport_snapshot()
        self.assertIs(a["waiting_request_ids"], b["waiting_request_ids"])
        self.assertEqual(b["referenced_bytes"], 17 * 64)
        worker.storage_snapshot(True)["waiting_request_ids"].clear()
        self.assertEqual(len(b["waiting_request_ids"]), 24)
        worker._parked.pop(3)
        self.assertNotIn(3, worker.compact_transport_snapshot()["waiting_request_ids"])
        worker._parked = dict.fromkeys(range(1,24))
        self.assertEqual(worker.compact_transport_snapshot()["waiting_request_ids"], list(range(1,24)))
        worker._parked = None
        worker.scheduler.requests = {}
        self.assertFalse(worker.compact_transport_snapshot()["waiting_request_ids"])
        self.assertIsNone(worker._wire_queue_view)

    def test_cli_reports_effective_device_routing_without_changing_it(self):
        from scripts.run_fast_offline import describe_run
        from astermind.builder.config import SimulationConfig
        from tests.unit.runtime.test_routing_policy import alternatives
        for policy in (None, "min_hops", "min_propagation"):
            raw = alternatives("min_propagation")
            if policy is not None:
                raw["routing"] = {"policy": policy}
            cfg = SimulationConfig.model_validate(raw)
            settings = describe_run(cfg)
            self.assertEqual(settings["routing_policy"], policy or "min_hops")
            self.assertEqual(settings["routing_source"], "routing.policy" if policy else "default")
            self.assertEqual(bool(settings["warnings"]), policy != "min_propagation")
            self.assertEqual(cfg.routing.policy, policy or "min_hops")
