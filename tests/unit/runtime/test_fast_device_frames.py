"""Selective Fast topology reads must agree with full routing on physical changes."""

from unittest import TestCase
from unittest.mock import patch

from astermind.builder.config import SimulationConfig
from astermind.engine.clock import Time
from astermind.engine.comm.frame_surrogate import NoRouteError
from astermind.engine.comm.path_budget import resource_capacities
from astermind.engine.network_host import DeviceRuntimeHost, DeviceCommunicationRuntime
from astermind.engine.state.demand_routes import DeviceIndex
from tests.unit.runtime.test_comm_port import scenario


class DeviceFrameTests(TestCase):
    def create(self, policy="min_propagation", *, indexed=True, relay=False):
        raw = scenario(capacity_schedule_ns=((500, .5),))
        raw['routing'] = {'policy': policy}
        if relay:
            physical = raw['physical']
            physical['cells'].append(dict(id='r', satellites=['r']))
            physical['satellites'].append(dict(id='r'))
            physical['devices'].append(dict(id='rt',satellite='r',kind='terminal',
                                            external_access=True,capacity_gbps=8,max_external_links=2))
            physical['links'].pop()
            for name, a, b in (('tx','at','rt'),('rx','rt','bt')):
                physical['links'].append(dict(id=name, source=a, target=b,
                                              bandwidth_gbps=8, latency_ns=10))
        config = SimulationConfig.model_validate(raw)
        topology = config.topology()
        host = DeviceRuntimeHost(topology, config)
        network = DeviceCommunicationRuntime(host, topology)
        self.addCleanup(host.close)
        self.addCleanup(network.close)
        if indexed:
            host.net.fast_device_index = DeviceIndex(host.net)
        return host, network.communication_policy

    def test_path_and_rate_match_on_both_sides_of_boundary(self):
        for policy in ("min_hops", "min_propagation"):
            a, full = self.create(policy, indexed=False)
            b, lazy = self.create(policy)
            for tick, bandwidth in ((0, 8), (499, 8), (500, 4), (501, 4)):
                a.now = b.now = Time.from_ns(tick)
                expected = full._refresh().route('ag', 'bg', 100)
                actual = lazy._refresh().route('ag', 'bg', 100)
                self.assertEqual(actual, expected)
                self.assertEqual(actual['bandwidth_gbps'], bandwidth)
                self.assertEqual(lazy.capacities, full.capacities)

    def test_relay_and_capacity_visible_on_cold_and_warm_routes(self):
        a, full = self.create(indexed=False, relay=True)
        b, lazy = self.create(relay=True)
        routes = lazy._refresh()
        self.assertLess(len(b.net._path_route_cache.link_states), len(b.net.edges))
        caps = lazy.capacities
        for source, target in (('ag','bg'), ('bg','ag'), ('ag','bg')):
            actual = routes.route(source, target, 1)
            expected = full._refresh().route(source, target, 1)
            self.assertEqual(actual, expected)
            self.assertIn('rt', actual['path'])
            self.assertEqual(caps, resource_capacities(full.routes, full.policy))

    def test_scratch_keeps_selected_paths_private(self):
        from copy import copy
        host, comm = self.create()
        comm._refresh().route("ag", "bg", 64)
        live = host.net._path_route_cache
        entries = tuple(live.entries.items())
        future = copy(host.net)
        future._path_route_cache = live.fork()
        with patch.object(host.net, 'link_at', wraps=host.net.link_at) as read:
            now = Time.from_ns(501)
            other = future.path_route_snapshot(now)
            other.entries.clear()
            self.assertEqual(tuple(live.entries.items()), entries)
            self.assertEqual(live.link_states.keys(), other.link_states.keys())
            reads = read.call_count
            self.assertGreater(reads, 0)
            host.now = now
            comm._refresh()
            self.assertEqual(read.call_count, reads)
            self.assertIs(live.link_states, other.link_states)
            self.assertIsNot(live.entries, other.entries)

    def test_failure_forces_full_revalidation(self):
        host, comm = self.create()
        comm._refresh().route('ag','bg',1)
        host.net.failed_device_links.add("isl")
        host.net.revision += 1
        with self.assertRaises(NoRouteError):
            comm._refresh().route('ag','bg',1)
        host.net.failed_device_links.clear()
        host.net.revision += 1
        self.assertEqual(comm._refresh().route('ag','bg',1)['bandwidth_gbps'],8)

    def test_capacity_handles_only_retained_while_in_use(self):
        import gc
        import weakref
        host, comm = self.create(relay=True)
        routes = comm._refresh()
        view = resource_capacities(routes, comm.policy)
        handle = weakref.ref(view)
        self.assertEqual(view, comm.capacities)
        routes.route("ag", "bg", 32)
        self.assertEqual(view, comm.capacities)
        del view
        gc.collect()
        self.assertIsNone(handle())

    def test_negative_cache_wakes_and_lookup_observes_recovery(self):
        host, comm = self.create()
        host.net.disabled_device_links.add("isl")
        host.net.revision += 1
        with self.assertRaises(NoRouteError):
            comm._refresh().route("ag", "bg", 32)
        host.net.disabled_device_links.clear()
        host.net.revision += 1
        self.assertEqual(comm._refresh().route("ag", "bg", 32)["bandwidth_gbps"], 8)


class FastPricingTests(TestCase):
    def test_only_identical_payloads_are_folded_in_one_parallel_phase(self):
        from dataclasses import replace
        from astermind.engine.compute.fast_mode.communication import Transfer
        from astermind.engine.compute.fast_mode.comm_reuse import BoundCommunicationPlan

        t = Transfer("send_recv", "pp", (0, 8), 1024, 0)
        def same_cost(n, frames):
            return n
        def different_cost(n, frames):
            return n * 2
        phase = [(t, same_cost), (replace(t, ranks=(1, 9)), same_cost)]
        for fields in (dict(per_row_bytes=512), dict(replica=1), dict(split_rows=True),
                       dict(logits=True), dict(requires_multirow=True)):
            phase.append((replace(t, **fields), same_cost))
        phase.extend([(t, different_cost), (t, None), (t, None)])
        terms = BoundCommunicationPlan._distinct_terms(phase)
        self.assertEqual(terms, tuple([phase[0], *phase[2:]]))

    def test_scheduler_snapshot_matches_dataclasses_and_owns_mutable_maps(self):
        from dataclasses import asdict
        from astermind.common.bootstrap import activate
        activate()
        from astermind.engine.compute.fast_mode.records import step_record
        from src.serving.schedule.schedule_step import BackendStep, ScheduleStep, ScheduledRequest
        req = ScheduledRequest("req", "decode", 0, 1, computed_tokens=32, raw_model_output_tokens=1)
        schedule = ScheduleStep("main:2", "main", (req,))
        step = BackendStep(schedule=schedule, generated_tokens={"req": 1})
        reference = asdict(step)
        result = step_record(step)
        self.assertEqual(result, reference)
        self.assertEqual(list(result["schedule"]["requests"][0]), list(asdict(req)))
        result["generated_tokens"]["req"] = 0
        self.assertEqual(step.generated_tokens["req"], 1)
