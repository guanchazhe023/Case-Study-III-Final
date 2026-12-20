"""Read-only Cell paths. The Engine alone selects routes and owns reservations."""
from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace
from typing import NamedTuple

from astermind.engine.clock import Time
from astermind.engine.comm.frame_surrogate import NoRouteError
from astermind.engine.comm.path_budget import resource_capacities
from astermind.engine.comm.target_network import TargetRoutes
from astermind.engine.comm.isl_service import ISLService


class LocalSegment(NamedTuple):
    compute_ticks: int
    communication_ticks: int


def private_paths(executor, *, requests=False):
    """Only freeze constant paths inside an offline Cell. Never copy live state."""
    comm = executor.comm
    host = getattr(getattr(comm, "network", None), "host", None)
    net = getattr(host, "net", None)
    from astermind.engine.state.device_network import DeviceNetworkState
    if (type(net) is not DeviceNetworkState or not hasattr(comm, "shared_bandwidth")
            or getattr(host, "controller", None) is not None
            or (requests and (getattr(net.spec, "faults", ())
                              or getattr(getattr(net.physical, "spec", None), "faults", ())))
            or (not requests and (net.physical is not None or len(net.environment_times) != 2 or net.calendars))
            or net.active_faults or net.failed_device_links
            or net.disabled_device_links):
        return None
    routes = comm._refresh()
    if type(routes) is not TargetRoutes or routes.routing_policy not in ("min_hops", "min_propagation"):
        return None
    placements = tuple(sorted(executor.placements.values(), key=lambda p: p.rank))
    owners = {p.satellite_id for p in placements}
    devices = [p.gpu_device_id for p in placements]
    if len(devices) < 2 and not requests:
        return None
    dynamic = net.physical is not None or len(net.environment_times) != 2 or bool(net.calendars)
    external = requests and (dynamic or comm.shared_bandwidth)
    paths = {}
    nodes = {k:v for k,v in routes.frame.node_states.items() if v.satellite_id in owners}
    for pair in permutations(devices, 2):
        if external and nodes[pair[0]].satellite_id != nodes[pair[1]].satellite_id:
            continue
        try:
            route = routes.route(*pair, 1)
        except NoRouteError:
            return None
        if not nodes.keys() >= set(route["path"]):
            return None
        if requests and nodes[pair[0]].satellite_id == nodes[pair[1]].satellite_id and any(
                nodes[node].satellite_id != nodes[pair[0]].satellite_id for node in route["path"]):
            return None
        paths[pair] = route
    graph = tuple(e for e in routes.frame.established_topology_graph
                  if e.source_node_id in nodes and e.target_node_id in nodes)
    pools = {k:routes.frame.shared_capacity_pools_bps[k] for e in graph for k in e.shared_capacity_pools}
    frame = SimpleNamespace(node_states=nodes, established_topology_graph=graph,
                            shared_capacity_pools_bps=pools, revision=routes.frame.revision,
                            start_time_s=routes.frame.start_time_s, valid_until_s=routes.frame.valid_until_s)
    if getattr(routes.frame, "intra_by_owner", None) is not None:
        frame.intra_by_owner = {owner: routes.frame.intra_by_owner.get(owner) for owner in owners}
    compact = getattr(executor, "_admission_fence", None) is not None and comm.policy.task_timeout_s is None
    live = external and len(owners) > 1 if requests else comm.shared_bandwidth
    return placements, comm.policy, frame, routes.routing_policy, paths, live, compact or requests


class PrivateRoutes(TargetRoutes):
    fixed_cell_paths = True

    def __init__(self, frame, policy, paths):
        host = SimpleNamespace(spec=SimpleNamespace(routing_policy=policy))
        super().__init__(SimpleNamespace(host=host), frame)
        self.paths = paths
        self.optical_links = 0
        for edge in self.edges.values():
            inputs = edge["attributes"].get("islsim_inputs")
            if inputs:
                optical = ISLService.optical_capacity(*inputs)
                if optical["bandwidth_bps"] != edge["attributes"]["bandwidth_bps"]:
                    raise ValueError("Cell and Engine optical budgets disagree")
                edge["bandwidth_gbps"] = optical["bandwidth_bps"] / 1e9
                self.optical_links += 1

    def route(self, source, target, size, *, first_hop=None):
        if source == target:
            return self._result((source,), (), size)
        if (source, target) not in self.paths:
            raise NoRouteError("external paths are resolved at transfer release")
        path = self.paths[source, target]
        if first_hop is not None and first_hop != path["path"][1]:
            raise NoRouteError("unavailable first hop")
        return path


class CellNetwork:
    """Use the normal communication planner with no clock or event queue."""
    request_mode = False
    preserve_wave_limits = False
    def __init__(self, config):
        self.placements, self.policy, frame, policy, paths, self.live, self.compact = config
        self.shared_bandwidth = self.live
        self.routes = PrivateRoutes(frame, policy, paths)
        self.network = self.routes.network
        self.loop = SimpleNamespace(now_s=frame.start_time_s)
        self.capacities = resource_capacities(self.routes, self.policy)
        self.tasks, self.active = {}, {}
        self.cell_id = self.placements[0].cell_id

    def _refresh(self):
        return self.routes

    def fast_program(self, predictor, ranges):
        from .fast_mode.communication import RankProgram
        from .fast_mode.comm_pricing import RankCommunicationPricing
        from .fast_mode.comm_reuse import BoundCommunicationPlan, UnsupportedFormation
        devices = tuple(p.gpu_device_id for p in self.placements)
        program = RankProgram(predictor, ranges, len(devices))
        self.pricing = RankCommunicationPricing(self, program, devices, self.cell_id)
        if self.live:
            return
        self.bound = BoundCommunicationPlan(self.pricing)
        try:
            self.bound.prepare()
        except UnsupportedFormation:
            self.bound = None

    def price(self, batch):
        if self.bound is not None:
            return self.bound.price(batch)[0]
        return self.pricing.price(batch)[0]

    def local_ticks(self, op, plan):
        """Same wave limits and tick rounding as RuntimeCommunication._attempt."""
        from astermind.engine.comm.intra_wave import local_wave_limits
        from astermind.engine.comm.registered_profiles import p2p_duration, route_scope
        if not self.compact or plan.selection["scope"] == "inter_satellite":
            return None
        if not plan.waves:
            return Time.from_ns(plan.estimate.duration_ns).ticks
        if not plan.local_runtime:
            return None
        total = Time.from_ns(plan.startup_ns).ticks
        cards = plan.selection["hardware_by_gpu"]
        for wave in plan.waves:
            # Detail preserves the original per-wave rate allocation, even
            # with the event queue and all GPU transfers inside the Cell.
            limits = {} if self.request_mode and not self.preserve_wave_limits else local_wave_limits(self.routes, wave, plan.policy, cards, self.capacities)
            longest = 0
            for index, (route, size) in enumerate(wave):
                first, last = route["path"][0], route["path"][-1]
                if not size or first == last:
                    continue
                scope = route_scope(self.routes, route, plan.policy.intra_hierarchy)
                if scope == "inter_satellite":
                    return None
                limit = limits.get(index)
                duration, _ = p2p_duration(self.routes, route, size, scope, (cards[first], cards[last]),
                                           plan.policy, include_startup=op.operation == "send_recv",
                                           wave_rate_limit=limit[1] if limit else None)
                longest = max(longest, Time.from_ns(duration).ticks)
            total += longest
        return total

    def runtime_plan(self, batch, detail):
        """Keep each PP release. Only merge private work between releases."""
        from astermind.engine.comm.planner import plan_communication
        sequence, plans, durations, deferred = [], {}, {}, {}
        compute = local = 0
        for phase in self.pricing.runtime_phases(batch, detail=detail):
            if isinstance(phase, Time):
                compute += phase.ticks
                continue
            branches = tuple(tuple(branch) for branch in phase)
            for branch in branches:
                for op in branch:
                    if op not in plans:
                        if self.request_mode and self.external(op):
                            plans[op] = durations[op] = None
                            continue
                        plan = plan_communication(self.network, self.policy, op, self.loop.now_s, self.routes)
                        # No rate or completion time is reserved by the worker.
                        plans[op] = replace(plan, model=None)
                        durations[op] = self.local_ticks(op, plan)
            if all(durations[op] is not None for branch in branches for op in branch):
                local += max((sum(durations[op] for op in branch) for branch in branches), default=0)
                continue
            if compute or local:
                sequence.append(LocalSegment(compute, local))
                compute = local = 0
            deferred.update((op, plans[op]) for branch in branches for op in branch)
            sequence.append(branches)
        if compute or local:
            sequence.append(LocalSegment(compute, local))
        return tuple(sequence), deferred

    def external(self, op):
        nodes = self.routes.frame.node_states
        return len({nodes[device].satellite_id for device in op.participants}) > 1

    def detail_plan(self, operator):
        """Plan the operation here. All external waves use live Engine allocation."""
        from astermind.engine.comm.planner import plan_communication
        plan = plan_communication(self.network, self.policy, operator, self.loop.now_s, self.routes)
        return replace(plan, model=None)

