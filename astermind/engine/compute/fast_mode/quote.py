"""An isolated COMM_Backend quote from a single current Network Frame."""

from dataclasses import replace

from astermind.engine.clock import Time
from astermind.engine.comm.target_network import TargetRoutes
from astermind.engine.state.route_cache import PathRouteCache
from astermind.engine.comm.frame_surrogate import NoRouteError
from astermind.engine.comm.intra_hierarchy import classify_participants
from astermind.engine.comm.intra_topology import p2p_ns
from astermind.engine.comm.operator import CommunicationOperator
from astermind.engine.comm.path_budget import _capacity_contract, path_budget, resource_capacities
from astermind.engine.comm.planner import plan_communication
from astermind.engine.comm.policy import resolve_task_policy
from astermind.engine.comm.registered_profiles import LINKS, p2p_duration, route_scope
from astermind.engine.comm.task import CommunicationTask


def _mixed_local_ns(routes, route, size, policy, cell_id):
    """Quote a mixed operator's intra-SU leg using the physical GPU profile."""
    if policy.intra_mode != "surrogate":
        return None
    source, target = route["path"][0], route["path"][-1]
    scope = route_scope(routes, route, policy.intra_hierarchy)
    if scope != "single_su":
        return None
    probe = CommunicationTask("send_recv", (source, target), size, "payload", cell_id=cell_id)
    _, _, info = resolve_task_policy(policy, probe, routes)
    cards = info.get("hardware_by_gpu", {})
    card = cards.get(source)
    if card != cards.get(target) or card == "nvidia_h200" or card not in LINKS:
        return None
    fabric = LINKS[card]
    if any(edge["attributes"].get("comm_technology") not in (None, fabric)
           for edge in routes.route_resources(route)):
        raise ValueError(f"Fast Mode mixed local path does not match the {fabric} profile for {card}")
    duration, _ = p2p_duration(routes, route, size, scope, (card, card), policy, include_startup=True)
    return duration


def mixed_runtime_waves(runtime, operator):
    """Keep V1's mixed-task waves and submit their P2Ps on the same runtime."""
    private = getattr(runtime, "private_gpu_paths", False)
    if runtime.policy.task_timeout_s is not None and not private:
        return None  # Keep V1's single deadline for the whole operator.
    routes = runtime._refresh()
    owners = {routes.frame.node_states[rank].satellite_id for rank in operator.participants}
    if not 1 < len(owners) < len(operator.participants):
        return None
    try:
        plan = plan_communication(runtime.network, runtime.policy, operator, runtime.loop.now_s, routes)
    except NoRouteError:
        if private:
            raise
        return None  # The normal runtime owns the original missing-route behavior.
    if plan.local_runtime or (not private and not any(
            _mixed_local_ns(routes, route, size, plan.policy, operator.cell_id) is not None
            for wave in plan.waves for route, size in wave if size)):
        return None
    return tuple(tuple(
        CommunicationOperator("send_recv", None, (route["path"][0], route["path"][-1]),
                              size, "payload", cell_id=operator.cell_id)
        for route, size in wave if size and route["path"][0] != route["path"][-1]
    ) for wave in plan.waves)


class BatchCommunication:
    """Use COMM_Backend protocol and wave rules; retain durations only for this batch."""

    def __init__(self, runtime, *, routes=None, time=None, collect_paths=False):
        self.runtime = runtime
        self.routes = runtime._refresh() if routes is None else routes
        self.time = runtime.loop.now_s if time is None else time
        self.capacities = (runtime.capacities if routes is None
                           else resource_capacities(routes, runtime.policy))
        self.signature = [] if collect_paths else None
        self.complete_paths = True
        self.repeated_waves = 0
        self.values = {}
        self.local_times = {}
        self.path_evidence = {} if collect_paths else None

    def __call__(self, operator):
        key = replace(operator, task_id=None, traffic_matrix_bytes=())
        # The direct binder returns the same immutable matrix object for equal
        # layers. Keep the original matrix in the entry to pin its identity.
        key = key, id(operator.traffic_matrix_bytes)
        if key not in self.values:
            self.values[key] = operator.traffic_matrix_bytes, self._price(operator)
        return self.values[key][1]

    def _price(self, operator):
        runtime = self.runtime
        plan = plan_communication(runtime.network, runtime.policy, operator, self.time, self.routes)
        paths = [] if self.signature is not None else None
        if not plan.waves:
            total = Time.from_ns(plan.estimate.duration_ns)
            if paths is not None:
                for route in plan.estimate.paths:
                    paths.append(self._path_signature(route, operator.bytes))
                if total and not paths:
                    self.complete_paths = False
        else:
            total = Time.from_ns(plan.startup_ns)
            # A ring can repeat the very same directed messages.
            # A full pass of positive hits puts their keys at the end of
            # the LRU in last-touch order. Immediately repeating that
            # sequence in the same synchronous quote leaves it unchanged.
            # No such claim is made across phases, quotes or time steps.
            cache = None
            if (len(plan.waves) > 1 and type(self.routes) is TargetRoutes
                    and self.routes.routing_policy in ("min_hops", "min_propagation")):
                host = self.routes.network.host
                if hasattr(host.net, "fast_device_index"):
                    candidate = getattr(host.net, "_path_route_cache", None)
                    if (type(candidate) is PathRouteCache and candidate.start is not None and candidate.start <= host.now < candidate.deadline
                            and type(host.now) is Time and self.time == host.now):
                        cache = candidate
            repeat = None
            for wave in plan.waves:
                # The planner has already constructed and routed every wave.
                # Only source, destination and actual bytes are read below.
                if cache is not None:
                    key = tuple((r["path"][0], r["path"][-1], size) for r, size in wave)
                if repeat is not None and key == repeat:
                    self.repeated_waves += 1
                    total += limit
                    if paths is not None:
                        paths.append(paths[-1])
                    continue
                if cache is not None:
                    hits, builds = cache.hits, cache.snapshot_builds
                    lookups = 0
                    edge_count = len(self.routes.edges)
                limit = Time()
                wave_paths = [] if paths is not None else None
                for route, size in wave:
                    source, target = route["path"][0], route["path"][-1]
                    if size and source != target:
                        if cache is not None:
                            lookups += 1
                        route = self.routes.route(source, target, size)
                        limit = max(limit, self._p2p(plan, route, size, operator.operation))
                        if wave_paths is not None:
                            wave_paths.append(self._path_signature(route, size))
                if paths is not None:
                    paths.append(tuple(wave_paths))
                total += limit
                if cache is not None:
                    repeat = key if (lookups > 0 and cache.hits - hits == lookups
                                      and cache.snapshot_builds == builds and len(self.routes.edges) == edge_count
                                      and getattr(self.routes, "_checked_supply", None) == (cache, builds)
                                      and cache.marker == (host.net.revision, id(host.net.edges),
                                                          id(host.net.link_frames))) else None
        if paths is not None:
            self.signature.append((operator.operation, operator.participants, operator.bytes,
                plan.estimate.mode, plan.policy.model_dump_json(), plan.selection,
                plan.estimate.model_inputs, tuple(paths), total.ticks))
        return total

    def _path_signature(self, route, size):
        # Plan waves can use a directed edge many times. Preserve
        # the native retention order, and reuse
        # immutable evidence only inside this quote, never across frames.
        key = (tuple(route["path"]), tuple(route["resources"]),
               route["bandwidth_gbps"], route["latency_ns"])
        if key in self.path_evidence:
            return (size, *self.path_evidence[key])
        policy = self.runtime.policy
        hops = []
        for edge in self.routes.route_resources(route):
            resource = edge["resource_key"]
            attrs = {**edge["attributes"], **policy.resource_profiles.get(resource[0], {})}
            pools = tuple((pool, self.capacities.get(("pool", pool)),
                           edge.get("shared_pool_coefficients", {}).get(pool))
                          for pool in edge["shared_pools"])
            hops.append((resource, edge["bandwidth_gbps"], edge["latency_ns"],
                         self.capacities[resource], pools, _capacity_contract(attrs, policy.runtime_capacity_basis),
                         attrs.get("processing_ns"), attrs.get("comm_technology")))
        nodes = tuple((node, self.routes.frame.node_states[node].satellite_id,
                       self.routes.frame.node_states[node].attributes)
                      for node in route["path"])
        evidence = (key[1], nodes, tuple(hops), key[2], key[3])
        self.path_evidence[key] = evidence
        return (size, *evidence)

    def _p2p(self, plan, route, size, operation):
        source, target = route["path"][0], route["path"][-1]
        devices = self.routes.topology.devices
        if len({devices[node].satellite for node in route["path"]}) == 1:
            if all(devices[node].kind == "gpu" for node in (source, target)):
                if plan.local_runtime:
                    scope = route_scope(self.routes, route, plan.policy.intra_hierarchy)
                    hardware = tuple(plan.selection["hardware_by_gpu"][node] for node in (source, target))
                    # Equal P2P lanes see the same protocol, GPU ports, rate
                    # and fixed latency. Route lookup and path evidence remain
                    # per message. This table belongs to this quote only.
                    include_startup = operation == "send_recv"
                    # Non-default intra profiles can override a different
                    # launch/rate per policy. Keep the ordinary P2P call.
                    if plan.policy.intra_profile is not None:
                        duration, _ = p2p_duration(self.routes, route, size, scope, hardware, plan.policy,
                                                   include_startup=include_startup)
                        return Time.from_ns(duration)
                    ports = plan.policy.gpu_port_gbps
                    key = (size, scope, hardware, include_startup,
                           route["bandwidth_gbps"], route["latency_ns"],
                           ports.get(source), ports.get(target))
                    if key not in self.local_times:
                        duration, _ = p2p_duration(self.routes, route, size, scope, hardware, plan.policy,
                                                   include_startup=include_startup)
                        self.local_times[key] = Time.from_ns(duration)
                    return self.local_times[key]
                else:
                    duration = _mixed_local_ns(
                        self.routes, route, size, plan.policy, plan.selection["cell_id"])
                    if duration is None:
                        _, hierarchy, _, _ = classify_participants(self.routes.frame, (source, target))
                        duration = p2p_ns(self.routes, route, size, hierarchy)
            else:
                duration = 8 * size / route["bandwidth_gbps"] + route["latency_ns"]
            return Time.from_ns(duration)
        budget = path_budget(self.routes, route, size, self.runtime.policy)
        rate = min(self.capacities[key] / weight for key, weight in budget["demand"].items() if weight > 0)
        return (Time.from_ns(budget["startup"]) + Time.from_ns(max(size / rate, 1e-6))
                + Time.from_ns(budget["tail"]))
