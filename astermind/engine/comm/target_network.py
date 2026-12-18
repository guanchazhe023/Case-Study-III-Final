"""Project cached topology paths into Comm's physical resource descriptions.

Path selection never forecasts traffic. Comm owns capacity competition,
protocol budgets, progress, retries and completion events.
"""
from copy import copy
from math import isfinite
from types import SimpleNamespace
from weakref import WeakValueDictionary

from astermind.engine.clock import Time
from astermind.engine.state.network import NetworkUnavailable
from .frame_surrogate import FrameRoutes, NoRouteError


class TargetNetworkFrames:
    def __init__(self, network):
        self.network = network
        self.host = network.host
        self.horizon = self.host.end
        # Forecast views may share one read-only supply graph. Never share
        # time, the selected-path LRU, or the host attached to a router.
        self._forecast = []

    def state_version(self):
        """Identity of the observed graph; faults replace it even at one tick.

        Link/sample notifications read a complete precomputed state at host.now.
        They do not apply individual mutations, so equal time/version pairs
        describe the same supply even when many link notifications are queued.
        """
        net = self.host.net
        return net.revision, id(net.edges), id(net.link_frames)

    def frame_at(self, time_s):
        host, topology = self.host, self.network.topology
        if time_s != host.now:
            raise ValueError("Comm may only read the current physical state")
        net = host.net
        snapshot = net.path_route_snapshot(time_s)
        if self._forecast:
            states, revision, policy, template, router = self._forecast[0]
            if (states is snapshot.link_states and revision == self.state_version()
                    and policy == self._policy() and time_s < template.valid_until_s):
                frame = copy(template)
                frame.start_time_s = time_s
                return frame
        nodes = {}
        pools = dict(net.pool_capacities)
        policy = getattr(host, "comm_policy", None)
        factors = {kind: scale for kind, scale in getattr(policy, "link_bandwidth_factors", {}).items()
                   if scale != 1.0}
        for identity, device in topology.devices.items():
            attrs = dict(device_kind=device.kind, capacity_gbps=device.capacity_gbps)
            hierarchy = getattr(topology, 'intra_hierarchies', {}).get(device.satellite)
            if hierarchy is not None:
                attrs['intra_hierarchy'] = hierarchy
            nodes[identity] = SimpleNamespace(satellite_id=device.satellite,
                role='ground' if device.satellite in net.ground_owners else 'compute',
                attributes=attrs)
            if device.kind == 'terminal' and device.capacity_gbps is not None and not net.indexed_fast_routes:
                pools[f'device:{identity}'] = device.capacity_gbps * 1e9
        # The rank planner normally uses only links between compute owners.
        # The routing search is unrestricted. If a path leaves this projection,
        # project the missing device pair in both directions before pricing.
        demand = snapshot.edges.index if hasattr(snapshot.edges, "outgoing") else None
        edges = demand.local if demand is not None else net.edges
        graph = self._project(edges, net, topology, snapshot, factors, pools)
        expand = None
        if demand is not None:
            rows = snapshot.edges
            def expand(ids):
                # Opposite device directions may be represented by different
                # link IDs. Project both before publishing resource capacities.
                pairs = dict.fromkeys(demand.pair(net.edge_by_id[i]) for i in ids)
                selected = [e for pair in pairs for e in demand.by_pair.get(pair, ())]
                for edge in selected:
                    rows.read(edge)
                saved = SimpleNamespace(link_states=rows.states, directional_attributes=rows.directions)
                return TargetNetworkFrames._project(selected, net, topology, saved, factors, pools)
        return self._frame(snapshot, nodes, pools, graph, expand)

    @staticmethod
    def _project(edges, net, topology, snapshot, factors, pools):
        established = []
        for edge in edges:
            state = snapshot.link_states[edge['link_id']]
            if state['state'] != 'UP':
                continue
            a, b = edge['endpoint_a'], edge['endpoint_b']
            for source, target in ((a, b), (b, a)):
                metadata = net.metadata(edge, source, target)
                if metadata is None or metadata.get('gate'):
                    continue
                attrs = snapshot.directional_attributes[edge['link_id'], source, target]
                if attrs['bandwidth_bps'] <= 0:
                    continue
                src, dst = topology.node_device[source], topology.node_device[target]
                factor = 1.
                if factors and (link := metadata.get('physical_link_id')):
                    kind = net.physical.edge_by_id[link]['kind']
                    factor = factors.get(kind, 1.)
                shared = list(net.pools_for_hop(source, target))
                if topology.devices[src].satellite != topology.devices[dst].satellite:
                    shared += [f'device:{n}' for n in (src, dst) if f'device:{n}' in pools]
                established.append(SimpleNamespace(link_id=edge['link_id'],
                    source_node_id=src, target_node_id=dst,
                    bandwidth_bps=attrs['bandwidth_bps'] * factor,
                    propagation_delay_s=state['propagation_delay_s'],
                    shared_capacity_pools=tuple(dict.fromkeys(shared)),
                    attributes={**attrs, 'bidirectional': False,
                        'target_native_direction': (source, target)}))
        return tuple(established)

    def _frame(self, snapshot, nodes, pools, graph, expand):
        host = self.host
        net = host.net
        # The shared snapshot already indexed real sample/contact/capacity
        # boundaries. Do not scan every link's future history a second time.
        deadline = (Time(snapshot.deadline)
                    if isfinite(snapshot.deadline) and snapshot.deadline > host.now else None)
        frame = SimpleNamespace(start_time_s=host.now,
            valid_until_s=deadline,
            can_wait_for_route=deadline is not None or self.horizon is not None
                               or getattr(host, 'controller', None) is not None,
            revision=net.revision,
            node_states=nodes, established_topology_graph=graph, expand=expand,
            shared_capacity_pools_bps=pools)
        if net.indexed_fast_routes:
            # This projection assigns the same hierarchy object to every
            # device of an owner. No per-operator global scan is necessary.
            frame.intra_by_owner = getattr(self.network.topology, "intra_hierarchies", {})
        return frame

    def _policy(self):
        policy = getattr(self.host, "comm_policy", None)
        factors = tuple(getattr(policy, "link_bandwidth_factors", {}).items())
        return self.host.spec.routing_policy, factors

    def routes(self, frame):
        if self._forecast:
            _, _, _, template, router = self._forecast[0]
            if template.node_states is frame.node_states:
                bound = copy(router)
                bound.frame = frame
                bound.network = self.network
                if frame.expand is not None:
                    # The template is the initial local projection only.
                    # Lazy external route expansion must remain per router.
                    bound.adj = router.adj.copy()
                    bound.edges = router.edges.copy()
                    bound._capacity_views = WeakValueDictionary()
                else:
                    bound._capacity_views = None
                return bound
        router = TargetRoutes(self.network, frame)
        # Multiple Cells can look across the same physical boundary. Only
        # share the immutable starting graph for this exact supply object.
        # Each forecast still forks the real path table and runs selection.
        demand = frame.expand is not None and hasattr(self.host.net, "fast_device_index")
        prepared = frame.expand is None and hasattr(self.host.net, "prepared_route_frames")
        if (getattr(self, "_is_forecast", False) and frame.valid_until_s is not None
                and (prepared or demand)):
            template = copy(router)
            template.network = None
            template._capacity_views = None
            if demand:
                template.adj = router.adj.copy()
                template.edges = router.edges.copy()
                router._base_capacities = template._base_capacities = []
            states = self.host.net._path_route_cache.link_states
            self._forecast[:] = [(states, self.state_version(), self._policy(), copy(frame), template)]
        return router

    def candidate_path(self, source, target):
        return self.network.candidate_path(source, target)


class TargetRoutes(FrameRoutes):
    def __init__(self, network, frame):
        super().__init__(frame)
        self.network = network
        self._capacity_views = WeakValueDictionary() if getattr(frame, "expand", None) is not None else None
        self.routing_policy = network.host.spec.routing_policy
        for edge in self.edges.values():
            edge['shared_pool_coefficients'] = {
                pool: 1.0 for pool in edge['shared_pools'] if pool.startswith('device:')
            }

    def _expand(self, missing):
        from .path_budget import resource_capacities
        additional = self.frame.expand(missing)
        self._base_capacities = None
        self.frame.established_topology_graph += additional
        # Keep the witness and the live router on the same capacity map.
        complete = TargetRoutes(self.network, self.frame)
        self.adj.update(complete.adj)
        self.edges.update(complete.edges)
        for capacities in self._capacity_views.values():
            capacities.update(resource_capacities(complete, capacities.policy))

    def _select_route(self, source, target):
        a, b = self.network.resolve_pair(source, target)
        host = self.network.host
        net, now = host.net, host.now
        if hasattr(net, "fast_device_index"):
            # Only consult the regular path LRU at its own synchronization
            # tick. No path is pinned across a time, graph or policy change.
            cache = getattr(net, "_path_route_cache", None)
            if (cache is not None and cache.start is now and type(now) is Time
                    and cache.marker == (net.revision, id(net.edges), id(net.link_frames))
                    and self.routing_policy in ("min_hops", "min_propagation")
                    and getattr(self, "_checked_supply", None) == (cache, cache.snapshot_builds)
                    and a in net.nodes and b in net.nodes):
                key = (a, b, self.routing_policy, None, frozenset())
                found, route = cache.get(key)
                if found:
                    if route is None:
                        raise NoRouteError("no_current_route")
                    return route
        try:
            selected = net.select_route(a, b, now, self.routing_policy)
            if hasattr(net, "fast_device_index"):
                current = net._path_route_cache
                self._checked_supply = current, current.snapshot_builds
            return selected
        except NetworkUnavailable as error:
            raise NoRouteError(str(error)) from error

    def route(self, source, target, size, *, first_hop=None):
        if type(size) is not int or size < 0:
            raise ValueError('payload must be nonnegative integer bytes')
        selected = self._select_route(source, target)
        topology = self.network.topology
        path = tuple(topology.physical_path(selected.nodes))
        if first_hop is not None and (len(path) < 2 or path[1] != first_hop):
            raise ValueError('first_hop would change the retained routing policy')
        keys = []
        for link_id, first, second in selected.hops:
            src = topology.node_device[first]
            dst = topology.node_device[second]
            if src == dst:
                continue
            key = (link_id, src, dst)
            keys.append(key)
        missing = [key[0] for key in keys if key not in self.edges]
        if missing:
            if getattr(self.frame, "expand", None) is not None:
                self._expand(missing)
            if any(key not in self.edges for key in keys):
                raise NoRouteError('selected path is not simultaneously available')
        result = self._result(path, tuple(keys), size)
        result['target_route_legs'] = selected.hops
        result['routing_cost'] = selected.cost
        result['routing_distance_km'] = selected.distance_km
        return result

    def route_resources(self, route):
        # Native device routing crosses a terminal ingress/egress gate once.
        # The public projection puts that gate on both adjoining external
        # edges; charge it once, while retaining additive physical RF pools.
        seen = set()
        edges = super().route_resources(route)
        for edge in edges:
            pools = []
            for pool in edge['shared_pools']:
                if pool.startswith('device:'):
                    if pool in seen:
                        continue
                    seen.add(pool)
                pools.append(pool)
            edge['shared_pools'] = tuple(pools)
            edge['shared_pool_coefficients'] = {p: 1.0 for p in pools if p.startswith('device:')}
        return edges
