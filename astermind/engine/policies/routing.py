"""Snapshot path selection, plus the separate legacy offline transfer forecast."""
import heapq
import math
import re
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True)
class RoutingEdge:
    link_id: str
    source: str
    target: str
    distance_km: float

    @property
    def key(self):
        return self.link_id, self.source, self.target


@dataclass(frozen=True)
class RoutingGraph:
    """Read-only, currently usable directed links; no traffic or payload inputs."""
    adjacency: object
    time_s: object


class _QueryAdjacency(Mapping):
    """Read-only endpoint restrictions over a shared snapshot, never a graph copy.

    Built-in searches test only newly visited neighbors. Custom selectors retain
    the same filtered Mapping contract and materialize only rows they request.
    """
    def __init__(self, base, net, source, target, kinds, avoid_nodes):
        self.base, self.net = base, net
        self.source, self.target = source, target
        self.kinds, self.avoid_nodes = kinds, avoid_nodes

    def node_allowed(self, node):
        return node not in self.avoid_nodes and (
            node == self.source or self.net.route_node_allowed(node, self.source, self.target))

    def allows(self, edge):
        return self.node_allowed(edge.target) and (
            self.kinds is None or self.net.edge_by_id[edge.link_id]['kind'] in self.kinds)

    def candidates(self, node):
        return self.base.get(node, ()) if self.node_allowed(node) else ()

    def __getitem__(self, node):
        if node not in self.base or not self.node_allowed(node):
            raise KeyError(node)
        return tuple(edge for edge in self.base[node] if self.allows(edge))

    def __iter__(self):
        return (node for node in self.base if self.node_allowed(node))

    def __len__(self):
        return sum(1 for _ in self)


@dataclass(frozen=True)
class SelectedRoute:
    nodes: tuple
    hops: tuple
    distance_km: float
    policy: str

    @property
    def cost(self):
        return self.distance_km if self.policy == "min_propagation" else len(self.hops)


_ROUTING_POLICIES = {}


def register_routing_policy(name, selector):
    """Register trusted application code before starting a Simulation.

    selector(graph, source, target) returns node IDs, or None if unreachable.
    Paths are validated before use. JSON never imports or executes plugin code.
    """
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,127}", name):
        raise ValueError("invalid routing policy name")
    if not callable(selector) or name in _ROUTING_POLICIES:
        raise ValueError(f"routing policy must be callable and registered once: {name}")
    _ROUTING_POLICIES[name] = selector


def get_routing_policy(name):
    try:
        return _ROUTING_POLICIES[name]
    except KeyError:
        raise ValueError(f"Unregistered routing policy {name!r}; register_routing_policy() before starting the runtime") from None


def _unwind(parent, source, target):
    if target not in parent:
        return None
    path = [target]
    while path[-1] != source:
        path.append(parent[path[-1]])
    return tuple(reversed(path))


def _hop_tree(adjacency, source, target=None, *, retain_edges=False):
    """Share BFS discovery and tie order between a point query and an entire row."""
    restricted = isinstance(adjacency, _QueryAdjacency)
    neighbors = adjacency.candidates if restricted else lambda node: adjacency.get(node, ())
    parent, queue = {source: None}, deque([source])
    while queue:
        node = queue.popleft()
        if node == target:
            break
        for edge in neighbors(node):
            if edge.target not in parent and (not restricted or adjacency.allows(edge)):
                parent[edge.target] = edge if retain_edges else node
                queue.append(edge.target)
    return parent


def min_hops(graph, source, target):
    return _unwind(_hop_tree(graph.adjacency, source, target), source, target)


def satellite_hop_tree(net, snapshot, source):
    """All non-ground targets share the same ground-transit restriction."""
    adjacency = _QueryAdjacency(snapshot.adjacency, net, source, source, None, frozenset())
    return _hop_tree(adjacency, source, retain_edges=True)


def route_from_tree(tree, target):
    """Materialize the native LRU entry only when this pair is first queried."""
    if target not in tree:
        return None
    nodes, edges = [target], []
    while (edge := tree[nodes[-1]]) is not None:
        edges.append(edge)
        nodes.append(edge.source)
    edges.reverse()
    distance = 0.0
    for edge in edges:
        distance += edge.distance_km
    return SelectedRoute(tuple(reversed(nodes)), tuple(e.key for e in edges), distance, "min_hops")


def min_propagation(graph, source, target):
    adjacency = graph.adjacency
    restricted = isinstance(adjacency, _QueryAdjacency)
    neighbors = adjacency.candidates if restricted else lambda node: adjacency.get(node, ())
    parent, costs, queue = {source: None}, {source: 0.0}, [(0.0, source)]
    while queue:
        cost, node = heapq.heappop(queue)
        if cost != costs[node]:
            continue
        if node == target:
            return _unwind(parent, source, target)
        for edge in neighbors(node):
            candidate = cost + edge.distance_km
            if candidate < costs.get(edge.target, math.inf) and (not restricted or adjacency.allows(edge)):
                parent[edge.target], costs[edge.target] = node, candidate
                heapq.heappush(queue, (candidate, edge.target))
    return None


register_routing_policy("min_hops", min_hops)
register_routing_policy("min_propagation", min_propagation)


def select_route(net, source, target, time_s, policy="min_hops", *, kinds=None, avoid_nodes=()):
    """Look up a path; search only on a miss or engine-controlled invalidation."""
    from astermind.engine.state.network import NetworkUnavailable

    selector = get_routing_policy(policy)
    if source not in net.nodes or target not in net.nodes or not net.start_s <= time_s < net.end_s:
        raise NetworkUnavailable("route_endpoint_or_time_unavailable")
    cache = net.path_route_snapshot(time_s)
    kinds = None if kinds is None else frozenset(kinds)
    avoid_nodes = frozenset(avoid_nodes or ())
    key = (source, target, policy, kinds, avoid_nodes)
    found, result = cache.get(key)
    if not found:
        adjacency = _QueryAdjacency(cache.adjacency, net, source, target, kinds, avoid_nodes)
        graph = RoutingGraph(adjacency, time_s)
        cache.searches += 1
        started = perf_counter()
        try:
            nodes = selector(graph, source, target)
        finally:
            cache.search_wall_s += perf_counter() - started
        result = None
        if nodes is not None:
            nodes = tuple(nodes)
            if not nodes or nodes[0] != source or nodes[-1] != target or len(set(nodes)) != len(nodes):
                raise ValueError(f"routing policy {policy!r} returned invalid endpoints or a cycle")
            hops, distance = [], 0.0
            for a, b in zip(nodes, nodes[1:]):
                options = [e for e in adjacency.get(a, ()) if e.target == b]
                if not options:
                    raise ValueError(f"routing policy {policy!r} returned an unavailable/forbidden hop: {a}->{b}")
                edge = min(options, key=lambda e: (e.distance_km, e.link_id)) if policy == 'min_propagation' else options[0]
                hops.append(edge.key)
                distance += edge.distance_km
            result = SelectedRoute(nodes, tuple(hops), distance, policy)
        cache.remember(key, result)
    if result is None:
        raise NetworkUnavailable("no_current_route")
    return result

def _flow_leg_budget(net, leg, query_time):
    """Snapshot equal-share estimate; never admits or reserves a flow."""
    from astermind.engine.state.network import C_KM_PER_S
    source, target = leg['source_node_id'], leg['target_node_id']
    edge = net.edge_by_id[leg['link_id']]
    at = query_time
    rate = net.directional_attributes(edge, source, target, at)['bandwidth_bps']
    # Retain future-contact feasibility, using its first service capacity
    # when the current snapshot has no capacity.
    if rate <= 0:
        at = leg['segments'][0]['start_s']
        rate = net.directional_attributes(edge, source, target, at)['bandwidth_bps']
    rate /= 1 + net.shared_load.get((leg['link_id'], source, target), 0)
    for pool in net.pools_for_hop(source, target):
        rate = min(rate, net.pool_capacities[pool] /
                   (1 + net.shared_pool_load.get(pool, 0)))
    return net.distance(edge, at) / C_KM_PER_S, rate


def _flow_forecast(net, path, query_time, payload_bytes):
    delay, rate = 0.0, math.inf
    for leg in path:
        propagation, capacity = _flow_leg_budget(net, leg, query_time)
        delay += propagation + leg['queue_wait_s']
        rate = min(rate, capacity)
    return query_time + delay + (8 * payload_bytes / rate if rate > 0 else math.inf)


def route_transfer(
    self,
    source: str,
    target: str,
    time_s: float,
    payload_bytes: float,
    policy: str = "earliest_arrival",
    *,
    commit: bool = False,
    allow_wait: bool = True,
    kinds: set[str] | None = None,
    avoid_nodes: set[str] | None = None,
    recompute: bool = False,
) -> tuple[float, tuple[dict, ...]]:
    """Reuse a selected path; recompute current leg timing on every call.

    Policies choose the initial path. Traffic alone does not change it.
    Physical changes invalidate only cached paths using changed links.
    ``recompute=True`` bypasses persistence for an explicit fresh search.
    A path that cannot carry this payload also falls back to a fresh search.
    """
    from astermind.engine.state.network import NetworkUnavailable

    if policy not in {"min_hops", "min_propagation", "earliest_arrival"}:
        raise ValueError("unsupported routing policy")
    if not math.isfinite(payload_bytes) or payload_bytes < 0:
        raise ValueError("payload_bytes must be finite and nonnegative")
    if (
        source not in self.nodes
        or target not in self.nodes
        or not self.start_s <= time_s < self.end_s
    ):
        raise NetworkUnavailable("route_endpoint_or_time_unavailable")
    from astermind.engine.state.route_cache import PersistentRouteCache

    if not hasattr(self, '_route_cache'):
        self._route_cache = PersistentRouteCache()
    route_cache = self._route_cache
    route_key = route_cache.key(source, target, policy, allow_wait, kinds, avoid_nodes)
    selected = None if recompute else route_cache.get(self, route_key, time_s)
    if selected is not None:
        _, hops = selected
        arrival, replay = time_s, []
        for link_id, first, second in hops:
            leg = self._edge_transfer(
                link_id, first, second, arrival, payload_bytes, allow_wait
            )
            if leg is None:
                break
            replay.append(leg)
            arrival = leg['arrival_s']
        else:
            route_cache.hits += 1
            if commit:
                for leg in replay:
                    self.reserve(leg)
            estimate = (_flow_forecast(self, replay, time_s, payload_bytes)
                        if policy == 'earliest_arrival' and not commit else arrival)
            return estimate, tuple(replay)
        # A long transfer may no longer fit its contact window. Search for
        # a feasible alternative without caching failed timing predictions.
        route_cache.replay_failures += 1
    route_cache.searches += 1
    adjacency = self._routing_adjacency(kinds)
    # Device ports share their satellite/ground owner. Orbital graph nodes
    # already represent those owners. Only crossing owners counts as a hop.
    owners = getattr(self, 'owner', {})
    queue = [(0.0, time_s, (source,), 0, (), 0.0, math.inf)]
    labels = {}
    serial = 0
    while queue:
        cost, arrival, nodes, _, path, flow_delay, bottleneck = heapq.heappop(queue)
        node = nodes[-1]
        if node == target:
            if not recompute:
                route_cache.remember(self, route_key, path, time_s)
            if commit:
                for leg in path:
                    self.reserve(leg)
            estimate = time_s + cost if policy == 'earliest_arrival' and not commit else arrival
            return estimate, path
        prior = labels.setdefault(node, [])
        # Prefix scores alone cannot dominate a wider bottleneck: a later
        # narrow link can reverse the ranking of two prefixes.
        label = ((flow_delay, -bottleneck, arrival) if policy == 'earliest_arrival'
                 else (cost, arrival))
        if any(all(a <= b for a, b in zip(old, label)) for old in prior):
            continue
        prior[:] = [old for old in prior if not all(a <= b for a, b in zip(label, old))]
        prior.append(label)
        for neighbor, link_id in adjacency.get(node, ()):
            if (
                neighbor in nodes
                or neighbor in (avoid_nodes or ())
                or not self.route_node_allowed(neighbor, source, target)
            ):
                continue
            leg = self._edge_transfer(
                link_id, node, neighbor, arrival, payload_bytes, allow_wait
            )
            if leg is None:
                continue
            extra = (
                float(owners.get(node, node) != owners.get(neighbor, neighbor))
                if policy == "min_hops"
                else leg["propagation_delay_s"]
                if policy == "min_propagation"
                else leg["arrival_s"] - arrival
            )
            next_delay, next_bottleneck = flow_delay, bottleneck
            next_cost = cost + extra
            if policy == 'earliest_arrival':
                propagation, rate = _flow_leg_budget(self, leg, time_s)
                next_delay += propagation + leg['queue_wait_s']
                next_bottleneck = min(bottleneck, rate)
                if next_bottleneck <= 0:
                    continue
                next_cost = next_delay + 8 * payload_bytes / next_bottleneck
            serial += 1
            heapq.heappush(
                queue,
                (
                    next_cost,
                    leg["arrival_s"],
                    (*nodes, neighbor),
                    serial,
                    (*path, leg),
                    next_delay,
                    next_bottleneck,
                ),
            )
    raise NetworkUnavailable("no_feasible_dynamic_route")

