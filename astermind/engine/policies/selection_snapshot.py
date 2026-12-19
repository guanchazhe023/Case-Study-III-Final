"""Case-local Gateway -> Cell supply for Fast admission, independent of traffic."""
from bisect import bisect_right
from collections import OrderedDict
from math import dist
from time import perf_counter

from astermind.engine.clock import Time
from astermind.engine.policies.routing import route_from_tree, satellite_hop_tree
from astermind.engine.state.route_cache import PathRouteCache


class SelectionSnapshots:
    # Bound the retained trees for dense, day-long multi-gateway workloads.
    # Overflow and unplanned retries use the live graph for the current window.
    MAX_RECORDS = 500_000

    def __init__(self, engine):
        started = perf_counter()
        self.network = engine.network
        net = engine.host.net
        self.version = self.network.communication_policy.network.state_version()
        self.cells = engine.config.cells
        self.max_length = max(c.max_model_len for c in self.cells)
        self.live_limit = max(1, self.MAX_RECORDS // (len(net.nodes) + len(self.cells)))
        self.tables = {}
        self.live = OrderedDict()
        self.active = None
        self.stats = dict(offline_rows=0, live_rows=0, requests=0, candidates=0,
                          route_inserts=0, offline_requests=0)
        physical = net.physical
        samples = getattr(physical, "sample_times", {})
        self.times = sorted(set(net.environment_times).union(
            t for times in samples.values() for t in times))
        # Read only the supply. In particular, do not advance the live router,
        # schedule any frame events or seed paths for future requests here.
        snapshot = PathRouteCache()
        windows = {}
        for req in engine.config.requests:
            if req.cell is not None or req.input_tokens + req.output_tokens > self.max_length:
                continue
            at = Time.from_ns(req.arrival_ns)
            if net.start_s <= at < net.end_s:
                windows.setdefault(self._key(at, req.user_device), at)
        records = 0
        for key, at in sorted(windows.items(), key=lambda item: item[1]):
            if records + len(net.nodes) + len(self.cells) > self.MAX_RECORDS:
                break
            snapshot.synchronize(net, at)
            table = self._build(snapshot, at, key[1])
            self.tables[key] = table
            if table is not None:
                records += len(table[0]) + len(table[1])
                self.stats["offline_rows"] += 1
        self.stats["build_s"] = perf_counter() - started

    def _key(self, at, gateway):
        return bisect_right(self.times, at), gateway

    def _build(self, snapshot, at, gateway):
        net = self.network.host.net
        pairs = []
        source = None
        for cell in self.cells:
            a, b = self.network.resolve_pair(gateway, cell.ingress_device)
            if net.owner[b] in net.ground_owners or source not in (None, a):
                return None
            source = a
            pairs.append((cell, (a, b, "min_hops", None, frozenset())))
        tree = satellite_hop_tree(net, snapshot, source)
        first = net.position(source, at) if any(k[1] in tree for _, k in pairs) else None
        rows = []
        for cell, key in pairs:
            last = net.position(key[1], at) if key[1] in tree else None
            distance = dist(first, last) if first is not None and last is not None else None
            rows.append((cell.id, cell.max_model_len, key, distance))
        return tree, rows

    def _table(self, gateway, now):
        # One refresh per request preserves frame notifications at their old tick.
        routes = self.network.communication_policy._refresh()
        net = self.network.host.net
        cache = net.path_route_snapshot(now)
        key = self._key(now, gateway)
        active = cache, cache.snapshot_builds, key[0], routes
        if active != self.active:
            self.active = active
            self.live.clear()
            # Validate the device projection once, including capacity gates.
            device = self.network.topology.node_device
            self.valid = all(device[a] == device[b] or
                             (link, device[a], device[b]) in routes.edges
                             for link, a, b in cache.edges)
        if not self.valid:
            return None
        if cache.marker == self.version and key in self.tables:
            table = self.tables[key]
            if table is not None:
                self.stats["offline_requests"] += 1
        else:
            if gateway not in self.live:
                self.live[gateway] = self._build(cache, now, gateway)
                self.stats["live_rows"] += 1
                if len(self.live) > self.live_limit:
                    self.live.popitem(last=False)
            self.live.move_to_end(gateway)
            table = self.live[gateway]
        return (cache, *table) if table is not None else None

    def select(self, engine, request):
        """Return None to use the general selector for unsupported queries."""
        from astermind.engine.policies.scheduling import NoReachableCell

        now = engine.loop.now_s
        net = engine.host.net
        if request.cell is not None or not net.start_s <= now < net.end_s:
            return None
        tokens = request.input_tokens + request.output_tokens
        if tokens > self.max_length:
            return None
        data = self._table(request.user_device, now)
        if data is None:
            return None
        cache, tree, rows = data
        loads = getattr(engine, "_case_study_load", None)
        best = None
        count = inserts = 0
        for cell_id, limit, key, distance in rows:
            if tokens > limit:
                continue
            count += 1
            # Keep the same order, negative hits and evictions as select_route.
            # A still-valid path survives a new shortcut between orbit samples.
            found, route = cache.get(key)
            if not found:
                route = route_from_tree(tree, key[1])
                cache.remember(key, route)
                inserts += 1
            if route is None:
                continue
            score = (loads[cell_id] if loads is not None else 0,
                     route.distance_km if distance is None else distance, cell_id)
            if best is None or score < best:
                best = score
        self.stats["requests"] += 1
        self.stats["candidates"] += count
        self.stats["route_inserts"] += inserts
        if best is None:
            raise NoReachableCell(f"No reachable Cell for {request.id}")
        return engine._cell_configs[best[-1]]
