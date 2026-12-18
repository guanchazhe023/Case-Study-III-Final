"""Indexed Fast device routing. Resolve only edges visited by native search.

A physical snapshot covers a single interval. A lookup of an unseen source
expands ALL of its outgoing edges, including links outside the compute Cell.
The search, path tie breakers and retained-route rules stay with the engine.
"""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping
from math import isfinite
from astermind.engine.policies.routing import RoutingEdge


class DeviceIndex:
    def __init__(self, net):
        self.net = net
        self.current = None
        self.marker = net.revision, id(net.edges), id(net.link_frames)
        owners = {device.satellite for device in net.topology.devices.values() if device.kind == "gpu"}
        self.neighbors = defaultdict(list)
        self.by_pair = defaultdict(list)
        self.local = []
        for edge in net.edges:
            a, b = edge["endpoint_a"], edge["endpoint_b"]
            if net.owner[a] in owners and net.owner[b] in owners:
                self.local.append(edge)
            else:
                self.by_pair[self.pair(edge)].append(edge)
            self.neighbors[a].append(edge)
            self.neighbors[b].append(edge)

    def pair(self, edge):
        devices = self.net.topology.node_device
        return frozenset((devices[edge["endpoint_a"]], devices[edge["endpoint_b"]]))

    def at(self, time_s, deadline):
        # The live host and read-only forecasts share only the supply.
        # Selected paths and their eviction order stay private on each fork.
        rows = self.current
        if rows is None or not rows.at <= time_s < rows.deadline or deadline != rows.deadline:
            rows = self.current = DeviceRows(self.net, time_s, deadline, self)
        return rows


class Outgoing(Mapping):
    def __init__(self, graph):
        self.graph = graph

    def __getitem__(self, node):
        result = self.graph.outgoing(node)
        if not result:
            raise KeyError(node)
        return result

    def __iter__(self):
        return (node for node in self.graph.index.neighbors if self.graph.outgoing(node))

    def __len__(self):
        return sum(1 for _ in self)


class DeviceRows(Mapping):
    def __init__(self, net, at, deadline, index):
        self.deadline = deadline
        self.adjacency = Outgoing(self)
        self.net = net
        self.at = at
        self.index = index
        self.states = {}
        self.directions = {}
        self.usable = {}
        self.rows = {}
        for edge in index.local:
            self.read(edge)

    def read(self, edge):
        link = edge["link_id"]
        if link in self.states:
            return
        net, at = self.net, self.at
        row = net.link_at(link, at)
        self.states[link] = row
        if row["state"] != "UP":
            return
        distance = net.distance(edge, at)
        if not isfinite(distance) or distance < 0:
            raise ValueError("routing distance must be finite and nonnegative")
        a, b = edge["endpoint_a"], edge["endpoint_b"]
        for source, target in ((a, b), (b, a)):
            if not net.allows_hop(source, target):
                continue
            attrs = net.directional_attributes(edge, source, target, at)
            key = link, source, target
            self.directions[key] = attrs
            if (row.get("ready_s", net.start_s) <= at and attrs["bandwidth_bps"] > 0
                    and not attrs.get("direction_blocked")):
                self.usable[key] = RoutingEdge(link, source, target, distance)

    def __getitem__(self, hop):
        self.read(self.net.edge_by_id[hop[0]])
        return self.usable[hop]

    def __iter__(self):
        self.load_all()
        return iter(self.usable)

    def __len__(self):
        self.load_all()
        return len(self.usable)

    def unavailable(self, link):
        # For external candidates, consult the offline connection-state
        # history first. Reading geometry cannot turn a non-UP link on.
        net, at = self.net, self.at
        if link in self.states:
            return self.states[link]["state"] != "UP"
        if net.physical is None or link not in net.link_times:
            return False
        history = net.link_frames[link]
        i = bisect_right(net.link_times[link], at) - 1
        return 0 <= i < len(history) and history[i]["state"] != "UP"

    def outgoing(self, node):
        if node not in self.rows:
            self.net.use_link_state_window(self.at)
            items = []
            for edge in self.index.neighbors.get(node, ()):
                if self.unavailable(edge["link_id"]):
                    continue
                self.read(edge)
                a, b = edge["endpoint_a"], edge["endpoint_b"]
                hop = self.usable.get((edge["link_id"], node, b if a == node else a))
                if hop is not None:
                    items.append(hop)
            self.rows[node] = tuple(sorted(items, key=lambda e: (e.target, e.link_id)))
        return self.rows[node]

    def load_all(self):
        for edge in self.net.edges:
            self.read(edge)
