"""Serve the regenerated 128-Cell route frames over Final's Network RPC."""

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from k3_asp128_route_build import ACCESS, CROSS, GSL, PEER, RING


C_KM_S = 299792.458
KINDS = {RING: "ring", CROSS: "cross", ACCESS: "cell_access", GSL: "gsl", PEER: "cell_peer"}


class RouteUnavailable(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Edge:
    first: int
    second: int
    kind: int
    rate_bps: float
    distance_km: float

    def arrival_budget(self, payload_size):
        return self.distance_km / C_KM_S + 8.0 * payload_size / self.rate_bps

    def other(self, node):
        return self.second if node == self.first else self.first


class Frame:
    def __init__(self, path, npz, route_index, active_at, cell_members, direct_anchors):
        self.path = path
        self.positions = npz["positions"]
        first, second = npz["first"], npz["second"]
        distances = np.linalg.norm(self.positions[first] - self.positions[second], axis=1)
        self.links = {}
        self.attach = {}
        self.peers = {}
        self.route_index = route_index
        self.route_ids = route_ids = tuple(route_index)
        self.cell_members = cell_members
        self.direct_anchors = direct_anchors
        self._direct_summaries = {}
        gsl = []
        ready = npz.get("ready_s", np.zeros(len(first)))
        for a, b, kind, rate, distance, tick in zip(first, second, npz["kind"], npz["rates"], distances, ready, strict=True):
            if tick > active_at:
                continue
            a, b, kind = int(a), int(b), int(kind)
            edge = Edge(a, b, kind, float(rate), float(distance))
            key = min(a, b), max(a, b)
            if key in self.links:
                continue  # Same physical route between these relay satellites.
            self.links[key] = edge
            if kind == ACCESS:
                if a in self.attach:
                    raise ValueError(f"multiple external links for terminal in {path}: {a}")
                self.attach[a] = edge
            elif kind == GSL:
                gsl.append(edge)
            elif kind == PEER:
                self.peers[a] = self.peers[b] = edge
        relay_links = [edge for edge in self.links.values() if edge.kind in (RING, CROSS)]
        a = [route_index[edge.first] for edge in relay_links]
        b = [route_index[edge.second] for edge in relay_links]
        propagation = [edge.distance_km / C_KM_S for edge in relay_links]
        # Ground provides a source/target when evaluating one route. Directed
        # outgoing arcs prevent a shortest path from using any gateway as a transit hop.
        ga = [route_index[edge.first] for edge in gsl]
        gb = [route_index[edge.second] for edge in gsl]
        gd = [edge.distance_km / C_KM_S for edge in gsl]
        n = len(route_ids)
        self.graph = csr_matrix((propagation + propagation + gd, (a + b + ga, b + a + gb)), shape=(n, n))
        self.trees = {}

    def edge(self, first, second):
        return self.links.get((min(first, second), max(first, second)))

    def tree(self, relay):
        if relay not in self.trees:
            self.trees[relay] = dijkstra(self.graph, indices=self.route_index[relay], return_predecessors=True)
        return self.trees[relay]

    def attachments(self, node):
        if node in self.route_index:
            return [(node, ())]
        direct = self.attach.get(node)
        result = [(direct.other(node), (node,))] if direct is not None else []
        peer_link = self.peers.get(node)
        if peer_link is not None:
            peer = peer_link.other(node)
            if peer in self.route_index:
                result.append((peer, (node,)))
            elif (fallback := self.attach.get(peer)) is not None:
                result.append((fallback.other(peer), (node, peer)))
        return result

    def route(self, source, target, *, reverse_search=False):
        if source == target:
            return [source]
        for begin, prefix in self.attachments(source):
            for end, suffix in self.attachments(target):
                root, goal = (end, begin) if reverse_search else (begin, end)
                distances, parents = self.tree(root)
                goal = self.route_index[goal]
                if not math.isfinite(distances[goal]):
                    continue
                nodes = [self.route_ids[goal]]
                while nodes[-1] != root:
                    goal = parents[goal]
                    nodes.append(self.route_ids[goal])
                if not reverse_search:
                    nodes.reverse()
                return list(prefix) + nodes + list(reversed(suffix))
        raise RouteUnavailable("no eligible relay route in sampled frame")

    def upload_summaries(self, gateway, payload):
        if self.direct_anchors is not None:
            # In the paper graph the Cell ingress itself is in the shortest-path
            # tree. There are no additional attachment hops to price per payload.
            if gateway not in self._direct_summaries:
                distances, _ = self.tree(gateway)
                self._direct_summaries[gateway] = {
                    cell: distances[index] for cell, index in self.direct_anchors if math.isfinite(distances[index])
                }
            return self._direct_summaries[gateway]
        distances, _ = self.tree(gateway)
        summaries = {}
        for cell, members in self.cell_members.items():
            stage0 = members[0]
            for relay, approach in self.attachments(stage0):
                estimate = distances[self.route_index[relay]]
                if math.isfinite(estimate):
                    tail = list(approach) + [relay]
                    summaries[cell] = estimate + sum(self.edge(a, b).arrival_budget(payload) for a, b in zip(tail, tail[1:]))
                    break
        return summaries


class RouteFrames:
    def __init__(self, directory, start_s, horizon_s):
        self.directory = directory
        self.manifest = json.loads((directory / "manifest.json").read_text())
        m = self.manifest
        if m["schema"] != "final-k3-asp128-route-v1":
            raise ValueError("unexpected ASPLOS frame format")
        if not m["start_s"] <= start_s < horizon_s <= m["end_s"]:
            raise ValueError("requested interval lies outside the offline route bundle")
        self.start_s = start_s
        self.horizon_s = horizon_s
        self.time_origin = m["start_s"]
        self.step = m["step_s"]
        self.phases = tuple(m.get("phase_offsets_s", (0.0,)))
        self.nodes = tuple(m["nodes"])
        self.index = {name: index for index, name in enumerate(self.nodes)}
        self.gateways = set(m["gateways"])
        routing_nodes = m["relay_indices"] + [self.index[node] for node in m["gateways"]]
        self.route_index = {index: rank for rank, index in enumerate(routing_nodes)}
        self.members = {cell: tuple(self.index[sat] for sat in sats) for cell, sats in m["cells"].items()}
        self.stage_zero = np.array([members[0] for members in self.members.values()])
        self.direct_anchors = None
        if all(stages[0] in self.route_index for stages in self.members.values()):
            self.direct_anchors = tuple((cell, self.route_index[stages[0]]) for cell, stages in self.members.items())
        self._frame_data = lru_cache(maxsize=4)(self._load_frame_data)
        self.frame = lru_cache(maxsize=8)(self._read_frame)

    def _load_frame_data(self, at):
        path = self.directory / f"{at:06d}.npz"
        with np.load(path, allow_pickle=False) as npz:
            return path, dict(npz)

    def _read_frame(self, at, phase=None):
        path, data = self._frame_data(at)
        return Frame(path, data, self.route_index, at + (self.phases[-1] if phase is None else phase),
                     self.members, self.direct_anchors)

    def frame_time(self, t):
        return self.time_origin + math.floor((t - self.time_origin) / self.step) * self.step

    def phase(self, frame_s, t):
        boundary = tuple(frame_s + offset for offset in self.phases)
        next_index = bisect_right(boundary, t)
        next_s = boundary[next_index] if next_index < len(boundary) else frame_s + self.step
        return self.phases[next_index - 1], next_s

    def next_boundary(self, t):
        return self.phase(self.frame_time(t), t)[1]

    def distance(self, frame_s, at, u, v):
        positions = self._frame_data(frame_s)[1]["positions"]
        begin = positions[u] - positions[v]
        if at == frame_s:
            return float(np.linalg.norm(begin))
        following = self._frame_data(frame_s + self.step)[1]["positions"]
        end = following[u] - following[v]
        return float(np.linalg.norm(begin + (at - frame_s) / self.step * (end - begin)))

    def transfer(self, first, last, at, payload, *, reverse_search=False):
        now = at
        current = first
        path = []
        while current != last:
            if now >= self.horizon_s:
                raise RouteUnavailable("delivery would cross observation horizon")
            frame_s = self.frame_time(now)
            phase, boundary = self.phase(frame_s, now)
            frame = self.frame(frame_s, phase)
            try:
                nodes = frame.route(current, last, reverse_search=reverse_search)
            except RouteUnavailable:
                if not path:
                    raise
                now = boundary
                continue
            for u, v in zip(nodes, nodes[1:]):
                # A route is only used for departures within the frame on which it was found.
                if now >= boundary:
                    break
                edge = frame.edge(u, v)
                distance = self.distance(frame_s, now, u, v)
                finish = now + payload * 8.0 / edge.rate_bps
                arrival = finish + distance / C_KM_S
                if arrival > self.horizon_s:
                    raise RouteUnavailable("delivery would cross observation horizon")
                # A hop can straddle an allocation boundary only while its link remains assigned.
                check = boundary
                while check < arrival:
                    future_sample = self.frame_time(check)
                    future_phase, next_s = self.phase(future_sample, check)
                    future = self.frame(future_sample, future_phase).edge(u, v)
                    if future is None or future.kind != edge.kind or future.rate_bps != edge.rate_bps:
                        now = check
                        break
                    check = next_s
                else:
                    source_id, target_id = self.nodes[u], self.nodes[v]
                    kind = KINDS[edge.kind]
                    p1, p2 = self.nodes[edge.first], self.nodes[edge.second]
                    link_id = f"{kind}:{p1}:{p2}"
                    path.append(dict(source_node_id=source_id, target_node_id=target_id, link_id=link_id,
                                     kind=kind, distance_km=distance, bandwidth_bps=edge.rate_bps,
                                     payload_bytes=payload, start_s=now, finish_s=finish, arrival_s=arrival,
                                     propagation_delay_s=distance / C_KM_S, transmission_s=finish - now,
                                     attributes_time_s=frame_s))
                    current, now = v, arrival
                    continue
                break
        return now, path

    def route_result(self, cell, gateway, t, size, *, upload, return_from_exit=False):
        stages = self.members[cell]
        if upload:
            first, last = gateway, stages[0]
        else:
            first, last = stages[0 if return_from_exit else 1], gateway
        finish, hops = self.transfer(first, last, t, size, reverse_search=not upload)
        return dict(cell_id=cell, members=self.manifest["cells"][cell], start_s=t, end_s=finish, hops=hops)

    def run_command(self, query):
        t, size = float(query["time_s"]), query["bytes"]
        if not self.start_s <= t < self.horizon_s:
            raise RouteUnavailable("request at observation boundary")
        if type(size) is not int or size < 0 or query["gateway"] not in self.gateways:
            raise ValueError("route needs non-negative integer bytes and a declared gateway")
        gateway = self.index[query["gateway"]]
        action = query["action"]
        if action in ("return", "return_from_exit"):
            return self.route_result(query["cell_id"], gateway, t, size, upload=False,
                                     return_from_exit=action == "return_from_exit")
        if action not in ("upload", "preview_upload"):
            raise ValueError("unsupported Network action")
        frame_s = self.frame_time(t)
        frame = self.frame(frame_s, self.phase(frame_s, t)[0])
        if query.get("fixed_cell_id") and action == "upload":
            value = self.route_result(query["fixed_cell_id"], gateway, t, size, upload=True)
            return dict(value, selection_policy=query.get("policy", "fixed"))
        summaries = frame.upload_summaries(gateway, size)
        if not summaries:
            raise RouteUnavailable("no reachable Cell in sampled frame")
        if action == "preview_upload":
            if query.get("summary_only"):
                # For load/KV-only decisions this is a reachability filter. The winner is routed again.
                return dict(candidates=[dict(cell_id=cell, start_s=t, end_s=t + estimate,
                                             members=self.manifest["cells"][cell])
                                        for cell, estimate in summaries.items()], preview_sampled=True)
            paths = []
            for cell in summaries:
                try:
                    result = self.route_result(cell, gateway, t, size, upload=True)
                except RouteUnavailable:
                    continue
                paths.append(dict(result, selection_policy="state_aware"))
            if not paths:
                raise RouteUnavailable("no Cell reachable before the observation horizon")
            return dict(candidates=paths)
        policy = query.get("policy", "nearest")
        if policy != "nearest":
            raise ValueError(f"unsupported direct selection policy {policy!r}")
        positions = frame.positions
        offset = positions[self.stage_zero] - positions[gateway]
        if t > frame_s:
            following = self._frame_data(frame_s + self.step)[1]["positions"]
            final_offset = following[self.stage_zero] - following[gateway]
            offset += (t - frame_s) / self.step * (final_offset - offset)
        distance2 = np.einsum("ij,ij->i", offset, offset)
        nearest = [(distance, cell) for cell, distance in zip(self.members, distance2, strict=True) if cell in summaries]
        origin = min(nearest)
        try:
            return dict(self.route_result(origin[1], gateway, t, size, upload=True), selection_policy=policy)
        except RouteUnavailable:
            # Near a link boundary the nearest route can fail. Preserve the
            # original distance/Cell-ID ordering for those remaining routes.
            nearest.remove(origin)
        for _, cell in sorted(nearest):
            try:
                return dict(self.route_result(cell, gateway, t, size, upload=True), selection_policy=policy)
            except RouteUnavailable:
                continue
        raise RouteUnavailable("no Cell reachable before the observation horizon")


def serve():
    started = perf_counter()
    router = RouteFrames(Path(os.environ["ASTER_OFFLINE"]),
                         float(os.environ["ASTER_ROOFLINE_NETWORK_OFFSET"]),
                         float(os.environ["ASTER_NETWORK_HORIZON_S"]))
    m = router.manifest
    ready = dict(ready=True, routing_policy="min_propagation", routing_source="ASPLOS 128 Cell SGP4 offline frames",
                 horizon_s=router.horizon_s, validated_horizon_s=router.horizon_s,
                 network_absolute_start_s=router.start_s, network_init_s=perf_counter() - started,
                 network_timeline_scope="sampled matching, per-hop checks across frames, exclusive rate per flow",
                 cells=m["cells"], gateways=m["gateways"], frame_step_s=m["step_s"], epoch_utc=m["epoch_utc"],
                 offline_manifest=str(router.directory / "manifest.json"),
                 topology=m.get("topology", "declared relay proxy"))
    print(json.dumps(ready, separators=(",", ":")), flush=True)
    for line in sys.stdin:
        try:
            query = json.loads(line)
            reply = dict(ok=True, result=router.run_command(query))
        except RouteUnavailable as error:
            next_frame = router.next_boundary(float(query["time_s"]))
            retry = next_frame if next_frame < router.horizon_s else None
            reply = dict(ok=True, result=dict(status="no_route", retry_at_s=retry, reason=str(error)))
        except Exception as error:
            reply = dict(ok=False, error=repr(error))
        print(json.dumps(reply, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["serve"]:
        raise SystemExit("usage: k3_asp128_routes.py serve")
    serve()
