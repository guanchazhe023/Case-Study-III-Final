"""Fig.9 adapter. Per-worker mapping to distinct global orbital positions and optional energy."""

from zbase import *
import math, bisect, hashlib, statistics
from functools import lru_cache
from k3_policy import SelectionPolicy, Candidate, local_prefix


class Profile:
    def __init__(
        self,
        sim,
        rows,
        weights,
        perm,
        gateways,
        positions,
        account=True,
        kind="original",
    ):
        self.kind = kind
        self.cursor = 0
        self.epoch = -1
        self.updates = []
        self.s = sim
        self.byid = {r["request_id"]: r for r in rows}
        self.weights = weights
        self.start = rows[0]["start"]
        self.cells = list(sim.cells)
        self.clock = Counter()
        self.calls = Counter()
        self.counts = Counter()
        self.audit = []
        self.hits = 0
        self.gw = {row["gateway_id"]: row for row in gateways}
        self.start = rows[0]["start"]
        self.cells = list(perm)
        self.perm = perm
        self.positions = positions
        self.delay = lru_cache(maxsize=16384)(self.delay)
        self.battery = None
        if account:
            from energy import Power

            self.battery = Power(self)
            sim._gx_battery = self.battery
        self.s._submit = self.transport

    def frame(self, at):
        t = self.start + at
        assert 0 <= t <= 172800
        k = int(t // 60)
        return k + int(t - 60 * k > 30)

    def delay(self, frame, gw, c):
        r = self.gw[gw]
        la = math.radians(r["lat_deg"])
        lo = math.radians(r["lon_deg"])
        a = (math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la))
        x = self.positions[self.perm[c], frame]
        norm = math.sqrt(sum(z * z for z in x))
        ang = math.acos(min(1.0, max(-1.0, sum(u * (v / norm) for u, v in zip(a, x)))))
        return (450 + (6378.137 + 450) * ang + abs(norm - 6378.137 - 450)) / 299792.458

    def route(self, c, gw, at, size, up=True):
        start = self.start + at
        tx = size * 8 / 1.0e9
        delay = self.delay(self.frame(at), gw, c) + tx
        a, b = (gw, c + "-sat0") if up else (c + "-sat1", gw)
        return dict(
            absolute_end_s=start + delay,
            delay=delay,
            hops=[
                dict(
                    source_node_id=a,
                    target_node_id=b,
                    start_s=start,
                    finish_s=start + tx,
                    payload_bytes=size,
                )
            ],
        )

    def transport(self, source, target, size, operation, request_id, callback):
        now = float(self.s.loop.now_s)
        r = self.byid[request_id]
        c = self.s.state[request_id]["cell"]
        assert operation in ("request_input", "request_output")
        up = operation == "request_input"
        route = self.route(c, r["gateway_id"], now, size, up)
        if self.battery:
            self.battery.watch(c, route["absolute_end_s"])
        self.calls[operation] += 1
        self.s.loop.schedule(
            self.s.loop.now_s + Time(route["delay"]),
            0,
            "arc:" + operation,
            lambda: callback() if self.s._attempt_current(request_id, 0) else None,
        )
