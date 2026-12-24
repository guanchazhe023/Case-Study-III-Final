"""Per-satellite bus, idle and dynamic load. Times in seconds, energy in joules."""

from bisect import bisect_right
from collections import Counter
from pathlib import Path
import json, os
import gxusage

BUS = 70.0
IDLE = 8 * 120.9
ETA = 0.95
SHARES = (38 / 78, 40 / 78)
RESTART = 30 * IDLE / ETA
HORIZON = 172800.0


class Pair:
    def __init__(self, curves, wh, panel, start=0.0):
        self.capacity = wh * 3600.0
        self.solar = panel
        self.energy = [self.capacity] * 2
        self.minimum = [self.capacity] * 2
        self.sun = curves
        self.times = [[x[0] for x in c] for c in curves]
        self.time = start
        self.online = True
        self.spans = []
        self.dynamic = [0.0, 0.0]
        self.base = [0.0, 0.0]
        self.delta = [0.0, 0.0]
        self.cycles = []
        if panel <= BUS or any(x[0] != 0 for x in self.times):
            raise ValueError("Invalid orbit or solar power")
        if any(self.floor(j, start) > self.capacity for j in range(2)):
            raise ValueError("Platform reserve exceeds capacity")

    def phase(self, j, t):
        i = bisect_right(self.times[j], t) - 1
        return self.sun[j][i][1], self.times[j][i + 1] if i + 1 < len(
            self.times[j]
        ) else HORIZON

    def floor(self, j, t):
        light, end = self.phase(j, t)
        # In daylight, only count future charging achievable with the GPU off.
        if light:
            until = self.phase(j, end)[1]
            reserve = max(
                0.0, (until - end) * BUS / ETA - (end - t) * (self.solar - BUS) * ETA
            )
        else:
            reserve = (end - t) * BUS / ETA
        return 0.70 * self.capacity + reserve

    def project(self, end, *, commit=False, extra=0.0):
        """Integrate constant-power segments. Stop exactly at the first safety limit."""
        if end > HORIZON or end < self.time - 1e-8:
            raise ValueError((self.time, end))
        t = self.time
        energy = self.energy[:]
        margin = min(energy[j] - self.floor(j, t) for j in range(2))
        edges = {end}
        for times in self.times:
            edges.update(times[bisect_right(times, t) : bisect_right(times, end)])
        for a, b, _, _ in self.spans:
            edges.update(x for x in (a, b) if t < x < end)
        for u in sorted(edges):
            if u <= t:
                continue
            dyn = [extra * s for s in SHARES]
            for a, b, j, w in self.spans:
                if a <= t < b:
                    dyn[j] += w
            base = BUS + (IDLE if self.online else 0.0)
            rates = []
            for j in range(2):
                net = self.solar * self.phase(j, t)[0] - base - dyn[j]
                rates.append(net * ETA if net >= 0 else net / ETA)
            hit = None
            for j in range(2):
                slack = lambda x: (
                    min(self.capacity, energy[j] + rates[j] * (x - t))
                    - self.floor(j, x)
                )
                if slack(u) <= 0:
                    if not self.online:
                        if slack(u) < -1e-4:
                            raise ValueError("Insufficient platform power")
                        continue
                    lo, hi = t, u
                    for _ in range(42):
                        m = (lo + hi) * 0.5
                        if slack(m) > 0:
                            lo = m
                        else:
                            hi = m
                    hit = hi if hit is None else min(hit, hi)
            if hit is not None:
                u = hit
            for j in range(2):
                old = energy[j]
                energy[j] = min(self.capacity, old + rates[j] * (u - t))
                margin = min(margin, energy[j] - self.floor(j, u))
                if commit:
                    self.minimum[j] = min(self.minimum[j], energy[j])
                    self.dynamic[j] += dyn[j] * (u - t)
                    self.base[j] += base * (u - t)
                    self.delta[j] += energy[j] - old
            t = u
            if hit is not None:
                break
        if commit:
            self.time = t
            self.energy = energy
            self.spans = [x for x in self.spans if x[1] > t]
        return margin, t

    def advance(self, t):
        margin, at = self.project(t, commit=True)
        if self.online and margin <= 1e-6:
            self.online = False
            self.spans = []
            self.cycles.append(["off", at])
            self.project(t, commit=True)
            return at

    def restart(self):
        if not self.online and all(
            self.energy[j] - self.floor(j, self.time) > RESTART for j in range(2)
        ):
            self.online = True
            self.cycles.append(["on", self.time])
        return self.online

    def batch(self, start, stages, comm, flops, hbm):
        joules = (0.52 * flops + 93.44 * hbm) * 1e-12
        for j, t in enumerate((start, start + stages[0] + comm)):
            self.spans.append((t, t + stages[j], j, joules * SHARES[j] / stages[j]))
        return start + sum(stages) + comm


class Power:
    def __init__(self, p):
        self.p = p
        self.sim = p.s
        self.offset_s = p.start
        self.epoch = Counter()
        self.ticket = Counter()
        self.limit = Counter()
        self.failures = {}
        self.cancelled = self.batches = self.previews = 0
        self.live = {c: {} for c in p.cells}
        sun = [
            json.loads(Path(__file__).with_name(f"sun{j}.json").read_bytes())
            for j in range(2)
        ]
        self.pairs = {
            c: Pair(
                [s[i] for s in sun],
                float(os.environ["GX_WH"]),
                float(os.environ["GX_PANEL"]),
                p.start,
            )
            for c, i in p.perm.items()
        }
        original = self.sim._update_request

        def update(i, why, **kw):
            original(i, why, **kw)
            if kw.get("status") in ("failed", "completed"):
                self.live[self.sim.state[i]["cell"]].pop(i, None)

        self.sim._update_request = update

    def advance(self, c, t):
        at = self.pairs[c].advance(t)
        if at is None:
            return
        self.epoch[c] += 1
        self.ticket[c] += 1
        cell = self.sim.cells[c]
        if cell._inflight is not None:
            self.cancelled += 1
        cell._closed = True
        for i in list(self.live[c]):
            self.failures[i] = at - self.offset_s
            self.sim._request_failed(
                i,
                0,
                "energy_depleted",
                dict(cell_id=c, reason="energy_depleted", time_s=at - self.offset_s),
            )
        assert self.sim._case_study_load[c] == 0 and not self.live[c]
        self.reset_native(c)

    def ready(self, c, now):
        self.advance(c, self.offset_s + now)
        if not self.pairs[c].restart():
            return False
        self.sim.cells[c]._closed = False
        return True

    def score(self, c, prompt):
        self.previews += 1
        a = self.pairs[c]
        progress = self.sim.cells[c]._progress
        prompt += sum(
            v
            for i, v in self.live[c].items()
            if not progress.get(i, {}).get("generated_tokens", 0)
        )
        budget = 0.19 * prompt + 4.42 * 1024 * (1 + len(self.live[c]))
        margin, _ = a.project(a.time + 30.0, extra=budget / 30.0)
        return min(1.0, max(0.0, margin / (0.30 * a.capacity)))

    def accept(self, c, i, reservation, now, route):
        self.live[c][i] = reservation

    def watch(self, c, until):
        from astermind.engine.clock import Time

        a = self.pairs[c]
        self.limit[c] = max(self.limit[c], until)
        self.ticket[c] += 1
        token = self.ticket[c]
        margin, at = a.project(self.limit[c])
        if margin > 1e-6:
            return

        def crash():
            if self.ticket[c] == token and a.online:
                self.advance(c, at)

        self.sim.loop.schedule(
            max(self.sim.loop.now_s, Time(at - self.offset_s)),
            0,
            "cell:empty",
            crash,
            owner_id=c,
        )

    def launch(self, c, now, x, comm, decode=None):
        t = now + self.offset_s
        self.advance(c, t)
        a = self.pairs[c]
        assert a.online
        volumes = (
            gxusage.dd(gxusage.table()[0], *decode[:2])
            if decode
            else gxusage.vol(x.rows)
        )
        stages = decode[2] if decode else x.stage_compute_s
        self.batches += 1
        self.watch(c, a.batch(t, stages, comm, *volumes))

    def result(self, stamp):
        assert not any(self.live.values())
        for c in self.pairs:
            self.advance(c, self.offset_s + stamp)
        rows = {
            self.p.perm[c]: dict(
                energy_j=a.energy,
                min_soc=[e / a.capacity for e in a.minimum],
                base_j=a.base,
                dynamic_j=a.dynamic,
                events=a.cycles,
            )
            for c, a in self.pairs.items()
        }
        low = min(min(r["min_soc"]) for r in rows.values())
        assert low >= 0.70 - 1e-9
        return dict(
            cells=rows,
            min_soc=low,
            dynamic_j=sum(sum(r["dynamic_j"]) for r in rows.values()),
            failures=self.failures,
            aborted=self.cancelled,
            batches=self.batches,
            previews=self.previews,
        )

    def reset_native(self, c):
        from vllm.v1.structured_output import StructuredOutputManager
        from vllm.v1.core.sched.scheduler import Scheduler

        cell = self.sim.cells[c]
        native = cell.backend.plan_step.__self__
        old = native.scheduler
        fresh = Scheduler(
            old.vllm_config,
            old.kv_cache_config,
            StructuredOutputManager(old.vllm_config),
            block_size=old.block_size,
        )
        fresh.orbitserve_capacity = native.runtime_info["native_allocation"]
        native._bind(fresh, native.config, native.requested)
        getattr(native, "audit_hits", {}).clear()
        old.shutdown()
        assert not fresh.requests and not native.has_work()
        cell._inflight = None
        cell._dispatch_pending = False
        cell._blocked = False
        for x in ("_requests", "_progress", "_waiting", "_completed", "_failed"):
            getattr(cell, x).clear()
        for x in ("pending", "tips", "contexts"):
            getattr(cell.history_store, x).clear()
        cell._kv_bytes = 0
