"""Fast-only replay of a wave's serialization, never of competing traffic.

A wave can finish sending long before its packets arrive. Price the whole
wave (including its own competing flows) with the native runtime on an empty
copy of the current frame. Reuse only through the last serialization tick,
strictly before any other possible event. Outstanding propagation stays live
so a route loss, cancellation or overlapping transfer is still observable.
"""
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count

from astermind.engine.clock import Time
from astermind.engine.comm.event_runtime import RuntimeCommunication
from astermind.engine.comm.flow_allocator import FlowAllocator
from astermind.engine.comm.target_network import TargetRoutes
from astermind.engine.compute.offline.summary import _CountOnly
from astermind.engine.timeline import GlobalTimeline
from .horizon_cleanup import HorizonCleanup
from .send_calendar import SendCalendar


@dataclass(slots=True)
class Prefix:
    ticks: int
    callbacks: int
    records: int
    allocations: int
    peak: int
    links: int
    delivered: tuple
    pending: tuple
    resources: frozenset = frozenset()

    @property
    def final_path(self):
        """Route of the final delivery, including FIFO ties at one tick."""
        _, group = self.pending[-1]
        _, flow = group[-1]
        return tuple(flow["path"])


def _measure(c, wave):
    """Run the same P2P callbacks and allocator, with no live reservations."""
    loop = GlobalTimeline()
    probe = RuntimeCommunication(c.network, loop, c.policy, c.allocator)
    probe.routes, probe.capacities = c.routes, c.capacities
    probe._frame_version = c._frame_version
    probe.trace = _CountOnly()
    probe.tasks["sample"] = {}
    arrivals = []
    resources = set()
    arrive = probe._arrive

    def record(flow, attempt):
        # Carry the allocator's full demand keys, including shared pools.
        # Local GPU transfers never join the shared allocator.
        if "budget" in flow:
            resources.update(flow["budget"]["demand"])
        # Retain no callback, link usage or identity from the scratch runtime.
        fields = {k: flow[k] for k in ("source", "target", "size", "sent", "remaining",
                                      "path", "path_keys", "state", "attempt", "retries")}
        arrivals.append((loop.now_s.ticks, int(flow["id"].rsplit("/", 1)[1]), fields))
        arrive(flow, attempt)

    probe._arrive = record
    for route, size in wave:
        a, b = route["path"][0], route["path"][-1]
        probe._p2p("sample", a, b, size, lambda: None)
    loop.run()
    stop = probe.last_time.ticks
    if (not stop or len(arrivals) != len(wave) or probe.flows or probe.isl.usage
            or any(e["time_s"].ticks > stop and e["event"] not in
                   ("comm:arrival", "comm:intra_complete") for e in loop.events)):
        return None
    groups = {}
    for at, offset, fields in arrivals:
        if at > stop:
            groups.setdefault(at, []).append((offset, fields))
    pending = tuple((at, tuple(rows)) for at, rows in groups.items())
    if not pending:
        return None
    delivered = tuple(f["path"] for at, _, f in arrivals if at <= stop)
    n = sum(len(rows) for _, rows in pending)
    return Prefix(stop, len(loop.events)-n, probe.trace.count-n,
                  probe.generation, probe.stats["peak_active_flows"],
                  probe.stats["max_path_links"], delivered, pending, frozenset(resources))


@dataclass(slots=True)
class WaveRun:
    """Join exactly one wave at a time. Restored P2P attempts use this too."""
    comm: object
    task: str
    waves: tuple
    index: int
    advance: object
    remaining: int = 0

    def __call__(self, n=1):
        self.remaining -= n
        if not self.remaining:
            self.resume()

    def resume(self):
        self.comm._later(0, lambda: self.advance(self.index + 1))


@dataclass(slots=True, eq=False)
class Arrival:
    """One tick of an in-flight wave. A refresh restores ordinary attempts."""
    windows: object
    comm: object
    task: str
    base: int
    rows: tuple
    arrived: object
    flows: tuple | None = None

    def __call__(self):
        c = self.comm
        c.loop._pending -= 1
        c.network.host.log.count += len(self.rows) - 1
        if self.flows is not None:
            for f in self.flows:
                c._arrive(f, 1)
            return
        self.windows.pending.discard(self)
        if self.task in c.tasks:
            c.trace.count += len(self.rows)
            c.delivery_paths[self.task] = tuple(self.rows[-1][1]["path"])
            self.arrived(len(self.rows))


class WaveWindows:
    arrival_type = Arrival

    def __init__(self, driver):
        self.driver = driver
        self.routes = None
        self.policy = None
        self.samples = {}
        self.suffixes = {}
        self.pending = set()
        self.cleanup = HorizonCleanup(driver)
        # Plans are per Cell and frame. Keep a bounded working set as
        # independent Cells add distinct rank groups and wave identities.
        self.cells = max(1, len(driver.sim.cells))
        self.capacity = max(512, min(8192, 64*self.cells))
        self.calendar = SendCalendar(self)

    def restore(self, c):
        """Materialize before a topology update, including same-tick arrivals.

        The runtime retries flows in original creation order. Ordinary sends
        may have been interleaved with compact waves since the last refresh.
        """
        if not self.pending:
            return
        for ticket in self.pending:
            rows = []
            if ticket.task in c.tasks:
                for offset, fields in ticket.rows:
                    identity = f"{ticket.task}/p2p/{ticket.base + offset}"
                    flow = dict(fields, id=identity, task=ticket.task,
                                done=ticket.arrived, wave_limit=None)
                    c.flows[identity] = flow
                    rows.append(flow)
            ticket.flows = tuple(rows)
        self.pending.clear()
        c.flows = dict(sorted(c.flows.items(), key=lambda pair: int(pair[0].rsplit("/", 1)[1])))

    def replay(self, c, waves, index, task, advance):
        wave = waves[index]
        d = self.driver
        host = d.host
        if (not c._discard_trace() or type(host.log) is not _CountOnly or not host.log.discard_rows
                or d.ready or c.active or c._admission_rebalance_pending or c.isl.usage
                or type(c.allocator) is not FlowAllocator or "rates" in vars(c.allocator)
                or type(c.routes) is not TargetRoutes or c.routes.frame.expand is not None
                or c.routes.routing_policy not in ("min_hops", "min_propagation")
                or len(wave) > 32 or c._frame_version != c._network_version()
                # A route wait has no bandwidth allocation or autonomous
                # send. The next frame/notification still bounds this run.
                or any(f["state"] not in ("tail", "local", "waiting") for f in c.flows.values())):
            return False
        start = host.now.ticks
        until = c.routes.frame.valid_until_s
        if until is not None and start >= until.ticks:
            return False
        if self.routes is not c.routes or self.policy is not c.policy:
            self.routes = c.routes
            self.policy = c.policy
            self.samples.clear()
            self.suffixes.clear()
            self.calendar.reset()
        key = id(wave)
        if key not in self.samples:
            # A scatter and the following gather can have different paths.
            # Let the first live use of *each* populate the fixed frame.
            if c.fast_frame.routes is not c.routes or c.fast_frame.policy is not c.policy:
                return False
            for route, size in wave:
                a, b = route["path"][0], route["path"][-1]
                if not size or a == b or (a, b, size, c.routes.routing_policy) not in c.fast_frame.transfers:
                    return False
            if len(self.samples) >= self.capacity:
                self.samples.clear()
                self.suffixes.clear()
            self.samples[key] = wave, _measure(c, wave)
        sample = self.samples[key][1]
        if sample is None:
            return False
        end = start + sample.ticks
        if ((until is not None and end >= until.ticks)
                or (host.end is not None and end >= host.end.ticks)
                or (host.heap and end >= host.heap[0][0]) or (d.heap and end >= d.heap[0][0])):
            return False

        if not index and self.pending and self.calendar.advance(c, task, start):
            return True
        self._drain(c, WaveRun(c, task, waves, index, advance), start, sample)
        return True

    def _suffix(self, waves, index):
        """Reduce the remaining wave barriers using this frame's allocator samples."""
        if len(waves) > 512 or index + 1 >= len(waves):
            return None
        saved = self.suffixes.get(id(waves))
        if saved is not None:
            return saved[1][index]
        # No partly learned collective. In particular, the gather can take
        # a different route from the scatter in the same frame.
        costs = [None] * len(waves)
        duration = callbacks = records = allocations = flows = peak = links = 0
        for i in range(len(waves)-1, -1, -1):
            wave = waves[i]
            pair = self.samples.get(id(wave))
            if pair is None or pair[1] is None:
                return None
            price = pair[1]
            pending = len(wave) - len(price.delivered)
            if not duration:
                final_path = price.final_path
                propagation = price.pending[-1][0] - price.ticks
            else:
                callbacks += 1  # zero-delay continuation
            duration += price.pending[-1][0]
            callbacks += price.callbacks + pending
            records += price.records + pending
            flows += len(wave)
            allocations += price.allocations
            peak = max(peak, price.peak)
            links = max(links, price.links)
            costs[i] = (duration, callbacks, records, flows, allocations,
                        peak, links, final_path, propagation)
        if len(self.suffixes) >= self.capacity:
            self.suffixes.clear()
        self.suffixes[id(waves)] = waves, costs
        return costs[index]

    def _drain(self, c, run, start, sample):
        """Merge successive private arrivals in the original global FIFO.

        No allocator is skipped across an admission. At each last arrival we
        may inline its zero-delay continuation only if the next send finishes
        strictly before *both* queues, the topology boundary and the horizon.
        Leave every unfinished wave in the host heap on exit.
        """
        d, host = self.driver, self.driver.host
        heap = host.heap
        bounds = [t.ticks for t in (host.end, self.routes.frame.valid_until_s) if t is not None]
        if d.heap:
            bounds.append(d.heap[0][0])
        limit = min(bounds) if bounds else None
        count_waves = allocations = barriers = combined = 0
        joins = []
        seq = host.sequence
        now = start
        while True:
            # Collapse the entire remaining collective if even its last
            # propagation ends before any other possible release.
            span = self._suffix(run.waves, run.index)
            if span is not None:
                finish = start + span[0]
                if ((limit is None or finish < limit) and (not heap or finish < heap[0][0])
                        and (not joins or finish < joins[0][0])):
                    _, callbacks, records, flows, alloc, peak, links, path, tail = span
                    seq += callbacks
                    host.log.count += callbacks
                    c.trace.count += records
                    c.delivery_paths[run.task] = path
                    c.serial += flows
                    allocations += alloc
                    c.stats["peak_active_flows"] = max(c.stats["peak_active_flows"], peak)
                    c.stats["max_path_links"] = max(c.stats["max_path_links"], links)
                    combined = len(run.waves) - run.index
                    count_waves += combined
                    run.index = len(run.waves)-1
                    run.remaining = 0
                    now, last_send = finish, finish - tail
                    break
            # The first prefix was checked by replay. Only arrivals on this
            # frame can reach the next iteration. No other callback executes.
            last_send = now = start + sample.ticks
            count_waves += 1
            allocations += sample.allocations
            host.log.count += sample.callbacks
            c.trace.count += sample.records
            if sample.delivered:
                c.delivery_paths[run.task] = sample.delivered[-1]
            size = len(run.waves[run.index])
            run.remaining = size - len(sample.delivered)
            base = c.serial
            c.serial += size
            if sample.peak > c.stats["peak_active_flows"]:
                c.stats["peak_active_flows"] = sample.peak
            if sample.links > c.stats["max_path_links"]:
                c.stats["max_path_links"] = sample.links
            # A partial arrival cannot start a new send. Keep only its
            # barrier here and reserve every original FIFO sequence number.
            seq += sample.callbacks + run.remaining
            heappush(joins, (start + sample.pending[-1][0], seq, start, base, sample, run))

            sample = None
            while heap or joins:
                # Existing tickets precede new joins in FIFO order. Leave
                # simultaneous external events to the real host dispatcher.
                if joins and (not heap or joins[0][0] < heap[0][0]):
                    if limit is not None and joins[0][0] >= limit:
                        break
                    now, _, _, _, price, run = heappop(joins)
                    host.log.count += run.remaining
                    c.trace.count += run.remaining
                    c.delivery_paths[run.task] = price.final_path
                    run.remaining = 0
                    barriers += 1
                    break
                at, _, _, _, _, ticket = heap[0]
                if (type(ticket) is not Arrival or ticket.windows is not self
                        or ticket.flows is not None or ticket.task not in c.tasks
                        or (limit is not None and at >= limit)):
                    break
                heappop(heap)
                now = at
                self.pending.remove(ticket)
                c.loop._pending -= 1
                n = len(ticket.rows)
                host.log.count += n
                c.trace.count += n
                c.delivery_paths[ticket.task] = tuple(ticket.rows[-1][1]["path"])
                run = ticket.arrived
                run.remaining -= n
                if run.remaining:
                    continue
                break
            k = run.index + 1
            if not run.remaining and k < len(run.waves):
                pair = self.samples.get(id(run.waves[k]))
                if pair is not None and pair[1] is not None:
                    end = now + pair[1].ticks
                    if ((limit is None or end < limit) and (not heap or end < heap[0][0])
                            and (not joins or end < joins[0][0])):
                        seq += 1
                        host.log.count += 1
                        run.index, start, sample = k, now, pair[1]
            if sample is None:
                break

        # Publish only unfinished propagation. At an exact tie keep the
        # original sequence so a cancellation or frame change can go first.
        for _, last_seq, origin, base, price, waiting in joins:
            serial = last_seq - len(price.pending)
            for at, rows in price.pending:
                serial += 1
                if origin + at < now:
                    n = len(rows)
                    host.log.count += n
                    c.trace.count += n
                    waiting.remaining -= n
                    c.delivery_paths[waiting.task] = tuple(rows[-1][1]["path"])
                    continue
                ticket = Arrival(self, c, waiting.task, base, rows, waiting)
                self.pending.add(ticket)
                c.loop._pending += 1
                heappush(heap, (origin + at, 31, serial, "external_callback", None, ticket))
        d.counts["merged_collective_waves"] += combined
        d.counts["joined_wave_tails"] += barriers
        host.now = Time.from_ticks(now)
        c.last_time = Time.from_ticks(last_send)
        c.last_ns = last_send / 10**9
        c.loop._sequence = count(next(c.loop._sequence) + seq - host.sequence)
        host.sequence = seq
        c.generation += allocations
        c.isl.version += allocations
        c.stats["rate_allocations"] += allocations
        d.counts["isolated_wave_prefixes"] += count_waves
        d.counts["inlined_wave_prefixes"] += count_waves - 1
        if not run.remaining:
            run.resume()
