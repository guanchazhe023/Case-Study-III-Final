"""Batch independent sends on the private Fast timeline.

The calendar contains only measured wave prefixes on the current routing
frame. It has no reservation authority. Before committing a prefix, merge
the actors' actual integer intervals, stopping before the first possible
resource conflict or external event. A cut must leave every actor propagating, with
its original outstanding arrivals restored to the shared queue.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from heapq import heapify, heappush
from itertools import count

import numpy as np

from astermind.engine.clock import Time
from astermind.engine.comm.operator import CommunicationOperator
from .task_history import UsedTasks


@dataclass(slots=True)
class Calendar:
    plan: object
    plans: list
    first: list
    slots: list
    names: list
    samples: list
    starts: list
    arrivals: list
    sends: np.ndarray
    totals: list
    peak: int
    links: int
    indices: np.ndarray
    ends: np.ndarray
    resources: frozenset

    def reprice(self, plan):
        """Shift each wave by the change in all preceding local delays.

        The frame, paths, transfer descriptors and per-wave serialization
        intervals stay fixed. Never reuse the result of a conflict test.
        """
        if (plan.descriptors is not self.plan.descriptors or plan.counts != self.plan.counts
                or len(plan.successors) != len(self.plan.successors) or plan.successors[-1]):
            return None
        # Slot zero is before the calendar origin. Keep Python integers for
        # all clock arithmetic until the total span has been checked.
        delta = 0
        shifts = [0, 0]
        for i, edges in enumerate(plan.successors[:-1]):
            if len(edges) != 1 or edges[0][0] != i+1 or edges[0][1] < 0:
                return None
            if i:
                delta += edges[0][1] - self.plan.successors[i][0][1]
                shifts.append(delta)
        if self.arrivals[-1] + delta >= 1 << 62:
            return None
        # Both schedules span <2**62 ticks and every delay is nonnegative.
        changes = np.asarray(shifts, dtype=np.int64)[self.indices]
        sends = self.sends + changes
        ends = self.ends + changes
        return Calendar(plan, self.plans, self.first, self.slots, self.names, self.samples,
                        sends[0].tolist(), ends.tolist(), sends, self.totals,
                        self.peak, self.links, self.indices, ends, self.resources)


def compile_calendar(plan, frame, samples):
    """Only a chain with one fixed local delay between successive ISLs.

    Slot zero is a per-batch input distribution. It always uses the ordinary
    path. No branch, traffic matrix, dynamic route, or unpriced wave may be
    inferred from a neighboring slot.
    """
    if any(len(edges) != 1 or edges[0][0] != i+1 or edges[0][1] < 0
           for i, edges in enumerate(plan.successors[:-1])):
        return None
    plans, first, names = [None], [None], [None]
    slots, prices, starts, arrivals, stops = [], [], [], [], []
    totals = [(0, 0, 0, 0)]
    t = callbacks = rows = flows = allocations = peak = links = 0
    for i, (suffix, fields, occurrence) in enumerate(plan.descriptors[1:], 1):
        cached = frame.known_collective(fields)
        if (plan.counts[i] != 1 or cached is None or cached.local_runtime
                or cached.startup_ns or not cached.waves):
            return None
        plans.append(cached)
        names.append(f"{suffix}/{occurrence}")
    for i, cached in enumerate(plans[1:], 1):
        first.append(len(slots))
        if i > 1:
            t += plan.successors[i-1][0][1]
        for wave in cached.waves:
            pair = samples.get(id(wave))
            if pair is None or pair[1] is None:
                return None
            p = pair[1]
            prices.append(p)
            slots.append(i)
            starts.append(t)
            stops.append(t + p.ticks)
            t += p.pending[-1][0]
            arrivals.append(t)
            pending = len(wave) - len(p.delivered)
            callbacks += p.callbacks + pending + 1  # includes continuation
            rows += p.records + pending
            flows += len(wave)
            allocations += p.allocations
            peak = max(peak, p.peak)
            links = max(links, p.links)
            totals.append((callbacks, rows, flows, allocations))
            # Relative ticks only. Leave longer spans to the Python clock.
            if t >= 1 << 62 or len(slots) > 32768:
                return None
    first.append(len(slots))
    resources = set()
    for sample in {id(p): p for p in prices}.values():
        keys = getattr(sample, "resources", None)
        if not keys:
            resources.clear()
            break
        resources.update(keys)
    return Calendar(plan, plans, first, slots, names, prices, starts, arrivals,
                    np.array((starts, stops), dtype=np.int64), totals, peak, links,
                    np.asarray(slots, dtype=np.intp), np.asarray(arrivals, dtype=np.int64),
                    frozenset(resources))


@dataclass(slots=True)
class Lane:
    calendar: Calendar
    relay: object
    identity: str
    slot: int
    first: int
    shift: int
    outstanding: int
    last: int = 0
    base: int = 0
    ids: tuple = ()


def separate_pools(lanes, peak=None):
    """Check shared gates and optionally require all peaks to fit together."""
    occupied = set()
    for lane in lanes:
        if peak is not None:
            peak -= lane.calendar.peak
            if peak < 0:
                return False
        keys = lane.calendar.resources
        if not keys or not occupied.isdisjoint(keys):
            return False
        occupied.update(keys)
    return True


def safe_cut(lanes, limit, independent=False, max_concurrent=None):
    """All ticks are relative to the dispatcher, never to the start of day."""
    limit = min(limit, *(lane.shift + lane.calendar.arrivals[-1] for lane in lanes))
    # Independent components only need a sort if their simultaneous
    # peaks could exceed the observed flow count. Shared links and gates
    # still require a complete check for overlapping sends.
    if not independent or max_concurrent is not None:
        slices = []
        for lane in lanes:
            cal = lane.calendar
            stop = bisect_left(cal.starts, limit - lane.shift, lane.first)
            if stop <= lane.first or cal.slots[stop-1] <= lane.slot:
                return None
            slices.append(cal.sends[:, lane.first:stop] + lane.shift)
        merged = np.concatenate(slices, axis=1)
        if independent:
            # Closed intervals. At the (k+i)-th start at least i+1 sends
            # must have strictly ended for the active wave count to fit k.
            # Only serialization is active. Propagating tails use no rate.
            if max_concurrent < 1:
                return None
            merged.sort(axis=1)
            excess = merged[1, :-max_concurrent] >= merged[0, max_concurrent:]
            if excess.any():
                limit = int(merged[0, max_concurrent + excess.argmax()])
        else:
            order = merged[0].argsort(kind="stable")
            conflicts = merged[1, order[:-1]] >= merged[0, order[1:]]
            if conflicts.any():
                limit = int(merged[0, order[conflicts.argmax()]])
    # Step back over a send or a local compute gap. A propagation cut
    # requires no guessed rate, unfinished byte count or future KV state.
    for _ in range(16):
        cut = limit - 1
        for lane in lanes:
            cal = lane.calendar
            i = bisect_right(cal.starts, cut - lane.shift, lane.first) - 1
            if i < lane.first or cal.slots[i] <= lane.slot:
                return None
            lane.last = i
            if cal.starts[i] + cal.samples[i].ticks + lane.shift > cut:
                limit = min(limit, cal.starts[i] + lane.shift)
            elif cal.arrivals[i] + lane.shift <= cut:
                limit = min(limit, cal.arrivals[i] + lane.shift)
        if limit == cut + 1:
            return cut
    return None


class SendCalendar:
    def __init__(self, windows):
        self.windows = windows
        self.cache = {}
        self.capacity = max(64, min(512, 2*windows.cells))
        self.backoff = 0

    def reset(self):
        self.cache.clear()
        self.backoff = 0

    def advance(self, c, current, now):
        w = self.windows
        d = w.driver
        host = d.host
        if (len(c.tasks) < 2 or not w.pending or d.sim._parent_waiters
                or c.fast_frame.routes is not c.routes or c.fast_frame.policy is not c.policy
                or c.policy.task_timeout_s is not None or c.network.horizon != host.end
                or getattr(c.loop.events, "maxlen", None) != 0 or c.loop._host is not host
                or len(host.heap) > len(w.pending) + 1024):
            return False
        # Route-less transfers remain registered for retry and cancellation.
        # They cannot acquire capacity until a network callback, which bounds
        # the calendar cut just like every deadline and external arrival.
        tasks = c.tasks
        if c.flows:
            waiting = set()
            for flow in c.flows.values():
                if flow["state"] != "waiting":
                    return False
                waiting.add(flow["task"])
            if current in waiting or len(tasks) < len(waiting)+2:
                return False
            tasks = {k: task for k, task in tasks.items() if k not in waiting}
        # A new batch can remove the previous conflict immediately. In
        # particular, the input broadcast and last collective are outside
        # the calendar. Never penalize their successors for that guard.
        if self.backoff and not any(t.get("relay_slot", (None, None))[1] == 1
                                    for t in tasks.values()):
            self.backoff -= 1
            return False
        # A failed proof is just a hint to retry less often. There is no
        # interval during which an old success authorizes another batch.
        self.backoff = min(16, 2*len(tasks))
        limit = 1 << 62
        for t in (host.end, c.routes.frame.valid_until_s):
            if t is not None:
                limit = min(limit, t.ticks - now)
        if d.heap:
            limit = min(limit, d.heap[0][0] - now)
        others = []
        inflight = {}
        for event in host.heap:
            ticket = event[-1]
            if type(ticket) is w.arrival_type and ticket in w.pending:
                old = inflight.get(ticket.task)
                if old is None:
                    inflight[ticket.task] = [ticket.arrived, event[0], len(ticket.rows)]
                else:
                    if old[0] is not ticket.arrived:
                        return False
                    old[1] = max(old[1], event[0])
                    old[2] += len(ticket.rows)
            else:
                limit = min(limit, event[0] - now)
                others.append(event)
        if (len(host.heap)-len(others) != len(w.pending) or limit <= 0
                or len(inflight) != len(tasks)-1 or current in inflight):
            return False

        lanes = []
        keys = set()
        for identity, task in tasks.items():
            if "relay_slot" not in task:
                return False
            relay, slot = task["relay_slot"]
            plan = relay.plan
            if not slot or slot+1 >= len(plan.descriptors):
                self.backoff = 0
                return False
            if (relay.events
                    or relay.remaining != len(plan.descriptors)-slot
                    or relay.key in keys or d.transfers.get(relay.key) is not relay):
                return False
            keys.add(relay.key)
            wire = id(plan.descriptors)
            cal = self.cache.get(wire)
            if cal is not None and cal.plan is not plan:
                cal = cal.reprice(plan)
                if cal is None:
                    return False
                self.cache[wire] = cal
            if cal is None:
                cal = compile_calendar(plan, c.fast_frame, w.samples)
                if cal is None:
                    return False
                if len(self.cache) >= self.capacity:
                    self.cache.clear()
                self.cache[wire] = cal
            if cal.peak > c.stats["peak_active_flows"] or cal.links > c.stats["max_path_links"]:
                return False
            if identity == current:
                k = cal.first[slot]
                shift, remaining = -cal.starts[k], 0
            else:
                if identity not in inflight:
                    return False
                run, at, remaining = inflight[identity]
                if run.remaining != remaining or run.waves is not cal.plans[slot].waves:
                    return False
                k = cal.first[slot] + run.index + 1
                shift = at - now - cal.arrivals[k-1]
            lanes.append(Lane(cal, relay, identity, slot, k, shift, remaining))

        independent = False
        max_concurrent = None
        if getattr(getattr(d.sim, "config", None), "fast_approximate_decode", False):
            independent = separate_pools(lanes)
            peak = c.stats["peak_active_flows"]
            if independent and sum(l.calendar.peak for l in lanes) > peak:
                # Certify the recorded peak over this actual interval, even
                # when summing unrelated per-Cell maxima is too pessimistic.
                max_concurrent = peak // max(l.calendar.peak for l in lanes)
        cut = safe_cut(lanes, limit, independent, max_concurrent)
        if cut is None:
            return False
        # Validate every future identity before mutating any live state.
        names = set()
        live_starts = set()
        for lane in lanes:
            cal = lane.calendar
            last_slot = cal.slots[lane.last]
            if independent:
                registration = cal.starts[cal.first[last_slot]] + lane.shift
                if registration in live_starts:
                    return False
                live_starts.add(registration)
            lane.ids = tuple(lane.relay.prefix + name for name in cal.names[lane.slot+1:last_slot+1])
            names.update(lane.ids)
            # Count intervening operator registrations and P2Ps in true
            # start order, including the registration of the final wave.
            start = cal.starts[lane.last] + lane.shift
            base = c.serial
            for other in lanes:
                graph = other.calendar
                pos = bisect_left(graph.starts, start-other.shift, other.first, other.last+1)
                if (independent and other is not lane and pos <= other.last
                        and graph.starts[pos] + other.shift == start):
                    return False
                slot = graph.slots[pos-1] if pos > other.first else other.slot
                base += graph.totals[pos][2] - graph.totals[other.first][2] + slot - other.slot
            lane.base = base + int(lane.last == cal.first[last_slot])
        if len(names) != sum(len(l.ids) for l in lanes):
            return False
        used = c.used_ids
        if (type(used) is UsedTasks and all(l.relay.handle.count("/") == 2
                and l.relay.handle not in used.runs and "/" not in l.relay.prefix[len(l.relay.handle)+1:]
                and all(s.startswith(":") for s in l.calendar.names[1:]) for l in lanes)):
            used = used.live
        if not used.isdisjoint(names):
            return False
        self.backoff = 0
        self._commit(c, lanes, others, now, cut)
        if independent:
            d.counts["independent_pool_windows"] += 1
            if max_concurrent is not None:
                d.counts["bounded_peak_windows"] += 1
        return True

    def _commit(self, c, lanes, others, now, cut):
        from .wave_windows import Arrival, WaveRun

        w = self.windows
        d, host = w.driver, w.driver.host
        c.loop._pending -= len(w.pending)
        w.pending.clear()
        host.heap[:] = others
        heapify(host.heap)
        pending = []
        settled = callbacks = deliveries = records = allocations = operations = sends = 0
        # Renew the last live task of each chain in its original register
        # order. No external event can see the intermediate registrations.
        lanes.sort(key=lambda l: l.shift + l.calendar.starts[l.calendar.first[l.calendar.slots[l.last]]])
        for lane in lanes:
            cal, relay, last = lane.calendar, lane.relay, lane.last
            slot = cal.slots[last]
            index = last - cal.first[slot]
            n = slot - lane.slot
            a, b = cal.totals[lane.first], cal.totals[last+1]
            c.serial += b[2] - a[2] + n - 1
            allocations += b[3] - a[3]
            # Existing tails already have sequence numbers. A last wave
            # has yet to schedule its zero-delay continuation.
            callbacks += b[0] - a[0] - 1 + bool(lane.outstanding)
            deliveries += lane.outstanding
            records += b[1] - a[1] + n - 1
            operations += n
            sends += last - lane.first + 1
            start = now + lane.shift
            price = cal.samples[last]
            last_start = start + cal.starts[last]
            settled = max(settled, last_start + price.ticks)

            del c.tasks[lane.identity]
            if type(c.used_ids) is UsedTasks and relay.handle.count("/") == 2:
                c.used_ids.handles.add(relay.handle)
                c.used_ids.live.update(lane.ids[:-1])
            else:
                c.used_ids.update(lane.ids[:-1])
            if c.network.horizon is not None and n > 1:
                w.cleanup.reserve(c, c.network.horizon, n=n-1)
            name = lane.identity
            for j in range(lane.slot, slot):
                terminal = cal.first[j+1] - 1
                c.delivery_paths[name] = cal.samples[terminal].final_path
                relay.end = max(relay.end, start + cal.arrivals[terminal] + cal.plan.tails[j])
                name = lane.ids[j-lane.slot]
                relay.pending[j+1] = 0
                relay.ready[j+1] = start + cal.starts[terminal+1]
            relay.sequence += n
            relay.remaining -= n

            suffix, fields, _ = cal.plan.descriptors[slot]
            op = CommunicationOperator(*fields, relay.prefix + suffix)
            resume = []
            c.submit(op, lambda _, r=relay, i=slot: r.reply(d, i),
                     lambda err, r=relay, i=slot: r.reply(d, i, err),
                     task_id=name, prepared=cal.plans[slot], _relay_release=(relay, slot),
                     _resume_wave=resume)
            c.tasks[name]["start"] = Time.from_ticks(start + cal.starts[cal.first[slot]])
            run = WaveRun(c, name, cal.plans[slot].waves, index, resume[0])
            if index:
                c.delivery_paths[name] = cal.samples[last-1].final_path
            if price.delivered:
                c.delivery_paths[name] = tuple(price.delivered[-1])
            for delay, group in price.pending:
                at = last_start + delay
                if at <= now + cut:
                    c.delivery_paths[name] = tuple(group[-1][1]["path"])
                else:
                    pending.append((last_start, at, Arrival(w, c, name, lane.base, group, run)))
                    run.remaining += len(group)
            deliveries -= run.remaining

        # None of the surviving waves have simultaneous sends. Newly
        # enqueued tails therefore have the same FIFO order as their sends.
        host.sequence += callbacks + operations - len(pending)
        c.loop._sequence = count(next(c.loop._sequence) + callbacks)
        c.loop._pending += len(pending)
        for _, at, ticket in sorted(pending):
            host.sequence += 1
            w.pending.add(ticket)
            heappush(host.heap, (at, 31, host.sequence, "external_callback", None, ticket))
        host.log.count += callbacks + operations + deliveries
        c.trace.count += records + deliveries
        c.generation += allocations
        c.isl.version += allocations
        c.stats["rate_allocations"] += allocations
        c.last_time = Time.from_ticks(settled)
        c.last_ns = settled / 10**9
        host.now = Time.from_ticks(now + cut)
        d.counts["isl_operations"] += operations
        d.counts["isolated_wave_prefixes"] += sends
        d.counts["calendar_windows"] += 1
        d.counts["calendar_sends"] += sends
