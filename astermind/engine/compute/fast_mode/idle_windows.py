"""Advance one exact ISL operator only inside a proven idle network window.

Learn an event sequence by actually running the shared allocator. The sequence
includes the operator's own simultaneous flows. Work arriving at or before
its end, even from a different Cell, forces normal live execution instead.
"""
from dataclasses import dataclass
from heapq import heappop
from itertools import count

from astermind.engine.clock import Time
from astermind.engine.comm.flow_allocator import FlowAllocator
from astermind.engine.comm.target_network import TargetRoutes
from astermind.engine.compute.offline.summary import _CountOnly
from .event_records import InterleavedRecords, Occurrence
from .ordered_waves import OrderedWaves
from .grants import EngineGrants
from .relay import transfer_fields


def _position(log):
    return log.count if type(log) is _CountOnly else len(log)


def _runs(log, trace):
    if type(log) is _CountOnly or isinstance(log, InterleavedRecords):
        return log
    return InterleavedRecords(log, trace)


@dataclass(slots=True)
class IsolatedOperator:
    origin: int
    serial: int
    elapsed: int
    last_settle: int
    flows: int
    allocations: int
    path: tuple
    host_ticks: tuple | range
    rows: tuple | range


class IdleWindows:
    def __init__(self, comm):
        self.comm = comm
        self.routes = None
        self.samples = {}
        self.layouts = {}
        self.grants = EngineGrants(self)

    def available(self):
        c = self.comm
        return (not c.active and not c.closed
                and not c._admission_rebalance_pending and type(c.allocator) is FlowAllocator
                and "rates" not in vars(c.allocator) and not c.isl.usage
                and type(c.routes) is TargetRoutes and c.routes.frame.expand is None
                and c.routes.routing_policy in ("min_hops", "min_propagation")
                and c._frame_version == c._network_version()
                and self._idle_or_waiting(c))

    @staticmethod
    def _idle_or_waiting(c):
        if not c.flows:
            return not c.tasks
        # A disconnected route is retried by network_changed, not by the
        # allocator. Preserve all live tasks and stop before any callback.
        waiting = set()
        for flow in c.flows.values():
            if flow["state"] != "waiting":
                return False
            waiting.add(flow["task"])
        return waiting == c.tasks.keys()

    def observe(self, driver, fields, identity, callback):
        c, host = self.comm, driver.host
        if not self.available() or driver.ready:
            return callback
        if any(isinstance(log, _CountOnly) and not log.discard_rows for log in (host.log, c.trace)):
            return callback
        if self.routes is not c.routes:
            self.samples.clear()
            self.layouts.clear()
            self.grants.reset()
            self.routes = c.routes
        if fields in self.samples or len(self.samples) >= 256:
            return callback
        start = host.now.ticks
        bounds = [q[0][0] for q in (host.heap, driver.heap) if q]
        if self.routes.frame.valid_until_s is not None:
            bounds.append(self.routes.frame.valid_until_s.ticks)
        if host.end is not None:
            bounds.append(host.end.ticks)
        bound = min(bounds, default=None)
        if bound is not None and bound <= start:
            return callback
        seq, log, trace = host.sequence, _position(host.log) - 1, _position(c.trace)
        serial, generation = c.serial, c.generation

        def done(result):
            end = host.now.ticks
            n = _position(host.log) - log
            rows = _position(c.trace) - trace
            # Besides the release itself, every callback must be accounted
            # for. A task may also have its normal horizon cleanup pending.
            if ((bound is None or end < bound) and end > start and self.routes is c.routes
                    and self.available() and 0 < n <= 2048 and 0 < rows <= 2048
                    and host.sequence - seq == n - 1 + int(c.network.horizon is not None)
                    and identity in c.delivery_paths and c.generation > generation):
                # The offline sink counts every callback, but its list is
                # intentionally empty. Retain only multiplicity for that sink.
                records = () if type(c.trace) is _CountOnly else tuple(c.trace[trace:])
                events = () if type(host.log) is _CountOnly else tuple(host.log[log:])
                if (all(e["kind"] == "external_callback" and e["request_id"] is None for e in events)
                        and (not records or records[0]["kind"] == "comm_plan")
                        and all(r["kind"] in ("admit", "allocation", "service", "p2p_complete",
                                              "intra_service") for r in records[1:])):
                    self.samples[fields] = IsolatedOperator(
                        start, serial, end - start, c.last_time.ticks - start,
                        c.serial - serial, c.generation - generation, c.delivery_paths[identity],
                        tuple(int(e["time_ticks"]) for e in events) or range(n), records or range(rows))
                    c.trace = _runs(c.trace, True)
                    host.log = _runs(host.log, False)
            callback(result)
        return done

    def on_release(self, driver, relay, slot):
        # This release has already been popped in its original tie order.
        # Earlier output callbacks may have submitted traffic, so recheck
        # both queues and the shared allocator *after* their execution.
        if (not self.samples or driver.ready or relay.events or driver.sim._parent_waiters
                or driver.transfers.get(relay.key) is not relay):
            return False
        now = driver.now
        heaps = (driver.host.heap, driver.heap)
        limit = min((q[0][0] for q in heaps if q), default=None)
        if limit is not None and limit <= now.ticks:
            return False
        boundary = None if limit is None else Time.from_ticks(limit)
        relay.events.append((now.ticks, 0, slot))
        if self.advance(driver, relay.key, relay, boundary, released=True):
            return True
        relay.events.pop()
        return False

    def advance(self, driver, key, relay, boundary, released=False):
        c, host = self.comm, driver.host
        if (not self.samples or self.routes is not c.routes or not self.available()
                or not relay.events or key in driver.arrivals or key in driver.replies):
            return False
        limit = boundary.ticks if boundary is not None else None
        until = self.routes.frame.valid_until_s
        if until is not None and (limit is None or until.ticks < limit):
            limit = until.ticks
        if host.end is not None and (limit is None or host.end.ticks < limit):
            limit = host.end.ticks
        progress = None
        at, _, first_slot = relay.events[0]
        if (first_slot <= 1 and len(relay.events) == 1 and at >= host.now.ticks
                and relay.remaining == len(relay.plan.descriptors) - first_slot
                and isinstance(c.trace, (InterleavedRecords, _CountOnly))):
            entry = None if first_slot else transfer_fields(relay.entry)
            token = id(relay.plan), entry
            layout = self.layouts.get(token)
            if layout is None:
                try:
                    waves = OrderedWaves(relay.plan, entry, self.samples)
                except KeyError:
                    pass  # Unseen operator. Let the real allocator price it.
                else:
                    if len(self.layouts) >= 128:
                        self.layouts.clear()
                    self.layouts[token] = layout = (relay.plan, waves)
            if layout is not None and layout[1].instructions:
                progress = layout[1].run(relay, at, limit, c, released)
                if progress is not None:
                    self.grants.learn(relay, layout[1], entry)
        if progress is None:
            progress = self._walk(relay, limit, host, c, released)
        if progress is None:
            return False
        consumed, callbacks, end_tick, settle = progress
        self._publish(driver, relay, consumed, callbacks, end_tick, settle, released)
        return True

    def _walk(self, relay, limit, host, c, released):
        consumed = callbacks = 0
        while relay.events:
            at, _, slot = relay.events[0]
            if slot:
                suffix, fields, occurrence = relay.plan.descriptors[slot]
            else:
                op = relay.entry
                fields = transfer_fields(op)
            program = self.samples.get(fields)
            if program is None or at < host.now.ticks:
                break
            end = at + program.elapsed
            if limit is not None and end >= limit:
                break
            # Heap positions 1 and 2 contain the only possible runners-up.
            if len(relay.events) > 1 and any(t <= end for t, _, _ in relay.events[1:3]):
                break
            if slot:
                task = relay.prefix + suffix
                identity = f"{task}/{occurrence}"
            else:
                identity = task = op.task_id
            if identity in c.used_ids:
                break
            heappop(relay.events)
            c.used_ids.add(identity)
            first = released and not consumed
            event = Occurrence(program, at - program.origin, c.serial - program.serial, identity, task, first)
            c.trace.insert_run(event, len(program.rows))
            host.log.insert_run(event, len(program.host_ticks) - first)
            callbacks += len(program.host_ticks) - 1
            consumed += 1
            c.serial += program.flows
            c.generation += program.allocations
            c.stats["rate_allocations"] += program.allocations
            c.isl.version += program.allocations
            c.delivery_paths[identity] = program.path
            end_tick = end
            settle = at + program.last_settle
            relay.finish(slot, end)
        if consumed:
            return consumed, callbacks, end_tick, settle
        return None

    def _publish(self, driver, relay, consumed, callbacks, end_tick, settle, released):
        c, host = self.comm, driver.host
        host.now = Time.from_ticks(end_tick)
        c.last_time = Time.from_ticks(settle)
        c.last_ns = settle / 10**9
        if relay is not None:
            relay.notify(driver)
        # Private timeline rows have no observers in request mode. Preserve
        # numbering for all subsequent real events, including deadlines.
        host.sequence += callbacks + consumed - released
        # All these tasks already finished strictly before the horizon.
        # Their consecutive cleanup callbacks are guaranteed no-ops. Keep
        # one heap entry and the full event multiplicity in the host log.
        horizon = c.network.horizon
        windows = c.fast_frame.wave_windows if c.fast_frame is not None else None
        if horizon is not None and (windows is None or not windows.cleanup.reserve(c, horizon, n=consumed)):
            def expire():
                c.loop._pending -= consumed
                if consumed > 1:
                    host.log.repeat_callback(horizon, consumed - 1)
            host.push(horizon, 130, "external_callback", payload=expire)
            host.sequence += consumed - 1
            c.loop._pending += consumed
            callbacks += consumed
        c.loop._sequence = count(next(c.loop._sequence) + callbacks)
        driver.counts["isl_operations"] += consumed
        driver.counts["isolated_isl_operations"] += consumed
