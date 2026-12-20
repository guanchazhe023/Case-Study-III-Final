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
from .event_records import InterleavedRecords, Occurrence


@dataclass(slots=True)
class IsolatedOperator:
    origin: int
    serial: int
    elapsed: int
    last_settle: int
    flows: int
    allocations: int
    path: tuple
    host_ticks: tuple
    rows: tuple


class IdleWindows:
    def __init__(self, comm):
        self.comm = comm
        self.routes = None
        self.samples = {}

    def available(self):
        c = self.comm
        return (not c.tasks and not c.active and not c.flows and not c.closed
                and not c._admission_rebalance_pending and type(c.allocator) is FlowAllocator
                and "rates" not in vars(c.allocator) and not c.isl.usage
                and type(c.routes) is TargetRoutes and c.routes.frame.expand is None
                and c.routes.routing_policy in ("min_hops", "min_propagation")
                and c._frame_version == c._network_version())

    def observe(self, driver, fields, identity, callback):
        c, host = self.comm, driver.host
        if not self.available() or driver.ready:
            return callback
        if self.routes is not c.routes:
            self.samples.clear()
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
        seq, log, trace = host.sequence, len(host.log) - 1, len(c.trace)
        serial, generation = c.serial, c.generation

        def done(result):
            end = host.now.ticks
            n = len(host.log) - log
            # Besides the release itself, every callback must be accounted
            # for. A task may also have its normal horizon cleanup pending.
            if ((bound is None or end < bound) and end > start and self.routes is c.routes
                    and self.available() and n <= 2048 and len(c.trace) - trace <= 2048
                    and host.sequence - seq == n - 1 + int(c.network.horizon is not None)
                    and identity in c.delivery_paths and c.generation > generation):
                records = tuple(c.trace[trace:])
                events = tuple(host.log[log:])
                if (all(e["kind"] == "external_callback" and e["request_id"] is None for e in events)
                        and records and records[0]["kind"] == "comm_plan"
                        and all(r["kind"] in ("admit", "allocation", "service", "p2p_complete",
                                              "intra_service") for r in records[1:])):
                    self.samples[fields] = IsolatedOperator(
                        start, serial, end - start, c.last_time.ticks - start,
                        c.serial - serial, c.generation - generation, c.delivery_paths[identity],
                        tuple(int(e["time_ticks"]) for e in events), records)
            callback(result)
        return done

    def advance(self, driver, key, relay, boundary):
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
        consumed = callbacks = 0
        while relay.events:
            at, _, slot = relay.events[0]
            suffix, fields, occurrence = relay.plan.descriptors[slot]
            program = self.samples.get(fields)
            if program is None or at < host.now.ticks:
                break
            end = at + program.elapsed
            if limit is not None and end >= limit:
                break
            # Heap positions 1 and 2 contain the only possible runners-up.
            if any(t <= end for t, _, _ in relay.events[1:3]):
                break
            task = relay.prefix + suffix
            identity = f"{task}/{occurrence}"
            if identity in c.used_ids:
                break
            if not isinstance(c.trace, InterleavedRecords):
                c.trace = InterleavedRecords(c.trace, True)
                host.log = InterleavedRecords(host.log, False)
            heappop(relay.events)
            host.now = Time.from_ticks(at)
            c._register(identity, None, None)
            del c.tasks[identity]
            event = Occurrence(program, at - program.origin, c.serial - program.serial, identity, task)
            c.trace.insert_run(event, len(program.rows))
            host.log.insert_run(event, len(program.host_ticks))
            callbacks += len(program.host_ticks) - 1
            consumed += 1
            c.serial += program.flows
            c.generation += program.allocations
            c.stats["rate_allocations"] += program.allocations
            c.isl.version += program.allocations
            c.delivery_paths[identity] = program.path
            host.now = Time.from_ticks(end)
            c.last_time = Time.from_ticks(at + program.last_settle)
            c.last_ns = c.last_time.ticks / 10**9
            relay.reply(driver, slot)
        if not consumed:
            return False
        # Private timeline rows have no observers in request mode. Preserve
        # numbering for all subsequent real events, including deadlines.
        host.sequence += callbacks + consumed
        c.loop._sequence = count(next(c.loop._sequence) + callbacks)
        driver.counts["isl_operations"] += consumed
        driver.counts["isolated_isl_operations"] += consumed
        return True
