"""Vector of dependency-ordered ISL operators in an uninterrupted idle window."""
from bisect import bisect_right
from dataclasses import dataclass

from .event_records import Occurrence
from .task_history import DeliveryPaths, UsedTasks


@dataclass(slots=True)
class SeriesRecords:
    layout: object
    at: int
    prefix: str
    entry: str | None
    serial: int
    released: bool

    def _event(self, i):
        op = self.layout.ops[i]
        name = self.layout.names[i]
        if name is None:
            task = identity = self.entry
        else:
            task = self.prefix + name
            identity = self.prefix + self.layout.ids[i]
        return Occurrence(op, self.at + self.layout.trace_offsets[i] - op.origin,
                          self.serial + self.layout.serials[i] - op.serial, identity, task)

    def trace_row(self, index):
        i = bisect_right(self.layout.trace_ends, index)
        return self._event(i).trace_row(index - (self.layout.trace_ends[i-1] if i else 0))

    def host_row(self, index):
        index += self.released
        i = bisect_right(self.layout.log_ends, index)
        return self._event(i).host_row(index - (self.layout.log_ends[i-1] if i else 0))


class OrderedWaves:
    """No end-time lookup. Recompute all local and remote edges for each run."""
    def __init__(self, plan, entry, samples):
        self.ops, self.names, self.ids, self.paths = [], [], [], []
        self.log_ends, self.trace_ends, self.serials = [], [], []
        self.flows = self.allocations = 0
        log = trace = 0
        self.instructions = []
        incoming = [[] for _ in plan.descriptors]
        for src, edges in enumerate(plan.successors):
            for target, delay in edges:
                incoming[target].append((src, delay))
        self.has_entry = entry is not None
        for i, desc in enumerate(plan.descriptors):
            if not i:
                if not self.has_entry:
                    continue
                name = identity = None
                op = samples[entry]
                offset, others = 0, ()
            else:
                name, fields, occurrence = desc
                identity = f"{name}/{occurrence}"
                op = samples[fields]
                # Every ISL must depend on the previous ISL. A branch can
                # compete with its sibling and requires live release order.
                if not incoming[i] or incoming[i][-1][0] != i - 1:
                    self.instructions = None
                    return
                offset, others = incoming[i][-1][1], incoming[i][:-1]
            self.ops.append(op)
            self.names.append(name)
            self.ids.append(identity)
            self.paths.append(op.path)
            self.instructions.append((offset, others, op.elapsed, plan.tails[i]))
            self.serials.append(self.flows)
            self.flows += op.flows
            self.allocations += op.allocations
            log += len(op.host_ticks)
            trace += len(op.rows)
            self.log_ends.append(log)
            self.trace_ends.append(trace)
        self.by_name = dict(zip(self.ids, self.paths))
        self.distinct = (len(self.ids) == len(self.by_name)
                         and all(k is None or k.startswith(":") for k in self.ids))
        self.trace_offsets = None

    def run(self, relay, at, limit, comm, released):
        # Keep temporary results private until the whole interval is proven
        # safe. Otherwise the caller advances just up to the first conflict.
        # Only record timestamps need a translation table. The simulation
        # always walks the current services, even on a repeated layout.
        offsets = [] if self.trace_offsets is None else None
        last = at if self.has_entry else at - self.instructions[0][0]
        ends = [] if self.has_entry else [last]
        finish = relay.end
        for delay, other, service, tail in self.instructions:
            start = last + delay
            for src, weight in other:
                bound = ends[src] + weight
                if bound > start:
                    start = bound
            if offsets is not None:
                offsets.append(start - at)
            last = start + service
            ends.append(last)
            if last + tail > finish:
                finish = last + tail
        if limit is not None and last >= limit:
            return None
        prefix = relay.prefix
        entry = relay.entry.task_id if self.has_entry else None
        if offsets is not None:
            self.trace_offsets = offsets
        if type(comm.used_ids) is set and type(comm.delivery_paths) is dict:
            comm.used_ids = UsedTasks(comm.used_ids)
            comm.delivery_paths = DeliveryPaths(comm.delivery_paths, comm.used_ids)
        if not (isinstance(comm.used_ids, UsedTasks)
                and comm.used_ids.insert(relay.handle, prefix, entry, self)):
            names = [prefix + name if name is not None else entry for name in self.ids]
            if len(set(names)) != len(names) or any(name in comm.used_ids for name in names):
                return None
            comm.used_ids.update(names)
            comm.delivery_paths.update(zip(names, self.paths))
        record = SeriesRecords(self, at, prefix, entry, comm.serial, released)
        comm.trace.insert_run(record, self.trace_ends[-1])
        comm.network.host.log.insert_run(record, self.log_ends[-1] - released)
        comm.serial += self.flows
        comm.generation += self.allocations
        comm.stats["rate_allocations"] += self.allocations
        comm.isl.version += self.allocations
        relay.end = finish
        relay.remaining = 0
        relay.events.clear()
        return len(self.ops), self.log_ends[-1] - len(self.ops), last, start + self.ops[-1].last_settle
