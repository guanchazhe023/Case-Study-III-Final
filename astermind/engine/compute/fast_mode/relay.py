"""ISL dependencies at a Cell boundary. Only the Engine assigns network service."""
from collections import OrderedDict
from dataclasses import dataclass
from heapq import heappop, heappush

from astermind.engine.clock import Time
from astermind.engine.comm.operator import CommunicationOperator
from .transfer_costs import TransferCosts


def transfer_fields(op):
    return (op.operation, op.algorithm, op.participants, op.bytes, op.bytes_semantics,
            op.ring_order, op.reduction, op.partition_bytes, op.traffic_matrix_bytes, op.cell_id)


@dataclass(frozen=True, slots=True)
class TransferPlan:
    """Each edge carries only local kernel time, in the native integer clock.

    Node 0 denotes the start of the device graph. All other nodes are actual
    ISL operations. A terminal edge ends at a local sink, not another transfer.
    """
    descriptors: tuple
    successors: tuple
    counts: tuple
    tails: tuple

    @staticmethod
    def _release_order(graph, origin, children, slots, limit):
        # When two siblings tie, retain the original local FIFO rather than
        # their topological sort order. Only descendants can still be waiting
        # on this reply. Other parents of an unlocked call are already done.
        # A branch blocked by another ISL cannot affect the relative order
        # of the ready subsequence. Do not traverse through the next ISL.
        counts = {origin: 0}
        queue = [origin]
        work = 0
        for i in queue:
            for child in graph.successors[i]:
                work += 1
                if work > limit:
                    return work
                if child not in counts:
                    counts[child] = 0
                    if child not in slots:
                        queue.append(child)
                counts[child] += 1
        order = {}
        queue = [origin]
        for i in queue:
            for child in graph.successors[i]:
                counts[child] -= 1
                if not counts[child]:
                    if child in slots:
                        order[slots[child]] = len(order)
                    else:
                        queue.append(child)
        children.sort(key=lambda edge: order[edge[0]])
        return work

    @classmethod
    def compile(cls, graph, services, descriptors, *, tape=None):
        # Distribute max(predecessors) + kernel_time over the last ISL
        # completions on each path. Keep every possible critical predecessor.
        # Never sum competing transfer times or predict the next network rate.
        n = len(graph.nodes)
        inputs = [{} for _ in range(n)]
        pending = list(graph.counts)
        queue = list(graph.roots)
        for i in queue:
            inputs[i][0] = 0
        ops, edges, tails, counts = [None], [[]], [0], [0]
        slots = {}
        incoming = [{}]
        work = 0
        for i in queue:
            index, occurrence, remote = graph.nodes[i]
            ready = inputs[i]
            if len(ready) > 1 and graph.counts[i] > 1:
                # A link cannot finish before it starts. If B depends on A
                # with local delay d, then B+t dominates A+s for d+t >= s.
                # Use only direct proofs so long residual paths stay bounded.
                for src, delay in tuple(ready.items()):
                    work += len(incoming[src])
                    if work > 32 * n:
                        return None
                    for parent, bound in incoming[src].items():
                        if parent not in ready:
                            continue
                        if (tape.dominates(bound, delay, ready[parent]) if tape is not None
                                else bound + delay >= ready[parent]):
                            del ready[parent]
            if remote:
                incoming.append(ready)
                slot = len(ops)
                slots[i] = slot
                ops.append((*descriptors[index], occurrence))
                edges.append([])
                tails.append(0)
                counts.append(len(ready))
                for source, delay in ready.items():
                    edges[source].append((slot, delay))
                finish = {slot: 0}
            else:
                cost = services[index]
                finish = {src: (tape.combine(offset, cost) if tape is not None else offset + cost)
                          for src, offset in ready.items()}
            inputs[i] = None
            if not graph.successors[i]:
                for src, offset in finish.items():
                    tails[src] = (tape.combine(tails[src], offset, True) if tape is not None
                                  else max(tails[src], offset))
            for j in graph.successors[i]:
                work += len(finish)
                if work > 32 * n:
                    # Dense, high fan-in graphs keep the original live walk.
                    return None
                dest = inputs[j]
                for src, offset in finish.items():
                    if tape is not None:
                        dest[src] = tape.combine(offset, dest.get(src, 0), True)
                    elif offset > dest.get(src, -1):
                        dest[src] = offset
                pending[j] -= 1
                if not pending[j]:
                    queue.append(j)
        if len(queue) != n or len(ops) < 2:
            raise ValueError("incomplete ISL execution graph")
        for origin, slot in slots.items():
            children = edges[slot]
            if len(children) > 1:
                work += cls._release_order(graph, origin, children, slots, 32 * n - work)
                if work > 32 * n:
                    return None
        return cls(tuple(ops), tuple(map(tuple, edges)), tuple(counts), tuple(tails))


@dataclass(frozen=True, slots=True)
class TransferUpdate:
    """Use an already delivered slot for the wire identities, never its costs."""
    reference: int
    successors: tuple
    tails: tuple

    def expand(self, previous):
        return TransferPlan(previous.descriptors, self.successors, previous.counts, self.tails)


class CellTransfers:
    """Bounded dictionary shared by one Cell and its ordered IPC peer.

    Equal graph objects from different deployments are never interchangeable.
    Rebind the step ID on every use, and specialize only identical integer
    per-kernel service vectors. Dynamic matrices use the original executor.
    """
    def __init__(self, capacity=128):
        # One dictionary per Cell. A tag is replaced on both peers in
        # the same ordered packet. Keep frequently revisited EP loads
        # across context tiles without retaining every novel prefill.
        self.capacity = capacity
        self.programs = OrderedDict()
        self.service_tags = {}
        self.by_cost = {}
        self.wire = {}
        self.last_sent = None

    def encode(self, tag, plan):
        """Ordered pipes deliver each new tag before it can be referenced."""
        if plan is None:
            return None
        previous = self.last_sent
        self.last_sent = tag, plan
        if previous is not None:
            ref, original = previous
            if (original.counts == plan.counts and original.descriptors == plan.descriptors):
                return TransferUpdate(ref, plan.successors, plan.tails)
        return plan

    @staticmethod
    def descriptors(schedule, executor, step, pool, execution, calls):
        """Bind this invocation's transfer sizes and rank placement."""
        descriptors = {}
        for index, name in schedule.ids.items():
            if not name.startswith(step + ":"):
                return None
            op = executor._operator(calls[name], execution, step)
            if op.traffic_matrix_bytes or op.task_id != f"{executor.cell_id}/{pool}/{step}/{name}":
                return None
            descriptors[index] = name[len(step):], transfer_fields(op)
        return descriptors

    def prepare(self, schedule, executor, step, pool, execution, calls):
        from astermind.engine.comm.native_intra import native_enabled
        if native_enabled(executor.comm.policy, executor.cell_id):
            return None
        graph, prices = schedule.program, schedule.services
        identity = id(graph), id(prices)
        tag = self.service_tags.get(identity)
        if tag is None:
            tag = self.by_cost.get((id(graph), prices))
        if tag is not None:
            self.programs.move_to_end(tag)
            return (tag, None) if self.programs[tag][2] is not None else None
        wire = self.wire.get(id(graph))
        plan = None
        if wire is not None and wire[0] is graph:
            descriptors = wire[1]
            # A second distinct price vector is the first evidence that
            # preparing an expression for this graph may be useful.
            if wire[2] is None:
                wire[2] = TransferCosts.learn(TransferPlan, graph, prices, descriptors) or False
            if wire[2]:
                plan = wire[2].evaluate(prices)
        else:
            descriptors = self.descriptors(schedule, executor, step, pool, execution, calls)
            if descriptors is None:
                return None
            if len(self.wire) >= 8:
                self.wire.clear()
            self.wire[id(graph)] = [graph, descriptors, None]
        if plan is None:
            plan = TransferPlan.compile(graph, prices, descriptors)
        tag = len(self.programs)
        if tag == self.capacity:
            tag, (previous, costs, _) = self.programs.popitem(last=False)
            del self.service_tags[id(previous), id(costs)]
            del self.by_cost[id(previous), costs]
        # Retain both objects as long as their identity keys are reachable.
        self.programs[tag] = graph, prices, plan
        self.service_tags[identity] = tag
        self.by_cost[id(graph), prices] = tag
        return (tag, plan) if plan is not None else None


class ActiveTransfers:
    """State of one network dependency graph, private to the Engine."""
    def __init__(self, plan, key, handle, step, start, entry=None):
        self.plan = plan
        self.key = key
        self.handle = handle
        self.prefix = handle + "/" + step
        self.pending = list(plan.counts)
        self.ready = [0] * len(self.pending)
        self.remaining = len(self.pending)
        self.end = start
        self.events = []
        self.sequence = 0
        if entry is None:
            self.finish(0, start)
        else:
            self.entry = entry
            self.events.append((start, 0, 0))

    def finish(self, slot, tick):
        self.end = max(self.end, tick + self.plan.tails[slot])
        self.remaining -= 1
        for child, delay in self.plan.successors[slot]:
            self.ready[child] = max(self.ready[child], tick + delay)
            self.pending[child] -= 1
            if not self.pending[child]:
                self.sequence += 1
                heappush(self.events, (self.ready[child], self.sequence, child))

    @property
    def next_at(self):
        return Time.from_ticks(self.events[0][0]) if self.events else None

    def release(self, driver, at):
        while self.events and self.events[0][0] == at.ticks:
            _, _, slot = heappop(self.events)
            driver.host.push(at, 31, "external_callback",
                             payload=lambda i=slot: self.submit(driver, i))

    def submit(self, driver, slot):
        if driver.idle_windows is not None and driver.idle_windows.on_release(driver, self, slot):
            return
        # Siblings already released by the Cell stay submitted even when
        # a simultaneous transfer fails. Only their replies become stale.
        if slot:
            suffix, fields, occurrence = self.plan.descriptors[slot]
            task = self.prefix + suffix
            op = CommunicationOperator(*fields, task)
            identity = f"{task}/{occurrence}"
        else:
            op = self.entry
            identity = op.task_id
            fields = transfer_fields(op)
        driver.counts["isl_operations"] += 1

        def done(_):
            self.reply(driver, slot)
        if driver.idle_windows is not None:
            done = driver.idle_windows.observe(driver, fields, identity, done)
            driver.idle_windows.comm.submit(
                op, done, lambda e: self.reply(driver, slot, e), task_id=identity, _relay_release=(self, slot))
            return
        driver.sim.network.communication_policy.submit(
            op, done, lambda e: self.reply(driver, slot, e), task_id=identity)

    def reply(self, driver, slot, error=None):
        if driver.transfers.get(self.key) is not self:
            return
        if error is None:
            self.finish(slot, driver.now.ticks)
        self.notify(driver, error)

    def notify(self, driver, error=None):
        if self.remaining and error is None:
            driver.ready[self.key] = driver.now
            return
        if error is None and driver.idle_windows is not None:
            comm = driver.idle_windows.comm
            if comm._discard_trace():
                from .task_history import compact_history
                compact_history(comm, self)
        del driver.transfers[self.key]
        driver.replies[self.key].append((self.handle, self.end, error))
        driver.ready[self.key] = driver.now
