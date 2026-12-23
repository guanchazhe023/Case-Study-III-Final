"""Run local instructions up to live link dependencies without reserving links."""
from dataclasses import dataclass

from astermind.engine.clock import Time, ticks


@dataclass(frozen=True, slots=True)
class LiveGraph:
    """Static order, individual resource edges, and a slot for each transfer."""
    nodes: tuple
    successors: tuple
    counts: tuple
    roots: tuple

    @classmethod
    def compile(cls, edges, remote):
        nodes, counts, roots = [], [], []
        successors = [[] for _ in edges]
        for j, (index, a, b, rest, occurrence, _) in enumerate(edges):
            parents = [i for i in (a, b, *rest) if i >= 0]
            if not parents:
                roots.append(j)
            for p in parents:
                successors[p].append(j)
            counts.append(len(parents))
            nodes.append((index, occurrence, index in remote))
        return cls(tuple(nodes), tuple(tuple(v) for v in successors), tuple(counts), tuple(roots))


@dataclass(frozen=True, slots=True)
class LiveSchedule:
    program: LiveGraph
    services: tuple
    ids: dict

    def __len__(self):
        return len(self.program.nodes)

    def start(self, executor, step_id, pool_name, execution, calls, state, publish):
        """Propagate earliest times; only actual ISL completions unlock children.

        Each local service was rounded once using the native Clock. Independent
        branches may submit at distinct times and overlap; this is not a barrier.
        """
        clock = executor.loop
        graph = self.program
        transport = getattr(executor, "comm", None)
        private = getattr(transport, "private", None)
        if private is not None:
            duration = private.duration(self, executor, step_id, pool_name, execution, calls)
            if duration is not None:
                clock.schedule(Time.from_ticks(clock.now_s.ticks + duration), 1, "batch:complete",
                               publish, owner_id=executor.cell_id)
                return
        transfers = getattr(transport, "transfers", None)
        if transfers is not None:
            binding = state.get("relay_binding")
            if binding is None:
                binding = transfers.prepare(self, executor, step_id, pool_name, execution, calls)
            if binding is not None:
                tag, plan = binding
                handle = f"{executor.cell_id}/{pool_name}/{step_id}"

                def complete(end_tick):
                    if state["alive"]:
                        clock.schedule(Time.from_ticks(end_tick), 1, "batch:complete",
                                       publish, owner_id=executor.cell_id)

                message = tag, plan, handle, step_id, clock.now_s.ticks, state.get("relay_entry")
                end = transport.grants.accept(*message)
                if end is not None:
                    complete(end)
                    return
                transport.tasks[handle] = complete, lambda e: executor._abort_batch(state, e)
                state["tasks"].add(handle)
                # Send only the current dependency delays for repeated wire
                # identities. The Engine rebinds the exact previous slot.
                from .relay import CellTransfers
                if type(transfers) is CellTransfers and plan is not None:
                    message = (tag, transfers.encode(tag, plan), *message[2:])
                transport.relay = message
                return
        pending = list(graph.counts)
        ready_at = [clock.now_s.ticks] * len(pending)
        remaining = len(pending)
        end = clock.now_s.ticks
        operators = {i: executor._operator(calls[k], execution, step_id) for i, k in self.ids.items()}

        def submit(index, occurrence, slot):
            if not state["alive"]:
                return
            identity = f"{executor.cell_id}/{pool_name}/{step_id}/{self.ids[index]}/{occurrence}"
            executor._submit_batch_task(
                state, operators[index], lambda estimate: resume(slot), identity)

        def release(slot, at, queue):
            nonlocal remaining, end
            remaining -= 1
            if at > end:
                end = at
            for child in graph.successors[slot]:
                if at > ready_at[child]:
                    ready_at[child] = at
                pending[child] -= 1
                if not pending[child]:
                    queue.append(child)

        def drain(queue):
            # Appending to this queue emits each newly-ready slot exactly once.
            for slot in queue:
                index, occurrence, remote = graph.nodes[slot]
                at = ready_at[slot]
                if remote:
                    clock.schedule(Time.from_ticks(at), 3, "kernel:start",
                                   lambda i=index, n=occurrence, s=slot: submit(i, n, s))
                else:
                    release(slot, at + self.services[index], queue)
            if not remaining:
                clock.schedule(Time.from_ticks(end), 1, "batch:complete",
                               publish, owner_id=executor.cell_id)

        def resume(slot):
            if state["alive"]:
                queue = []
                release(slot, clock.now_s.ticks, queue)
                drain(queue)

        drain(list(graph.roots))


def clock_services(prices):
    return tuple(None if value is None else ticks(value) for value in prices)
