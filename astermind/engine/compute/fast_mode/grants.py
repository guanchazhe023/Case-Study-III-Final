"""Exclusive time grants for private Fast workers with idle ISL operators."""
from dataclasses import dataclass
from types import SimpleNamespace

from astermind.engine.clock import Time
from .relay import transfer_fields


@dataclass(slots=True)
class Grant:
    replies: list
    epoch: int
    updates: dict
    limit: int | None


def evaluate(instructions, origin, entry, record=None):
    """Recompute the graph for this occurrence, including all residual edges."""
    last = finish = origin
    ends = [] if entry else [origin]
    start = origin
    for delay, other, service, tail in instructions:
        start = last + delay
        for src, weight in other:
            bound = ends[src] + weight
            if bound > start:
                start = bound
        if record is not None:
            record.append(start)
        last = start + service
        ends.append(last)
        if last + tail > finish:
            finish = last + tail
    return last, finish, start


class CellGrants:
    """A program slot has no authority outside the current Engine grant."""
    def __init__(self):
        self.epoch = None
        self.programs = {}

    def begin(self, worker, replies):
        self.worker = worker
        self.allowed = False
        self.receipts = []
        self.output_index = 0
        if not isinstance(replies, Grant):
            return replies
        if self.epoch != replies.epoch:
            self.epoch = replies.epoch
            self.programs.clear()
        for tag, (instructions, entry, tail) in replies.updates.items():
            _, duration, _ = evaluate(instructions, 0, entry is not None)
            self.programs[tag] = max(duration, tail), entry
        self.limit = replies.limit
        self.allowed = True
        return replies.replies

    def accept(self, tag, new, handle, step, start, entry):
        if new is not None:
            self.programs.pop(tag, None)
            return None
        worker = self.worker
        if (not self.allowed or tag not in self.programs or len(self.receipts) >= 128
                or worker.starts or worker.failures or worker.completed
                or worker.transport.releases):
            return None
        # The first token causes a live transmission even under
        # first_then_rest. Never advance through it or a request exit.
        outputs = worker.outputs
        for i in range(self.output_index, len(outputs)):
            if not outputs[i].token_start:
                return None
        self.output_index = len(outputs)
        duration, expected = self.programs[tag]
        if expected != (transfer_fields(entry) if entry is not None else None):
            return None
        end = start + duration
        if self.limit is not None and end >= self.limit:
            return None
        self.receipts.append((tag, handle, step, start, end))
        return end


class EngineGrants:
    def __init__(self, windows):
        self.windows = windows
        self.epoch = 0
        self.layouts = {}
        self.updates = {}

    def reset(self):
        self.epoch += 1
        self.layouts.clear()
        self.updates.clear()

    def replace(self, key, tag):
        self.layouts.get(key, {}).pop(tag, None)
        self.updates.get(key, {}).pop(tag, None)

    def learn(self, relay, layout, entry):
        tag = getattr(relay, "tag", None)
        if tag is None or (hasattr(relay, "entry") and entry is None):
            return
        known = self.layouts.setdefault(relay.key, {})
        if known.get(tag) is not layout:
            known[tag] = layout
            self.updates.setdefault(relay.key, {})[tag] = layout.instructions, entry, layout.base_tail

    def issue(self, driver, key, replies, boundary):
        windows = self.windows
        if (not self.layouts.get(key) or not replies or driver.ready or driver.transfers
                or driver.sim._parent_waiters
                or driver.sim.config.output_delivery not in ("first_then_rest", "on_completion")
                or windows.routes is not windows.comm.routes or not windows.available()):
            return replies
        bounds = (boundary, windows.routes.frame.valid_until_s, driver.host.end)
        limit = min((t.ticks for t in bounds if t is not None), default=None)
        return Grant(replies, self.epoch, self.updates.pop(key, {}), limit)

    def schedule(self, driver, key, receipt):
        tag, handle, step, start, finish = receipt
        layout = self.layouts[key][tag]
        launch = start + layout.instructions[0][0]
        entry = SimpleNamespace(task_id=handle + "/input/0") if layout.has_entry else None
        run = SimpleNamespace(handle=handle, prefix=handle+"/"+step, entry=entry,
                              end=start+layout.base_tail, events=[])

        def dispatch():
            w, host = self.windows, driver.host
            if (not w.available() or w.routes is not w.comm.routes
                    or (host.heap and host.heap[0][0] < finish)
                    or (driver.heap and driver.heap[0][0] < finish)):
                raise RuntimeError("external event inside an exclusive ISL grant")
            progress = layout.run(run, launch, None, w.comm, True)
            if progress is None or run.end != finish:
                raise RuntimeError("inconsistent Cell and Engine operator clocks")
            w._publish(driver, None, *progress, True)

        driver.host.push(Time.from_ticks(launch), 31, "external_callback", payload=dispatch)
        driver.counts["isl_programs"] += 1
        driver.counts["granted_isl_programs"] += 1
