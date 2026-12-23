"""Pool no-op communication cleanups on an unobserved request timeline."""
from heapq import heappush
from itertools import count

from astermind.engine.timeline import TimelineEvent
from astermind.engine.compute.offline.summary import _CountOnly


class HorizonCleanup:
    """Keep one heap entry instead of retaining every finished task's closure.

    A task which is still live at the inclusive horizon keeps its original
    FIFO number, even if non-communication callbacks were inserted between
    two reservations. Explicit deadlines always stay on the normal timeline.
    """
    def __init__(self, driver):
        self.host = driver.host
        self.reserved = 0

    def reserve(self, c, horizon, task=None, n=1):
        host, loop = self.host, c.loop
        if (horizon is None or horizon != host.end or host.now >= horizon
                or type(host.log) is not _CountOnly or not host.log.discard_rows
                or not c._discard_trace() or getattr(loop.events, "maxlen", None) != 0
                or loop._host is not host or not host._integer_keys):
            return False
        if not self.reserved:
            host.push(horizon, 130, "external_callback", payload=lambda: self.drain(c))
        else:
            host.sequence += 1
        seq = next(loop._sequence)
        if task is not None:
            task["cleanup_slot"] = host.sequence, seq
        if n > 1:
            host.sequence += n - 1
            loop._sequence = count(seq + n)
        self.reserved += n
        loop._pending += n
        return True

    def drain(self, c):
        host, loop = self.host, c.loop
        skipped = self.reserved
        self.reserved = 0
        # Only unfinished tasks retain a slot. Put their callbacks back
        # into the same heap before any other callback at priority 130.
        for identity, task in c.tasks.items():
            slot = task.pop("cleanup_slot", None)
            if slot is None:
                continue
            skipped -= 1
            serial, seq = slot

            def expire(key=identity, token=task, sequence=seq):
                loop._pending -= 1
                loop.current_event = TimelineEvent(host.now, 100, sequence, "comm:deadline")
                try:
                    if c.tasks.get(key) is token:
                        c._fail(key, "communication deadline exceeded")
                finally:
                    loop.current_event = None

            heappush(host.heap, (host.now.ticks, 130, serial, "external_callback", None, expire))
        loop._pending -= skipped
        # The host counted this dispatcher already.
        host.log.count += skipped - 1
