"""Bound the hosted Final timeline's arrival queue and retained input rows."""

from array import array
from codecs import BOM_UTF8
from collections.abc import Mapping
from functools import lru_cache
from hashlib import sha256
from heapq import heappush
from itertools import count
import json
import os


def schedule_arrivals(timeline, rows, arrive):
    """Reserve eager event identity ranges and materialize one ordered arrival.

    `rows` must retain its count and already be in Final's chronological
    `(arrival_time_s, request_id)` order. This adapter owns only hosted Final
    replay's external arrival callbacks, using its pinned timeline protocol.
    """
    from astermind.engine.clock import Time
    from astermind.engine.timeline import TimelineEvent

    host = timeline._host
    if host is None or host.controller is not None:
        raise ValueError("paged arrivals require Final's hosted timeline without a controller")
    offered = len(rows)
    if not offered:
        return
    pending_rows = iter(rows)
    first = next(pending_rows)
    first_time = Time(first["arrival_time_s"])
    if first_time < timeline.now_s:
        raise ValueError("cannot schedule a past or nonfinite event")

    timeline_start = next(timeline._sequence)
    host_start = host.sequence + 1
    timeline._sequence = count(timeline_start + offered)
    host.sequence += offered
    timeline._pending += offered
    position = 0
    current_row = None
    current_event = None

    def enqueue(row, at):
        nonlocal current_row, current_event
        current_row = row
        current_event = TimelineEvent(at, 0, timeline_start + position, "gateway:request")
        heappush(host.heap, (at, 30, host_start + position, "external_callback", None, dispatch))

    def dispatch():
        nonlocal position, current_row, current_event, pending_rows
        row, event = current_row, current_event
        position += 1
        current_row = current_event = None
        if position < offered:
            following = next(pending_rows)
            at = Time(following["arrival_time_s"])
            if at < event.time_s:
                raise ValueError("paged arrival source no longer follows chronological order")
            enqueue(following, at)
        else:
            pending_rows = None
        timeline._pending -= 1
        timeline.events.append(dict(time_s=host.now, priority=event.priority, sequence=event.sequence,
                                    event=event.kind, owner_id=event.owner_id, metadata=event.metadata))
        timeline.current_event = event
        try:
            arrive(row)
        finally:
            timeline.current_event = None

    enqueue(first, first_time)


class _TraceLookup(Mapping):
    def __init__(self, trace):
        self.trace = trace

    def __getitem__(self, key):
        return self.trace.lookup(key)

    def __iter__(self):
        return iter(self.trace._offset_by_id)

    def __len__(self):
        return len(self.trace)


class IndexedArrivalTrace:
    """Sort compact JSONL offsets and decode request rows on demand.

    Rows are treated as immutable after decoding. `byid` supports content lookup
    for nearest/score replay and retains only a bounded number of decoded rows.
    Session-fixed's object-identity bookkeeping continues using the eager rows.
    """

    def __init__(self, path, *, offset, cutoff, absolute, gateway_mapping):
        self._offset, self._cutoff, self._absolute = offset, cutoff, absolute
        self._gateways = dict(gateway_mapping)
        self._source = path.open("rb")
        self._ordered_offsets = array("Q")
        self._offset_by_id = {}
        self.lookup = lru_cache(maxsize=4096)(self._lookup)
        self.byid = _TraceLookup(self)
        try:
            self._index()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _parse(line, offset):
        return json.loads(line.decode("utf-8-sig" if not offset else "utf-8"))

    def _index(self):
        digest = sha256()
        entries = []
        position = 0
        gateways = set()
        before = os.fstat(self._source.fileno())
        for line in self._source:
            offset_in_file = position
            position += len(line)
            digest.update(line)
            text = line.removeprefix(BOM_UTF8) if not offset_in_file else line
            if not text.strip():
                continue
            row = self._parse(line, offset_in_file)
            stamp = row["arrival_time_s"]
            if self._absolute:
                if not self._offset <= stamp < self._offset + self._cutoff:
                    continue
                original, stamp = stamp, stamp - self._offset
            else:
                original = row.get("original_arrival_time_s", stamp)
            if not 0 <= stamp < self._cutoff or abs(original - stamp - self._offset) > 1e-8:
                raise ValueError("Expected the original or rebased window, with matching absolute arrivals")
            entries.append((stamp, row["request_id"], offset_in_file))
            origin = row["gateway_id"]
            gateways.add(self._gateways.get(origin, origin))
        after = os.fstat(self._source.fileno())
        if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise ValueError("request source changed while constructing its arrival index")
        if not entries:
            raise ValueError("No arrivals in requested window")
        # Iterators from different sessions can expose new equal-time turns
        # after another ID already appeared. Sort exactly as the eager driver.
        entries.sort()
        self.first_arrival_s = entries[0][0]
        for _, identifier, offset_in_file in entries:
            if identifier in self._offset_by_id:
                raise ValueError("Duplicate request identities in trace")
            self._offset_by_id[identifier] = offset_in_file
            self._ordered_offsets.append(offset_in_file)
        self.trace_sha256 = digest.hexdigest()
        self.effective_gateways = frozenset(gateways)

    def close(self):
        self.lookup.cache_clear()
        self._source.close()

    def _read_row(self, offset_in_file):
        self._source.seek(offset_in_file)
        row = self._parse(self._source.readline(), offset_in_file)
        if self._absolute:
            stamp = row["arrival_time_s"]
            row.update(original_arrival_time_s=stamp, arrival_time_s=stamp - self._offset)
        origin = row["gateway_id"]
        row.update(original_gateway=origin, effective_gateway=self._gateways.get(origin, origin))
        return row

    def _lookup(self, identifier):
        return self._read_row(self._offset_by_id[identifier])

    def __iter__(self):
        return (self._read_row(offset) for offset in self._ordered_offsets)

    def __len__(self):
        return len(self._ordered_offsets)
