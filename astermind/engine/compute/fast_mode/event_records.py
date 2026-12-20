"""Lossless views for repeated ISL operator events at different clock origins."""
from bisect import bisect_right
from dataclasses import dataclass

from astermind.engine.clock import Time
from astermind.engine.record_store import CompressedRecords, RecordView


@dataclass(slots=True)
class Occurrence:
    sample: object
    shift: int
    serial_shift: int
    identity: str
    task: str
    released: bool = False

    def host_row(self, index):
        tick = self.sample.host_ticks[index + self.released] + self.shift
        return dict(time_s=Time.from_ticks(tick), kind="external_callback",
                    request_id=None, time_ticks=str(tick))

    def trace_row(self, index):
        row = self.sample.rows[index].copy()
        tick = int(row["time_ticks"]) + self.shift
        row["time_ticks"] = str(tick)
        if "time_ns" in row:
            row["time_ns"] = tick / 10**9
        if row["kind"] == "comm_plan":
            row.update(id=self.identity, task_id=self.task)
        elif row["kind"] == "allocation":
            row["flows"] = {self._flow(k): v for k, v in row["flows"].items()}
        else:
            row.update(id=self._flow(row["id"]), task=self.identity)
            if row["kind"] == "service":
                start = int(row["start_ticks"]) + self.shift
                row.update(start_ticks=str(start), end_ticks=str(tick),
                           start_ns=start / 10**9, end_ns=tick / 10**9)
        return row

    def _flow(self, key):
        return self.identity + "/p2p/" + str(int(key.rsplit("/", 1)[1]) + self.serial_shift)


@dataclass(slots=True)
class RepeatedCallback:
    tick: int

    def host_row(self, index):
        return dict(time_s=Time.from_ticks(self.tick), kind="external_callback",
                    request_id=None, time_ticks=str(self.tick))


class InterleavedRecords(CompressedRecords):
    """Unmodified live storage plus runs reconstructed on read, in emission order."""
    def __init__(self, live, is_trace):
        list.__init__(self)
        self.live = live
        self.loop = getattr(live, "loop", None)
        self.render = ((lambda event, i: event.trace_row(i)) if is_trace
                       else (lambda event, i: event.host_row(i)))
        self.starts, self.blocks = [], []
        self.extra = 0

    def append(self, row):
        self.live.append(row)

    def repeat_callback(self, at, count):
        self.insert_run(RepeatedCallback(at.ticks), count)

    def insert_run(self, event, count):
        self.starts.append(len(self))
        self.extra += count
        self.blocks.append((event, count, self.extra))

    def __len__(self):
        return len(self.live) + self.extra

    def __getitem__(self, key):
        if isinstance(key, slice):
            return RecordView(self, range(len(self))[key])
        if key < 0:
            key += len(self)
        if not 0 <= key < len(self):
            raise IndexError(key)
        i = bisect_right(self.starts, key) - 1
        if i < 0:
            return self.live[key]
        event, count, total = self.blocks[i]
        offset = key - self.starts[i]
        if offset < count:
            return self.render(event, offset)
        return self.live[key - total]

    def __iter__(self):
        live = iter(self.live)
        position = 0
        for start, (event, count, _) in zip(self.starts, self.blocks):
            for _ in range(position, start):
                yield next(live)
            for j in range(count):
                yield self.render(event, j)
            position = start + count
        yield from live
