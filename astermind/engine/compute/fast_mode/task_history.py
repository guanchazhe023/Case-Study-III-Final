"""Compact membership and delivery paths for completed operator runs.

Live transfers and arbitrary IDs keep the ordinary tables. A private Cell
uses a distinct handle per step. All calls under a fresh handle can share
the same immutable suffix-to-path table, including an input broadcast.
"""
from bisect import bisect_left
from collections.abc import Mapping, Set


def _split(identity):
    if isinstance(identity, str):
        parts = identity.split("/", 3)
        if len(parts) == 4:
            return "/".join(parts[:3]), parts[2], parts[3]
    return None, None, None


class _Completed:
    """Intern repeated paths and store consecutive numeric step IDs as ranges.

    Arbitrary, non-canonical or out-of-order handles keep dictionary lookup.
    Only contiguous handles with identical membership and actual paths merge.
    """
    def __init__(self):
        self.ordinary = {}
        self.series = {}

    @staticmethod
    def number(handle):
        if not isinstance(handle, str):
            return None, None
        base, sep, index = handle.rpartition(":")
        if (not sep or not 0 < len(index) <= 18 or not index.isascii()
                or not index.isdecimal() or (len(index) > 1 and index[0] == "0")):
            return None, None
        return base, int(index)

    def get(self, handle):
        base, i = self.number(handle)
        series = self.series.get(base)
        if series is not None and i <= series[1][-1]:
            ends, values = series[1:]
            k = bisect_left(ends, i)
            if series[0][k] <= i:
                return values[k]
        return self.ordinary.get(handle)

    def __contains__(self, handle):
        return self.get(handle) is not None

    def add(self, handle, ids, paths):
        ids, paths = tuple(ids), tuple(paths)
        base, i = self.number(handle)
        if base is not None:
            starts, ends, values = self.series.setdefault(base, ([], [], []))
            if not ends or i > ends[-1]:
                if (ends and i == ends[-1]+1 and ids == values[-1].ids
                        and paths == values[-1].paths):
                    ends[-1] = i
                else:
                    starts.append(i)
                    ends.append(i)
                    values.append(_Paths(ids, paths))
                return
        self.ordinary[handle] = _Paths(ids, paths)

    def items(self):
        yield from self.ordinary.items()
        for base, (starts, ends, values) in self.series.items():
            for start, end, value in zip(starts, ends, values):
                for i in range(start, end+1):
                    yield f"{base}:{i}", value


class _Paths:
    def __init__(self, ids, paths):
        self.ids, self.paths = tuple(ids), tuple(paths)
        self.by_name = dict(zip(self.ids, self.paths))


class UsedTasks(Set):
    def __init__(self, original):
        self.live = original
        self.handles = {_split(identity)[0] for identity in original}
        self.runs = _Completed()
        self.labels = {}
        self.count = 0

    def insert(self, handle, prefix, entry, layout):
        if (handle.count("/") != 2 or not layout.distinct or handle in self.handles
                or handle in self.runs or prefix != handle + "/" + handle.rsplit("/", 1)[1]
                or (entry is not None and entry != handle + "/input/0")):
            return False
        self.runs.add(handle, layout.ids, layout.paths)
        self.count += len(layout.paths)
        return True

    def fold(self, relay, deliveries):
        """Replace an entirely delivered relay by its exact path table."""
        handle = relay.handle
        if (handle.count("/") != 2 or handle in self.runs
                or relay.prefix != handle + "/" + handle.rsplit("/", 1)[1]):
            return
        plan = relay.plan
        key = id(plan), hasattr(relay, "entry")
        item = self.labels.get(key)
        if item is None:
            ids = tuple(f"{suffix}/{i}" for suffix, _, i in plan.descriptors[1:])
            if (len(set(ids)) != len(ids) or any(not label.startswith(":") for label in ids)):
                return
            if key[1]:
                ids = (None, *ids)
            if len(self.labels) >= 64:
                self.labels.clear()
            self.labels[key] = plan, ids
        else:
            ids = item[1]
        if key[1] and relay.entry.task_id != handle + "/input/0":
            return
        names = [relay.prefix + label if label else relay.entry.task_id for label in ids]
        if not self.live.issuperset(names) or not all(name in deliveries for name in names):
            return
        self.runs.add(handle, ids, map(deliveries.__getitem__, names))
        self.count += len(names)
        self.handles.discard(handle)
        self.live.difference_update(names)
        for name in names:
            del deliveries[name]

    def path(self, identity):
        handle, step, tail = _split(identity)
        layout = self.runs.get(handle)
        if layout is None:
            return None
        if tail == "input/0":
            return layout.by_name.get(None)
        if tail.startswith(step + ":"):
            return layout.by_name.get(tail[len(step):])
        return None

    def completed(self):
        for handle, layout in self.runs.items():
            prefix = handle + "/" + handle.rsplit("/", 1)[1]
            for name in layout.ids:
                yield handle + "/input/0" if name is None else prefix + name

    def __len__(self):
        return len(self.live) + self.count

    def __contains__(self, identity):
        return identity in self.live or self.path(identity) is not None

    def __iter__(self):
        yield from self.live
        yield from self.completed()

    def add(self, identity):
        if self.path(identity) is None:
            self.handles.add(_split(identity)[0])
            self.live.add(identity)

    def update(self, identities):
        for identity in identities:
            self.add(identity)


class DeliveryPaths(Mapping):
    def __init__(self, original, used):
        self.live = original
        self.used = used

    def __len__(self):
        return len(self.live) + self.used.count

    def __getitem__(self, identity):
        if identity in self.live:
            return self.live[identity]
        result = self.used.path(identity)
        if result is None:
            raise KeyError(identity)
        return result

    def __iter__(self):
        yield from self.live
        yield from self.used.completed()

    def __setitem__(self, identity, path):
        self.live[identity] = path

    def update(self, rows):
        self.live.update(rows)


def compact_history(c, relay):
    if type(c.used_ids) is set and type(c.delivery_paths) is dict:
        c.used_ids = UsedTasks(c.used_ids)
        c.delivery_paths = DeliveryPaths(c.delivery_paths, c.used_ids)
    if type(c.used_ids) is UsedTasks and type(c.delivery_paths) is DeliveryPaths:
        c.used_ids.fold(relay, c.delivery_paths.live)
