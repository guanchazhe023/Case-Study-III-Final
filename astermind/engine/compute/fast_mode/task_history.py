"""Compact membership and delivery paths for completed operator runs.

Live transfers and arbitrary IDs keep the ordinary tables. A private Cell
uses a distinct handle per step. All calls under a fresh handle can share
the same immutable suffix-to-path table, including an input broadcast.
"""
from collections.abc import Mapping, Set


def _split(identity):
    if isinstance(identity, str):
        parts = identity.split("/", 3)
        if len(parts) == 4:
            return "/".join(parts[:3]), parts[2], parts[3]
    return None, None, None


class UsedTasks(Set):
    def __init__(self, original):
        self.live = original
        self.handles = {_split(identity)[0] for identity in original}
        self.runs = {}
        self.count = 0

    def insert(self, handle, prefix, entry, layout):
        if (handle.count("/") != 2 or not layout.distinct or handle in self.handles
                or handle in self.runs or prefix != handle + "/" + handle.rsplit("/", 1)[1]
                or (entry is not None and entry != handle + "/input/0")):
            return False
        self.runs[handle] = layout
        self.count += len(layout.paths)
        return True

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
