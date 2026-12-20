"""Represent declared token identities by contiguous input/output runs.

No KV blocks live here. The vLLM allocator still owns publication, adoption,
eviction and preemption. A run reproduces the exact UTF-8 key of every token.
"""
from bisect import bisect_right
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TokenRuns:
    ends: tuple = ()
    labels: tuple = ()

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def extend(self, context, kind, first, count):
        if not count:
            return self
        start = len(self)
        return TokenRuns(self.ends + (start + count,),
                         self.labels + ((f"{context}:{kind}:", first - start),))

    def __getitem__(self, pos):
        if isinstance(pos, slice):
            return tuple(self[i] for i in range(*pos.indices(len(self))))
        if pos < 0:
            pos += len(self)
        if not 0 <= pos < len(self):
            raise IndexError(pos)
        label, delta = self.labels[bisect_right(self.ends, pos)]
        return label + str(pos + delta)

    def __add__(self, tail):
        return tuple(self) + tail

    def __iter__(self):
        start = 0
        for end, (label, delta) in zip(self.ends, self.labels, strict=True):
            for i in range(start, end):
                yield label + str(i + delta)
            start = end
