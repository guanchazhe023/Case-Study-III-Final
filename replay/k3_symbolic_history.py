"""Store exact Final K3 token identities as contiguous runs of symbolic names."""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from operator import index

from astermind.engine.compute.cell_storage import SessionHistoryStore


@dataclass(frozen=True, slots=True)
class SymbolicTokens(Sequence):
    segments: tuple[tuple[str, int, int], ...] = ()
    ends: tuple[int, ...] = ()

    def extend(self, label, first, stop):
        if first == stop:
            return self
        return SymbolicTokens(self.segments + ((label, first, stop),),
                              self.ends + (len(self) + stop - first,))

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __iter__(self):
        for label, first, stop in self.segments:
            for i in range(first, stop):
                yield f"{label}:{i}"

    def __getitem__(self, key):
        if isinstance(key, slice):
            first, stop, step = key.indices(len(self))
            if step != 1:
                return tuple(self[i] for i in range(first, stop, step))
            result = []
            for end, (label, start, upper) in zip(self.ends, self.segments, strict=True):
                begin = end - (upper - start)
                if begin >= stop:
                    break
                left, right = max(begin, first), min(end, stop)
                result.extend(f"{label}:{i - begin + start}" for i in range(left, right))
            return tuple(result)
        key = index(key)
        if key < 0:
            key += len(self)
        if not 0 <= key < len(self):
            raise IndexError(key)
        segment = bisect_right(self.ends, key)
        label, first, _ = self.segments[segment]
        before = self.ends[segment - 1] if segment else 0
        return f"{label}:{key - before + first}"

    def __add__(self, suffix):
        # The original vLLM hasher sees an empty suffix at request admission.
        # Its optional full-chain verification may also present completed tokens.
        return tuple(self) + suffix if suffix else self


class CompactSessionHistory(SessionHistoryStore):
    def __init__(self):
        super().__init__()
        self.pending_sessions = set()

    def prepare(self, request):
        if request.session_id is None:
            return super().prepare(request)
        key = request.session_id, request.context_id or request.request_id
        if key in self.contexts or key in self.pending:
            raise ValueError("duplicate context identity")
        if key[0] in self.pending_sessions:
            raise ValueError("concurrent branches of one session are outside this phase")
        parent = request.parent_context_id
        if parent != self.tips.get(key[0]):
            raise ValueError("parent must be the completed current session tip")
        previous = SymbolicTokens() if parent is None else self.contexts[key[0], parent]
        if request.input_tokens < len(previous):
            raise ValueError("linear continuation cannot truncate its parent history")
        keys = previous.extend(f"{key[1]}:input", len(previous), request.input_tokens)
        self.pending[key] = keys
        self.pending_sessions.add(key[0])
        return dict(session_id=key[0], context_id=key[1], token_keys=keys,
                    declared_prefix_hit_tokens=request.prefix_hit_tokens)

    def complete(self, request, generated):
        if request.session_id is None:
            return
        key = request.session_id, request.context_id or request.request_id
        self.contexts[key] = self.pending.pop(key).extend(f"{key[1]}:output", 0, generated)
        self.pending_sessions.remove(key[0])
        self.tips[key[0]] = key[1]

    def abort(self, request):
        key = request.session_id, request.context_id or request.request_id
        if self.pending.pop(key, None) is not None:
            self.pending_sessions.remove(key[0])
