"""Reuse exact immutable K3 history hashes inside the Final Scheduler worker."""

from bisect import bisect_right
from collections import OrderedDict
from hashlib import sha256

from k3_symbolic_history import SymbolicTokens


def _common_length(left, right):
    common = 0
    for (la, lo, hi), (ra, ro, ri) in zip(left.segments, right.segments):
        if la != ra or lo != ro:
            break
        common += min(hi, ri) - lo
        if hi != ri:
            break
    return common


def _block_bytes(keys, first, stop):
    data = bytearray()
    segment = bisect_right(keys.ends, first)
    while first < stop:
        label, start, upper = keys.segments[segment]
        end = keys.ends[segment]
        begin = end - (upper-start)
        cut = min(end, stop)
        prefix = (label+':').encode()
        for index in range(start+first-begin, start+cut-begin):
            suffix = str(index).encode('ascii')
            data.extend((len(prefix)+len(suffix)).to_bytes(8,'big'))
            data.extend(prefix)
            data.extend(suffix)
        first = cut
        segment += 1
    return data


class HistoryBlockHashes:
    def __init__(self, stock, max_sessions=2048):
        self.stock = stock
        self.max_sessions = max_sessions
        self.cache = OrderedDict()

    def __call__(self, history, block_size, computed_length=None):
        keys = history['token_keys']
        if not isinstance(keys, SymbolicTokens) or block_size < 1:
            return self.stock(history, block_size, computed_length)
        length = len(keys) if computed_length is None else min(len(keys), computed_length)
        complete = max(0,length//block_size)
        if not complete:
            return []
        cache_key = (history['session_id'], block_size)
        previous = self.cache.get(cache_key)
        result = []
        if previous is not None:
            old_keys, old_hashes = previous
            reusable = min(complete, len(old_hashes), _common_length(old_keys, keys)//block_size)
            result.extend(old_hashes[:reusable])
        parent = result[-1] if result else sha256(cache_key[0].encode()).digest()
        for position in range(len(result)*block_size, complete*block_size, block_size):
            digest = sha256(parent)
            digest.update(_block_bytes(keys, position, position+block_size))
            parent = digest.digest()
            result.append(parent)
        if previous is None or len(result) >= len(previous[1]):
            self.cache[cache_key] = keys, tuple(result)
            if len(self.cache) > self.max_sessions:
                self.cache.popitem(last=False)
        if cache_key in self.cache:
            self.cache.move_to_end(cache_key)
        return result


def install_history_hash_cache():
    from astermind.engine.compute import cell_storage, native_cell_storage

    stock = cell_storage.history_block_hashes
    if native_cell_storage.history_block_hashes is not stock:
        raise RuntimeError("stock K3 session allocation uses a different hash implementation")
    cached = HistoryBlockHashes(stock)
    cell_storage.history_block_hashes = cached
    native_cell_storage.history_block_hashes = cached
