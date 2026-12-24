"""Extend symbolic session hashes only for completed native KV blocks."""

import hashlib
from bisect import bisect_right
from .symbolic import TokenRuns
from .token_bytes import update


def incremental_hasher(history, spec, block_size, *, bulk=False):
    """Create one callback per request. vLLM owns the committed hash list."""
    if history is None:
        session = f"request:{spec.request_id}"
        context = spec.request_id
        keys = (TokenRuns((spec.input_tokens,), (("input:", 0),))
                if bulk and spec.input_tokens else tuple(f"input:{i}" for i in range(spec.input_tokens)))
    else:
        session = history["session_id"]
        context = history["context_id"]
        keys = history["token_keys"]
    seed = hashlib.sha256(session.encode()).digest()
    prompt = len(keys)

    def extend(request):
        done = len(request.block_hashes)
        full = (prompt + len(request.output_token_ids)) // block_size
        if full < done:
            raise ValueError("native symbolic history shorter than its committed hashes")
        if full == done:
            return []
        parent = request.block_hashes[-1] if done else seed
        hashes = []
        start, stop = done * block_size, full * block_size
        while start < stop:
            # vLLM calls this once with the whole prompt, then incrementally
            # on outputs. Blocks spanning heterogeneous keys still use update().
            if bulk and type(keys) is TokenRuns and stop-start >= 4*block_size:
                if start < prompt:
                    i = bisect_right(keys.ends, start)
                    label, offset = keys.labels[i]
                    end = min(stop, keys.ends[i])
                else:
                    label, offset, end = f"{context}:output:", -prompt, stop
                count = min(65536, (end-start)//block_size)
                if count >= 4:
                    from ..fast_mode.native import token_blocks
                    batch = token_blocks(label, start+offset, block_size, count, parent)
                    if batch is not None:
                        hashes.extend(batch)
                        parent = batch[-1]
                        start += count*block_size
                        continue
            digest = hashlib.sha256(parent)
            if type(keys) is TokenRuns:
                update(digest, keys, start, start + block_size, context)
            else:
                for i in range(start, start + block_size):
                    key = keys[i] if i < prompt else f"{context}:output:{i - prompt}"
                    data = key.encode()
                    digest.update(len(data).to_bytes(8, "big"))
                    digest.update(data)
            parent = digest.digest()
            hashes.append(parent)
            start += block_size
        return hashes

    return extend
