"""Extend symbolic session hashes only for completed native KV blocks."""

import hashlib
from .token_bytes import TokenRuns, update


def incremental_hasher(history, spec, block_size):
    """Create one callback per request. vLLM owns the committed hash list."""
    if history is None:
        session = f"request:{spec.request_id}"
        context = spec.request_id
        keys = tuple(f"input:{i}" for i in range(spec.input_tokens))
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
        for start in range(done * block_size, full * block_size, block_size):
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
        return hashes

    return extend
