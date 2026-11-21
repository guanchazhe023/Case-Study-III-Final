"""Extend symbolic SHA block chains only for newly completed native blocks."""
import hashlib

def install(plane, verify=False):
    original_add = plane.add_request
    stats = {"calls": 0, "new_blocks": 0, "verified": 0}
    def add_request(spec):
        original_add(spec)
        request = plane.scheduler.requests[spec.request_id]
        old = request._block_hasher
        if old is None:
            return
        history = plane.histories.get(spec.request_id)
        identity = history or {
            "session_id": f"request:{spec.request_id}",
            "context_id": spec.request_id,
            "token_keys": tuple(f"input:{i}" for i in range(spec.input_tokens)),
        }
        keys = identity["token_keys"]
        block_size = plane.config.kv_block_size_tokens
        seed = hashlib.sha256(identity["session_id"].encode()).digest()
        def hasher(current):
            stats["calls"] += 1
            count = len(current.block_hashes)
            total = len(keys) + len(current.output_token_ids)
            complete = total // block_size
            if complete < count:
                raise ValueError("Symbolic token history shrank")
            parent = current.block_hashes[-1] if count else seed
            result = []
            for block in range(count, complete):
                digest = hashlib.sha256(parent)
                for index in range(block * block_size, (block + 1) * block_size):
                    key = keys[index] if index < len(keys) else f"{identity['context_id']}:output:{index-len(keys)}"
                    encoded = key.encode()
                    digest.update(len(encoded).to_bytes(8, "big"))
                    digest.update(encoded)
                parent = digest.digest()
                result.append(parent)
            stats["new_blocks"] += len(result)
            if verify:
                if result != old(current):
                    raise AssertionError("Incremental SHA chain differs from original")
                stats["verified"] += 1
            return result
        request._block_hasher = hasher
    plane.add_request = add_request
    return stats
