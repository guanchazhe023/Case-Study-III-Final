"""Sparse native vLLM 0.30 block-pool observer for the single-Cell experiment."""
from inspect import signature


def install(plane, verify=False):
    pool = plane.pool
    full_snapshot = plane.storage_snapshot
    blocks = pool.blocks
    usable = sum(not b.is_null for b in blocks)
    states = {}
    dirty = {b.block_id for b in blocks if not b.is_null and
             (b.ref_cnt or b.block_hash is not None)}
    totals = [0, 0, 0]
    stats = {"snapshots": 0, "dirty_blocks_examined": 0, "verified": 0}

    class ReadyHashes(dict):
        def __setitem__(self, key, value):
            dirty.add(key)
            super().__setitem__(key, value)

    plane.ready_hashes = ReadyHashes(plane.ready_hashes)

    def track(name, parameter, sequence=False):
        original = getattr(pool, name)
        sig = signature(original)

        def wrapped(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            value = bound.arguments[parameter]
            if sequence:
                items = tuple(value)
                bound.arguments[parameter] = items
                dirty.update(b.block_id for b in items)
            else:
                dirty.add(value.block_id)
            return original(*bound.args, **bound.kwargs)
        setattr(pool, name, wrapped)

    track("touch", "blocks", True)
    track("free_blocks", "ordered_blocks", True)
    track("unpin_blocks", "blocks", True)
    track("_insert_block_hash", "block")
    track("_remove_cached_block_hashes", "block")
    original_get = pool.get_new_blocks

    def get_new(*args, **kwargs):
        result = original_get(*args, **kwargs)
        dirty.update(b.block_id for b in result)
        return result
    pool.get_new_blocks = get_new
    original_reset = pool.reset_prefix_cache

    def reset(*args, **kwargs):
        dirty.update(states)
        dirty.update(plane.ready_hashes)
        return original_reset(*args, **kwargs)
    pool.reset_prefix_cache = reset

    def snapshot():
        stats["snapshots"] += 1
        stats["dirty_blocks_examined"] += len(dirty)
        for block_id in dirty:
            b = blocks[block_id]
            if b.is_null:
                continue
            ready = b.block_hash is not None and plane.ready_hashes.get(block_id) == b.block_hash
            state = (b.ref_cnt > 0, ready, ready and b.ref_cnt == 0)
            previous = states.get(block_id, (False, False, False))
            for i in range(3):
                totals[i] += state[i] - previous[i]
            if any(state):
                states[block_id] = state
            else:
                states.pop(block_id, None)
        dirty.clear()
        referenced, cached, evictable = totals
        size = plane.config.kv_block_size_tokens * plane.config.kv_bytes_per_token
        requests = plane.scheduler.requests
        result = dict(source="native_vllm_block_pool", state_version=plane.version,
            capacity=plane.scheduler.orbitserve_capacity, total_blocks=pool.num_gpu_blocks,
            usable_blocks=usable, referenced_unique_blocks=referenced, referenced_bytes=referenced*size,
            free_or_reclaimable_blocks=pool.get_num_free_blocks(), kv_cache_usage=plane.scheduler.kv_cache_manager.usage,
            ready_cached_blocks=cached, evictable_cached_blocks=evictable,
            migration_reserved_blocks=sum(len(t["new"]) for t in plane.imports.values()),
            waiting_request_ids=[rid for rid,r in requests.items() if r.status.name != "RUNNING"],
            running_request_ids=[rid for rid,r in requests.items() if r.status.name == "RUNNING"],
            records=[] if getattr(plane,"counters_only",False) else list(plane.records))
        if verify:
            full = full_snapshot()
            if result != full:
                raise AssertionError({k:(v,full[k]) for k,v in result.items() if v != full[k]})
            stats["verified"] += 1
        return result
    plane.storage_snapshot = snapshot
    return stats
