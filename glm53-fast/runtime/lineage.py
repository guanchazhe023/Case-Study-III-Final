"""Return at most a real, immutable prefix. Never read a future completion time or issue a new calculation."""

from partial19 import cut
from astermind.engine.compute.cell_storage import history_block_hashes


def snapshot(cell, prev, child, r, byid):
    sid = r["session_id"]
    uid = prev["request_id"]
    store = cell.history_store
    assert child["parent"] == uid and sid == prev["session_id"] == child["session_id"]
    ctrl = cell.backend.plan_step.__self__
    span = ctrl.scheduler.hash_block_size
    cap = min(
        child["context_tokens_before_turn"],
        r["context_tokens_before_turn"],
        r["prompt_tokens"] - 1,
    )
    if cap < span:
        return None
    completed = store.contexts.get((sid, uid))
    co = ctrl.scheduler.kv_cache_manager.coordinator
    if completed is not None:
        if len(completed) != child["context_tokens_before_turn"]:
            return None
        hashes = history_block_hashes(store.history(sid, uid), span)
        _, hit, _ = co.find_longest_cache_hit(hashes, cap)
        if not hit:
            return None
        assert hit % span == 0 and hit <= cap
        return cut(completed, hit), uid, False
    base = store.pending.get((sid, uid))
    if not base:
        return None
    req = ctrl.scheduler.requests.get(uid)
    if req is None or req.status.name != "RUNNING":
        return None
    cap = min(
        cap,
        req.num_computed_tokens,
        len(base) + cell._progress[uid]["generated_tokens"],
        len(req.block_hashes) * span,
    )
    if cell._inflight is not None:
        for row in cell._inflight[0].schedule.requests:
            if row.request_id == uid:
                cap = min(cap, row.computed_tokens)
    if cap < span:
        return None
    _, hit, _ = co.find_longest_cache_hit(req.block_hashes, cap)
    if not hit:
        return None
    assert hit % span == 0 and hit <= cap
    keys = (
        cut(base, hit)
        if hit <= len(base)
        else base.extend(uid, "output", 0, hit - len(base))
    )
    hashes = history_block_hashes(
        dict(session_id=sid, context_id=uid, token_keys=keys), span
    )
    assert list(req.block_hashes[: len(hashes)]) == list(hashes)
    return keys, uid, True
