"""Opt-in worker-local K3 overlap support. No invented token hits or cross-Cell lookups."""

from astermind.engine.compute.fast_mode.symbolic import TokenRuns
from astermind.engine.policies import admission


def cut(keys, length):
    if not 0 < length <= len(keys):
        raise ValueError("bad prefix length")
    if length == len(keys):
        return keys
    from bisect import bisect_left

    i = bisect_left(keys.ends, length)
    return TokenRuns(keys.ends[:i] + (length,), keys.labels[: i + 1])


def matches(prev, row):
    return (
        prev["session_id"] == row["session_id"]
        and prev["turn_index"] + 1 == row["turn_index"]
        and prev["prompt_tokens"] + prev["output_tokens"]
        == row["context_tokens_before_turn"]
        and row["prompt_tokens"] >= row["context_tokens_before_turn"]
    )


def available(cell, row, byid):
    sid, parent = row["session_id"], row["parent"]
    store = cell.history_store
    if not parent or (sid, parent) not in store.pending:
        return 0
    if parent not in byid or not matches(byid[parent], row):
        return 0
    native = cell.backend.plan_step.__self__
    req = native.scheduler.requests.get(parent)
    if req is None or req.status.name != "RUNNING":
        return 0
    # vLLM has reserved an entire step, but the event can still be in the future.
    done = req.num_computed_tokens
    if cell._inflight is not None:
        for scheduled in cell._inflight[0].schedule.requests:
            if scheduled.request_id == parent:
                done = min(done, scheduled.computed_tokens)
                break
    span = native.scheduler.hash_block_size
    known = len(store.pending[sid, parent]) + cell._progress[parent]["generated_tokens"]
    bound = min(done, known, row["prompt_tokens"] - 1, len(req.block_hashes) * span)
    if bound < span:
        return 0
    # Read-only lookup across all KDA and MLA groups. Never publish or pin.
    co = native.scheduler.kv_cache_manager.coordinator
    _, hit, _ = co.find_longest_cache_hit(req.block_hashes, bound)
    if not (0 <= hit <= bound and hit % span == 0):
        raise RuntimeError("invalid partial cache length")
    return hit


def install(cells, byid, audit):
    old_bind = admission.legacy_cell_history
    owners = {id(c.history_store): c for c in cells}

    def bind(store, request):
        cell = owners.get(id(store))
        if cell is not None and request.parent_context_id:
            row = byid[request.id]
            if request.parent_context_id == row["parent"]:
                hit = available(cell, row, byid)
                if hit:
                    audit[request.id] = hit
                    return request.session_id, request.parent_context_id
        return old_bind(store, request)

    admission.legacy_cell_history = bind
    for cell in cells:
        _attach(cell.history_store, byid, audit)


def _attach(store, byid, audit):
    prepare, complete = store.prepare, store.complete

    def prepare_child(r):
        hit = audit.get(r.request_id)
        if not hit:
            return prepare(r)
        sid, parent, child = r.session_id, r.parent_context_id, r.context_id
        key = (sid, child)
        if key in store.contexts or key in store.pending or r.prefix_hit_tokens:
            raise ValueError("duplicate or forced overlap")
        base = store.pending[sid, parent]
        if hit <= len(base):
            keys = cut(base, hit)
        else:
            keys = base.extend(parent, "output", 0, hit - len(base))
        # Only eligible tokens keep the parent's identity. Even if upload or
        # queueing is slow, the rest cannot borrow any later parent tokens.
        keys = keys.extend(child, "input", hit, r.input_tokens - hit)
        store.pending[key] = keys
        return dict(
            session_id=sid,
            context_id=child,
            token_keys=keys,
            declared_prefix_hit_tokens=0,
        )

    def finish(r, generated):
        sid = r.session_id
        old = store.tips.get(sid)
        complete(r, generated)
        if old and byid[old]["turn_index"] > byid[r.request_id]["turn_index"]:
            store.tips[sid] = old

    store.prepare = prepare_child
    store.complete = finish
