"""Completed parent copies. Native GLM block publication with simulated transfer time."""

import json, math, os, multiprocessing as mp
from collections import Counter
from pathlib import Path
from astermind.engine.clock import Time
from astermind.engine.compute.cell_storage import history_block_hashes
from astermind.engine.compute.fast_mode.symbolic import TokenRuns
import src.serving.kv_cache.vllm_allocation as alloc

orig = alloc.allocate_vllm030_model_cache
sizes = None


def capture(*args, **kwargs):
    global sizes
    workers, shared = orig(*args, **kwargs)
    specs = alloc.vllm030_worker_cache_specs(args[0], args[1])
    v = tuple(
        tuple(
            sum(specs[i][name].page_size_bytes for name in g.layer_names)
            for g in w.kv_cache_groups
        )
        for i, w in enumerate(workers)
    )
    assert (
        len(v) == 16
        and len(v[0]) == len(shared.kv_cache_groups)
        and all(len(a) == len(v[0]) for a in v)
        and (sizes is None or v == sizes)
    )
    if sizes is None:
        print("wire per rank", v, flush=True)
    sizes = v
    return workers, shared


alloc.allocate_vllm030_model_cache = capture


def channels(w):
    links = {}
    for i in range(w):
        for j in range(i + 1, w):
            links[i, j], links[j, i] = mp.Pipe()
    return links


class Copy:
    def __init__(self, profile, z, k, names, links, tag):
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

        self.make = make_block_hash_with_group_id
        self.z = z
        self.k = k
        self.p = profile
        self.loop = profile.s.loop
        self.links = links
        self.names = names
        self.stats = Counter()
        self.wait = {}
        self.records = {}
        self.pins = 0
        self.tag = tag
        self.ancestors = {}
        self.partial_exports = {}
        self.received = {}
        from astermind.engine.policies import admission

        prior = admission.legacy_cell_history

        def bind(store, request):
            record = self.received.get(request.id)
            if record:
                from k3_policy import has_pending_session

                assert store is record[0] and request.parent_context_id == record[1]
                if not has_pending_session(store, request.session_id):
                    tip = store.tips.get(request.session_id)
                    if (
                        not tip
                        or self.p.byid[tip]["turn_index"]
                        < self.p.byid[request.id]["turn_index"]
                    ):
                        return request.session_id, request.parent_context_id
                self.stats["stale_admit"] += 1
                del self.received[request.id]
            return prior(store, request)

        admission.legacy_cell_history = bind
        for name in names:
            store = self.p.s.cells[name].history_store
            prepare = store.prepare

            def handle(request, store=store, prepare=prepare):
                record = self.received.pop(request.request_id, None)
                if not record:
                    return prepare(request)
                owner, parent, keys = record
                sid = request.session_id
                assert (
                    store is owner
                    and request.parent_context_id == parent
                    and len(keys) < request.input_tokens
                )
                cid = request.context_id or request.request_id
                assert (sid, cid) not in store.pending and (
                    sid,
                    cid,
                ) not in store.contexts
                tokens = keys.extend(
                    cid, "input", len(keys), request.input_tokens - len(keys)
                )
                store.pending[sid, cid] = tokens
                return dict(
                    session_id=sid,
                    context_id=cid,
                    token_keys=tokens,
                    declared_prefix_hit_tokens=0,
                )

            store.prepare = handle
        self.on = os.environ["X19_MODE"] == "on"
        assert sizes
        transport = profile.transport

        def gated(src, dst, size, op, rid, cb):
            if op == "request_input" and rid in self.wait:
                ready = self.wait.pop(rid)

                def after():
                    if self.loop.now_s < ready:
                        self.loop.schedule(ready, 1, "x19:after-import", cb)
                    else:
                        cb()

                return transport(src, dst, size, op, rid, after)
            return transport(src, dst, size, op, rid, cb)

        profile.s._submit = gated

    def cell(self, i):
        return self.p.s.cells[self.names[i % self.k]]

    def export(self, i, r):
        c = self.cell(i)
        store = c.history_store
        row = None if i in self.extra else self.p.byid[r["parent"]]
        sid, parent = r["session_id"], r["parent"]
        ctrl = c.backend.plan_step.__self__
        span = ctrl.scheduler.hash_block_size
        active = (sid, parent) in store.pending
        if i in self.extra:
            keys, ancestor, depth, live = self.extra[i]
            assert (
                len(keys) > 0
                and len(keys) % span == 0
                and len(keys) <= r["context_tokens_before_turn"]
            )
            h = dict(session_id=sid, context_id=ancestor, token_keys=keys)
            active = False
            row = None
            self.stats["ancestor_offers"] += 1
            self.ancestors[r["request_id"]] = [ancestor, depth, live, len(keys), i]
        elif active:
            import partial19

            bound = partial19.available(c, r, self.p.byid)
            assert bound and bound % span == 0
            base = store.pending[sid, parent]
            if bound <= len(base):
                keys = partial19.cut(base, bound)
            else:
                assert bound - len(base) <= c._progress[parent]["generated_tokens"]
                keys = base.extend(parent, "output", 0, bound - len(base))
            h = dict(session_id=sid, context_id=parent, token_keys=keys)
            row = None
            self.stats["live_snapshots"] += 1
        else:
            assert store.tips.get(sid) == parent
            h = store.history(sid, parent)
            keys = h["token_keys"]
            assert len(keys) == r["context_tokens_before_turn"]
        assert isinstance(keys, TokenRuns)
        hashes = history_block_hashes(h, span)
        if active:
            native = ctrl.scheduler.requests[parent]
            assert list(native.block_hashes[: len(hashes)]) == list(hashes)
            assert bound <= native.num_computed_tokens
        groups, hit, _ = (
            ctrl.scheduler.kv_cache_manager.coordinator.find_longest_cache_hit(
                hashes, min(len(keys), r["prompt_tokens"] - 1)
            )
        )
        assert span == 64 and hit and hit % span == 0
        if active:
            assert hit == bound
        pages = []
        blocks = []
        for gid, group in enumerate(groups):
            for idx, blk in enumerate(group):
                if blk.is_null:
                    continue
                assert idx < hit // span
                key = hashes[idx]
                assert blk.block_hash == self.make(key, gid)
                if ctrl.ready_hashes.get(blk.block_id) != blk.block_hash:
                    # Never export a block whose computation has not completed.
                    self.stats["unready_skipped"] += 1
                    return None, None
                pages.append((gid, key))
                blocks.append(blk)
        if i in self.extra:
            assert hit == len(keys)
        assert {x[0] for x in pages} == set(range(len(sizes[0])))
        ctrl.pool.touch(blocks)
        self.pins += 1

        def unpin():
            ctrl.pool.free_blocks(blocks)
            self.pins -= 1

        return (row, keys, hit, pages), unpin

    def receive(self, i, j, r, payload):
        self.stats["eligible"] += 1
        from k3_policy import has_pending_session

        prev, keys, hit, pages = payload
        c = self.cell(j)
        store = c.history_store
        sid = r["session_id"]
        rid = r["request_id"]

        def busy():
            tip = store.tips.get(sid)
            return has_pending_session(store, sid) or (
                tip and self.p.byid[tip]["turn_index"] >= r["turn_index"]
            )

        if busy():
            self.stats["session_conflict"] += 1
            return 0
        ctrl = c.backend.plan_step.__self__
        pool = ctrl.pool
        existing = []
        missing = []
        for gid, key in pages:
            block = pool.get_cached_block(key, [gid])
            if block is not None:
                existing.extend(block)
            else:
                missing.append((gid, key))
        if not missing:
            self.stats["already_resident"] += 1
            return 0
        pool.touch(existing)
        if (
            len(missing) + ctrl.scheduler.kv_cache_manager.watermark_blocks
            > pool.get_num_free_blocks()
        ):
            pool.free_blocks(existing)
            self.stats["capacity_blocked"] += 1
            return 0
        new = pool.get_new_blocks(len(missing))
        parts = [sum(rank[g] for g, h in missing) for rank in sizes]
        size = sum(parts)
        assert size > 0
        frame = self.p.frame(float(self.loop.now_s))
        a, b = self.p.positions[i, frame], self.p.positions[j, frame]
        ra = math.sqrt(sum(u * u for u in a))
        rb = math.sqrt(sum(u * u for u in b))
        angle = math.acos(
            max(-1.0, min(1.0, sum(u * v for u, v in zip(a, b)) / (ra * rb)))
        )
        d = 6828.137 * angle + abs(ra - 6828.137) + abs(rb - 6828.137)
        elapsed = Time(size * 8 / 400e9 + d / 299792.458)
        ready = self.loop.now_s + elapsed
        self.wait[rid] = ready
        self.stats["transfers"] += 1
        self.stats["bytes"] += size
        self.records[rid] = [i, j, hit, size, float(elapsed), 0]

        def deliver():
            try:
                if busy():
                    self.stats["stale"] += 1
                    return
                for (gid, key), blk in zip(missing, new, strict=True):
                    if not pool.get_cached_block(key, [gid]):
                        pool._insert_block_hash(
                            self.make(key, gid), blk, ctrl.scheduler.hash_block_size
                        )
                        ctrl.ready_hashes[blk.block_id] = blk.block_hash
                ctrl.version += 1
                if prev is None:
                    assert len(keys) == hit
                    self.received[rid] = (store, r["parent"], keys)
                    self.partial_exports[rid] = hit
                    h = dict(session_id=sid, context_id=r["parent"], token_keys=keys)
                    self.stats["live_published"] += 1
                else:
                    self.p.byid[r["parent"]] = prev
                    store.contexts[sid, r["parent"]] = keys
                    store.tips[sid] = r["parent"]
                    h = store.history(sid, r["parent"])
                adopted = ctrl.inspect_prefix(h, input_tokens=r["prompt_tokens"])[
                    "effective_prefix_hit_tokens"
                ]
                assert adopted >= hit, (adopted, hit)
                self.records[rid][5] = adopted
                self.stats["published"] += 1
            finally:
                pool.free_blocks(existing + new)

        self.loop.schedule(ready, 0, "x19:publish", deliver)
        return float(elapsed)

    def run(self, i, j, r):
        if i < 0 or i == j:
            return
        src, dst = i // self.k, j // self.k
        if self.z == dst:
            self.stats["remote_possible"] += 1
        if not self.on:
            return
        if self.z == src:
            payload, unpin = self.export(i, r)
            if dst == src:
                delay = self.receive(i, j, r, payload) if payload else 0
            else:
                pipe = self.links[src, dst]
                pipe.send((r["request_id"], payload))
                assert pipe.poll(120)
                delay = pipe.recv()
            if payload is None:
                return
            if delay:
                self.loop.schedule(
                    self.loop.now_s + Time(delay), 0, "x19:release", unpin
                )
            else:
                unpin()
        elif self.z == dst:
            pipe = self.links[dst, src]
            assert pipe.poll(120)
            rid, payload = pipe.recv()
            assert rid == r["request_id"]
            pipe.send(self.receive(i, j, r, payload) if payload else 0)

    def finish(self, out):
        import gzip

        assert not self.wait and self.pins == 0 and not self.received
        with gzip.open(f"{self.tag}.{self.z}.migration.gz", "wt", compresslevel=1) as f:
            for rid, cell, tt, tp, e, end, actual in out:
                if rid not in self.records:
                    continue
                rec = self.records.pop(rid)
                if rid in self.partial_exports:
                    assert actual <= self.partial_exports[rid]
                    self.stats["live_used"] += bool(actual)
                if actual and rec[5]:
                    self.stats["used"] += 1
                    self.stats["adopted_tokens"] += min(actual, rec[2])
                f.write(json.dumps([rid, *rec, actual]) + "\n")
        assert not self.records
        Path(f"{self.tag}.{self.z}.anc").write_text(json.dumps(self.ancestors))
        Path(f"{self.tag}.{self.z}.xstats").write_text(
            json.dumps(dict(stats=self.stats, sizes=sizes))
        )
