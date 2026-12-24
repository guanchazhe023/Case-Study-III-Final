"""Sharded synchronized replay. GLM5.3, fixed PP2, 128 distinct orbital centers."""

import sys, os, time, struct, json, traceback, gc, signal, multiprocessing as mp

if os.environ.get("GX_RELEASE") is None:
    raise SystemExit("Use control.py run")
from n19profile import *
import zbase, heapq, gzip
from astermind.builder.config.requests import Request

from astermind.engine.cell_events import ARRIVAL
from time import perf_counter as clk

from collections import Counter

tag, key, window, workers, lim = sys.argv[1:6]
workers = int(workers)
lim = int(lim)
assert workers == 4
K = 128 // workers
F = struct.Struct("=dIIddd")
tick = clk()
day = True
assert (
    os.environ["M19_ENERGY"] in ("off", "limited", "standard")
    and os.environ["P3_PARTIAL_KV"] == "1"
)
workdir = Path(os.getenv("H19_SOURCE", "h19full")) / window
trace = read(workdir / "index.json")
assert trace["window_s"] == lim
if not os.getenv("H19_SOURCE"):
    assert lim == 86400
data = {"gateways": read(workdir / "gateways.json")}
start = begin = trace.get("begin", 0)


def stream():
    for k in range(trace["files"]):
        with (workdir / ("block%03d.jsonl" % k)).open() as f:
            for line in f:
                row = dict(zip(trace["keys"], json.loads(line)))
                assert (
                    begin <= row["arrival_time_s"] < begin + lim
                    and row["prompt_tokens"] + row["output_tokens"] <= 262144
                )
                yield row


rows = [next(stream())]
rows[0]["start"] = begin
orig_make = zbase.make
zbase.make = lambda rows, n: orig_make(rows, n, horizon=172800 - begin)
print(tag, key, window, "width", workers, flush=True)
import numpy as np
from settings import weights

account = os.environ["M19_ENERGY"] == "limited"
layout = "plane128" if account else "dawn-dusk"
positions = np.load(
    "hbm19/plane/positions.npy" if account else "n19-dawn-dusk.npy", mmap_mode="r"
)
assert (
    positions.shape == (128, 2881, 3)
    and len(set(tuple(p) for p in positions[:, 0])) == 128
)
w = weights(key, float(os.environ["GX_WEIGHT"]))
import multicopy as x19copy

assert os.environ["X19_MODE"] == "off" or (not account and key == "aware")
links = x19copy.channels(workers)

sim, sm = startup(rows, K)
import ctypes as ct, mmap

lib = ct.CDLL(str(Path(__file__).with_name("route.so")))
buf = mmap.mmap(-1, 8192)
finish_barrier = mp.get_context("fork").Barrier(workers)
ptr = ct.addressof(ct.c_ubyte.from_buffer(buf))
lib.configure.argtypes = [ct.c_void_p] + [ct.c_double] * 5 + [ct.c_int]
lib.configure.restype = None
lib.arrive.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
lib.donor.argtypes = [ct.c_void_p]
lib.screened.argtypes = [ct.c_void_p]


def worker(z):
    try:
        st = clk()
        report = [15]
        ids = range(z * K, z * K + K)
        names = [f"cell-{i:03d}" for i in range(K)]
        perm = dict(zip(names, ids))
        p = Profile(sim, rows, w, perm, data["gateways"], positions, account, kind=key)
        from gxbind import install

        install(sim, sm, p, names)
        kc = [0, 0, 0]
        partial = os.environ.get("P3_PARTIAL_KV", "0") == "1"
        bindings = {}
        probes = 0
        if partial:
            import partial19

            partial19.install([sim.cells[k] for k in names], p.byid, bindings)
        migration = x19copy.Copy(p, z, K, names, links, tag)
        trail = []
        placement = {}
        known = {}
        from lineage import snapshot
        from collections import Counter as Cnt

        reasons = Cnt()
        owned = []
        perm = {c: i for c, i in zip(names, ids)}
        selected = None
        sim._select = lambda r: sim._cell_configs[selected]
        seq = iter(stream())
        pending = next(seq)
        limits = {cell.max_model_len for cell in sim.cells.values()}
        assert len(limits) == 1
        context_limit = limits.pop()
        rejected = {}
        n = 0
        total_response = 0
        # Write only the completed, contiguous prefix of this worker's arrivals.
        # These side files never feed allocation or timing decisions.
        cursor = 0
        receipt = struct.Struct("<QQQQ")
        streamlog = open(f"{tag}.{z}.progress", "xb")

        def save_progress(a):
            nonlocal cursor
            while cursor < len(owned):
                q = owned[cursor]
                x = sim.state[q]
                if x["status"] != "completed":
                    break
                t = x["first_token_received_ns"]
                streamlog.write(
                    receipt.pack(
                        x["arrival_ns"],
                        t - x["arrival_ns"],
                        x["last_token_received_ns"] - t,
                        sim.requests[q].output_tokens,
                    )
                )
                cursor += 1
            streamlog.flush()
            until = sim.state[owned[cursor]]["arrival_ns"] if cursor < len(owned) else a
            snap = dict(
                before_ns=until,
                count=cursor,
                submitted=len(owned),
                completed=len(owned) - sim._remaining_requests,
                transfers=migration.stats["transfers"],
                bytes=migration.stats["bytes"],
            )
            name = Path(f"{tag}.{z}.tick")
            tmp = Path(str(name) + ".partial")
            tmp.write_text(json.dumps(snap))
            tmp.replace(name)

        def post(r):
            a = round((r["arrival_time_s"] - begin) * 1e9)
            sim.loop.schedule(
                Time.from_ns(a),
                ARRIVAL,
                "arrival:" + r["request_id"],
                lambda: arrival(r, a),
            )

        def arrival(r, a):
            nonlocal selected, n, total_response, probes
            n += 1
            total_response += r["output_tokens"]
            nextrow = next(seq, None)
            if nextrow is not None:
                post(nextrow)
            now = float(sim.loop.now_s)
            if r["prompt_tokens"] + r["output_tokens"] > context_limit:
                rejected[r["request_id"]] = [
                    r["arrival_time_s"],
                    r["prompt_tokens"],
                    r["output_tokens"],
                    context_limit,
                    "context_limit",
                ]
                if z == 0 and nextrow is None:
                    Path(tag + ".seal").write_text(str(clk()))
                return
            offers = bytearray()
            items = []
            parent = r["parent"]
            prior = placement.get(parent, -1)
            # Only rows already seen. Traversal stops at a missing link or namespace break.
            hist = {}
            link = r
            for depth in range(1, 6):
                anc = link["parent"]
                if not migration.on or not anc or anc not in known:
                    break
                prev = known[anc]
                if not (
                    prev["session_id"] == link["session_id"]
                    and prev["turn_index"] + 1 == link["turn_index"]
                    and prev["prompt_tokens"]
                    <= link["context_tokens_before_turn"]
                    <= link["prompt_tokens"]
                ):
                    break
                source = placement.get(anc, -1)
                if source // K == z:
                    hist.setdefault(source, []).append((depth, prev, link))
                link = prev
            known[r["request_id"]] = r
            migration.extra = {}
            for c in names:
                if account and not p.battery.ready(c, now):
                    offers.extend(F.pack(1.0, 0, 0, 0.0, 0.0, 0.0))
                    items.append((None, None))
                    continue
                cell = sim.cells[c]
                route = p.route(c, r["gateway_id"], now, r["input_bytes"])
                hit = local_prefix(cell, r, p.byid)
                donor = (
                    hit
                    if hit
                    and r["parent"]
                    and cell.history_store.tips.get(r["session_id"]) == r["parent"]
                    else 0
                )
                if partial and not hit and r["parent"]:
                    hit = partial19.available(cell, r, p.byid)
                    probes += int(hit > 0)
                reservation = max(1, r["prompt_tokens"] - hit)
                priority = p.battery.score(c, reservation) if w["energy"] else 0.0
                load = sim._case_study_load[c]
                if (
                    key == "aware"
                    and cell._inflight is not None
                    and any(
                        s.phase == "prefill"
                        for s in cell._inflight[0].schedule.requests
                    )
                ):
                    load += 64
                if prior == perm[c] and hit:
                    donor = hit
                if not donor and perm[c] in hist:
                    for depth, prev, child in hist[perm[c]]:
                        if depth == 1:
                            continue
                        result = snapshot(cell, prev, child, r, p.byid)
                        if result:
                            tokens, ancestor, depth_live = result
                            if len(tokens) > donor:
                                donor = len(tokens)
                                migration.extra[perm[c]] = (
                                    tokens,
                                    ancestor,
                                    depth,
                                    depth_live,
                                )
                offers.extend(
                    F.pack(route["delay"], load, hit, 1.0, priority, float(donor))
                )
                items.append((reservation, route))
            base = 128 + z * K * F.size
            buf[base : base + len(offers)] = offers
            if now >= report[0]:
                save_progress(a)
                struct.pack_into(
                    "=QQ",
                    buf,
                    5376 + 16 * z,
                    len(owned) - sim._remaining_requests,
                    sm.counts["batches"],
                )
            sync_t = clk()
            j = lib.arrive(ptr, workers, r["prompt_tokens"])
            gxm.sync += clk() - sync_t
            if j == -1:
                rejected[r["request_id"]] = [
                    r["arrival_time_s"],
                    r["prompt_tokens"],
                    r["output_tokens"],
                    context_limit,
                    "no_energy_candidate",
                ]
                if z == 0 and nextrow is None:
                    Path(tag + ".seal").write_text(str(clk()))
                return
            if j < 0:
                raise RuntimeError(("placement failure", j, now))
            if z == 0 and now >= report[0]:
                nums = [
                    struct.unpack_from("=QQ", buf, 5376 + i * 16)
                    for i in range(workers)
                ]
                print(
                    round(now, 3),
                    n,
                    total_response,
                    round(clk() - st, 4),
                    sum(x[0] for x in nums),
                    sum(x[1] for x in nums),
                    len(rejected),
                    flush=True,
                )
            if now >= report[0]:
                report[0] += 60 if day else 15
            if z == 0 and nextrow is None:
                Path(tag + ".seal").write_text(str(clk()))
            origin = lib.donor(ptr)
            assert origin != -2
            placement[r["request_id"]] = j
            migration.run(origin, j, r)
            if j // K == z:
                selected = names[j % K]
                reservation, route = items[j % K]
                i = r["request_id"]
                req = Request(
                    id=i,
                    arrival_ns=a,
                    user_device="gateway",
                    input_tokens=r["prompt_tokens"],
                    output_tokens=r["output_tokens"],
                    input_bytes=r["input_bytes"],
                    output_bytes_per_token=4,
                    session_id=r["session_id"],
                    context_id=i,
                    parent_context_id=r["parent"],
                )
                p.byid[i] = r
                sim.requests[i] = req
                sim.state[i] = dict(
                    status="pending",
                    arrival_ns=a,
                    received_tokens=0,
                    first_token_received_ns=None,
                    last_token_received_ns=None,
                )
                sim._received_chunks[i] = set()
                sim._remaining_requests += 1
                if account:
                    p.battery.accept(selected, i, reservation, now, route)
                owned.append(req.id)
                sim._arrive(req)
            else:
                sim._admission_fence.selected += 1

        sim._remaining_requests = 0
        post(pending)
        sim.positions = {}
        assert not sim.topology.orbit_grid
        import gxm

        mon = gxm.monitor(tag, z, sim, sm, perm)
        sim.host.run()
        mon()
        assert sim._remaining_requests == 0
        save_progress(lim * 1000000000)
        streamlog.close()
        if z == 0:
            Path(tag + ".rejected.json").write_text(json.dumps(rejected))
        if day:
            assert n == trace["n"] and total_response == trace["output"]
        out = []
        assert sum(sm.hit_tokens.values()) == sum(
            getattr(sim.cells[c].backend.plan_step.__self__, "_gx_hit", 0)
            for c in names
        )
        lost = p.battery.failures if account else {}
        for i in owned:
            if i in lost:
                assert sim.state[i]["status"] == "failed"
                continue
            x = sim.state[i]
            assert (
                x["status"] == "completed"
                and x["received_tokens"] == sim.requests[i].output_tokens
            )
            f = x["first_token_received_ns"]
            last = x["last_token_received_ns"]
            nt = x["received_tokens"]
            out.append(
                [
                    i,
                    "cell-%03d" % perm[x["cell"]],
                    f - x["arrival_ns"],
                    0 if nt < 2 else (last - f) / (nt - 1),
                    x["completed_ns"] - x["arrival_ns"],
                    x["completed_ns"],
                    sm.hit_tokens.get(i, 0),
                ]
            )
        migration.finish(out)
        Path(f"{tag}.{z}.trail").write_text(json.dumps(trail))
        if partial:
            results = {q[0]: q[6] for q in out}
            actual = [
                (i, cap, results[i]) for i, cap in bindings.items() if i not in lost
            ]
            assert all(0 <= x <= cap for i, cap, x in actual)
            Path(f"{tag}.{z}.kv").write_text(
                json.dumps(
                    [probes, actual]
                    if not day
                    else [probes, len(actual), sum(x for _, _, x in actual)]
                )
            )

        # Power can fail after the last successful return, during queue drain.
        stamp = max(
            lim,
            max(lost.values(), default=0.0),
            max((x[5] * 1e-9 for x in out), default=0.0),
        )
        if account:
            stamp = max(stamp, max(a.time - begin for a in p.battery.pairs.values()))
        stamp += 1e-5
        struct.pack_into("=d", buf, 6400 + 8 * z, stamp)
        finish_barrier.wait(timeout=86400)
        stamp = max(
            struct.unpack_from("=d", buf, 6400 + 8 * j)[0] for j in range(workers)
        )
        audit = p.battery.result(stamp) if account else {}
        if account:
            assert audit["batches"] == sm.counts["batches"] + audit["aborted"]
            Path(f"{tag}.{z}.power").write_text(json.dumps(audit))
        Path(f"{tag}.{z}.reuse").write_text(json.dumps(kc))
        with gzip.open(f"{tag}.{z}.jsonl.gz", "wt", compresslevel=1) as sink:
            for row in out:
                sink.write(json.dumps(row, separators=(",", ":")) + "\n")
        good = sum(a[2] <= 2e9 and a[3] <= 2e8 for a in out)
        Path(f"{tag}.{z}.part").write_text(
            json.dumps(
                dict(
                    rejects=len(rejected),
                    n=n,
                    through_output=total_response,
                    good=good,
                    last=stamp,
                    completed=len(out),
                    hit_tokens=sum(a[6] for a in out),
                    failed=len(lost),
                    soc=audit.get("min_soc"),
                    accepted=len(owned),
                    steps=sm.counts["batches"],
                    wall=clk() - st,
                    cpu=time.process_time(),
                    preview=audit.get("previews", 0),
                    dynamic_j=audit.get("dynamic_j", 0),
                )
            )
        )

    except BaseException:
        traceback.print_exc()
        os._exit(1)


def run():
    global stamp
    lib.configure(ptr, *w.values(), 0.0 if account else -1.0, int(key == "rr"))
    ctx = mp.get_context("fork")
    ps = []
    pipes = []
    try:
        gc.collect()
        gc.freeze()
        stamp = t = clk()
        for z in range(workers):
            pr = ctx.Process(target=worker, args=(z,))
            pr.start()
            ps.append(pr)
        print("forked", len(ps), clk() - t, flush=True)
        st = clk()
        from multiprocessing.connection import wait

        live = {proc.sentinel: proc for proc in ps}
        while live:
            for fd in wait(list(live)):
                proc = live.pop(fd)
                proc.join()
                assert proc.exitcode == 0, proc.exitcode
        end = clk()
        seal = float(Path(tag + ".seal").read_text())
        filt = lib.screened(ptr)
        parts = [read(f"{tag}.{i}.part") for i in range(workers)]
        n = parts[0]["n"]
        total = parts[0]["through_output"]
        assert all(q["n"] == n and q["through_output"] == total for q in parts)
        rejected = read(tag + ".rejected.json")
        assert all(q["rejects"] == len(rejected) for q in parts)
        failed = sum(q["failed"] for q in parts)
        eligible = n - len(rejected) - failed
        if not account:
            assert not rejected and not filt and not failed and w["energy"] == 0
        assert sum(q["accepted"] for q in parts) == n - len(rejected)
        assert sum(q["completed"] for q in parts) == eligible
        scored = n
        good = sum(q["good"] for q in parts)
        audit = dict(
            energy=os.environ["M19_ENERGY"],
            policy=key,
            window=window,
            start=start,
            rejected=len(rejected),
            completed=eligible,
            scored=scored,
            attainment=good / scored if scored else None,
            partial=os.environ.get("P3_PARTIAL_KV", "0"),
            n=n,
            soc=None if not account else min(q["soc"] for q in parts),
            out=total,
            last=max(q["last"] for q in parts),
            weights=w,
            workers=workers,
            setup=st - tick,
            through=seal - st,
            drain=end - seal,
            online=end - st,
            host=end - tick,
            good=good,
            filtered=filt,
            **{k: sum(q[k] for q in parts) for k in ("cpu", "dynamic_j", "steps")},
        )
        calls = [read(f"{tag}.{z}.reuse") for z in range(workers)]
        audit.update(
            kv_calls=sum(c[0] for c in calls),
            kv_reuse=sum(c[1] for c in calls),
            input_sha=trace["sha"],
            excluded=trace["excluded"],
            window_s=lim,
            fast=os.getenv("H19_FAST"),
            step_opt=os.getenv("H19_STEP"),
            template=template,
            wall_incl_setup=end - process_start,
        )
        audit.update(policy_variant="bounded_ancestry", max_depth=5)
        audit.update(migration=os.environ["X19_MODE"], bandwidth_gbps=400)
        audit.update(
            layout=layout,
            positions=128,
            energy_previews=sum(q["preview"] for q in parts),
            failed=failed,
            link_j=0,
        )
        audit.update(
            model="glm-5.3",
            calibration="shared-core-tiles-v1",
            kv_format="fp8_ds_mla",
            block=64,
            build=os.environ["GX_RELEASE"],
        )
        print(audit, flush=True)
        Path(tag + ".summary").write_text(json.dumps(audit))
    finally:
        for proc in ps:
            if proc.is_alive():
                proc.terminate()
        for proc in ps:
            proc.join()
        for c in pipes:
            c.close()
        gc.unfreeze()


with sim:
    memo = Counter()

    assert all(
        type(c._fast_pair[0]._connection).__name__ == "_LocalLane"
        for c in sim.cells.values()
    )
    print("template ready", clk() - tick, flush=True)
    process_start = tick
    template = clk() - tick
    prefix = tag

    print("setup", clk() - tick, flush=True)
    run()
