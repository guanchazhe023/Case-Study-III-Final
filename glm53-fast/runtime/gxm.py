import sys, signal, time, json, collections, os

sync = 0


def monitor(tag, z, sim, sm, perm):
    global sync
    sync = 0
    cpu = time.process_time()
    start = time.perf_counter()
    cnt = collections.Counter()
    trace = collections.Counter()

    def sample(s, f):
        parts = []
        while f:
            code = f.f_code
            filename = code.co_filename
            parts.append(filename.split("/")[-1] + "." + code.co_name)
            f = f.f_back
            if code.co_name == "worker":
                break
        cnt[parts[0]] += 1
        trace[" ".join(parts[:18])] += 1

    digests = {}
    if os.getenv("GXCHECK") == "1":
        import hashlib
        from astermind.engine.clock import Time

        for name in perm:
            c = sim.cells[name]
            e = sim.executors[name]
            d = digests[name] = hashlib.sha256()

            def record(t, end, ids, b, comm, _d=d):
                _d.update(
                    repr(
                        (
                            t.ticks,
                            end.ticks,
                            tuple(ids),
                            tuple(
                                (r.phase, r.query, r.history, r.logits) for r in b.rows
                            ),
                            b.stage_compute_s,
                            comm,
                        )
                    ).encode()
                )

            def check(b, _price=e._price, _rec=record, _c=c):
                r = _price(b)
                t = sim.loop.now_s
                if _c._inflight:
                    _rec(
                        t,
                        t + Time(sum(b.stage_compute_s) + r[0]),
                        [u.request_id for u in _c._inflight[0].schedule.requests],
                        b,
                        r[0],
                    )
                return r

            e._price = check
            c._gxrecord = record
    if os.getenv("GXOPT") != "base":
        from gxturbo import activate

        fast = activate(sim, sm, perm)
    else:
        fast = {}
    on = os.environ.get("GXPROFILE", "0") == "1"
    if on:
        signal.signal(signal.SIGPROF, sample)
        signal.setitimer(signal.ITIMER_PROF, 0.002, 0.002)

    def finish():
        if on:
            signal.setitimer(signal.ITIMER_PROF, 0)
        data = dict(
            cpu=time.process_time() - cpu,
            wall=time.perf_counter() - start,
            sync=sync,
            cnt=cnt,
            trace=trace,
            steps=sm.counts["batches"],
            fast=fast,
        )
        data["check"] = {name: d.hexdigest() for name, d in digests.items()}
        open(f"{tag}.{z}.meter", "w").write(json.dumps(data))

    return finish
