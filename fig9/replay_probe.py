"""Only used in a disposable, single-case WSL copy. No simulated clock edits."""
from collections import Counter
from pathlib import Path
from time import perf_counter_ns, process_time_ns, thread_time_ns


class Spans:
    """Stream times to disk so long traces do not retain one tuple per RPC."""
    def __init__(self, path):
        from struct import Struct
        self.record = Struct("<QQI")
        self.file = open(path, "wb", buffering=65536)

    def append(self, span):
        self.file.write(self.record.pack(span[0], span[1], span[2] if len(span)==3 else 0))

    def close(self):
        self.file.close()


class Exclusive:
    def __init__(self, clock):
        self.clock = clock
        self.frames = [0]
        self.ns = Counter()
        self.calls = Counter()
        self.spans = []

    def timed(self, name, fn):
        def call(*args, **kwargs):
            self.frames.append(0)
            start = self.clock()
            try:
                return fn(*args, **kwargs)
            finally:
                end = self.clock()
                self.ns[name] += end - start - self.frames.pop()
                self.frames[-1] += end - start
                self.calls[name] += 1
                if name in ("single_rpc", "wait"):
                    self.spans.append((start, end))
        return call

    def wrap(self, obj, method, label=None):
        setattr(obj, method, self.timed(label or method, getattr(obj, method)))


class Replay(Exclusive):
    def __init__(self, sim):
        super().__init__(perf_counter_ns)
        self.sim = sim
        if Path("sharechat.json").exists():
            self.spans = Spans("fresh/main_wait.bin")
        driver = sim.request_driver
        driver.probe = self
        self.widths = Counter()
        self.wait = self.timed("wait", lambda f: f.result())
        self.single = self.timed("single_rpc", lambda f, args: f(*args))
        for name in ("advance", "_receive", "_complete", "_prefill"):
            self.wrap(driver, name)
        for name in ("_arrive", "_submit", "_select"):
            self.wrap(sim, name, "engine" + name)
        comm = sim.network.communication_policy
        for name in ("_refresh", "network_changed", "_settle", "_rebalance",
                     "_attempt", "_arrive", "submit_transfer"):
            self.wrap(comm, name, "comm_" + name.lstrip("_"))
        self.wrap(comm.trace, "append", "trace_pack")
        self.wrap(comm.allocator, "rates", "allocate")
        self.wrap(comm.isl, "publish", "publish")
        self.wrap(sim.host, "on_external_callback", "callbacks")
        self.wrap(sim.host.log, "append", "host_log")

    def run(self, fn, *args, **kwargs):
        proc, main = process_time_ns(), thread_time_ns()
        try:
            return self.timed("loop", fn)(*args, **kwargs)
        finally:
            self.proc = process_time_ns() - proc
            self.main = thread_time_ns() - main

    def report(self):
        from astermind.engine.policies.routing import route_from_tree
        if isinstance(self.spans, Spans):
            self.spans.close()
            self.spans = None
        examples = []
        for key,(tree, rows) in self.sim.selection_snapshots.tables.items():
            sample = []
            for cell, limit, route_key, distance in rows:
                if cell not in ("cell000", "cell001", "cell032", "cell064", "cell127"):
                    continue
                path = route_from_tree(tree, route_key[1])
                owners = []
                for node in path.nodes if path else ():
                    owner = self.sim.host.net.owner[node]
                    if not owners or owners[-1] != owner:
                        owners.append(owner)
                sample.append(dict(cell=cell, distance_km=distance, owner_path=owners))
            examples.append(dict(key=key, reachable=sum(k[1] in tree for _,_,k,_ in rows), sample=sample))
        return dict(ns=self.ns, calls=self.calls, process_cpu_ns=self.proc, main_cpu_ns=self.main,
                    comm_stats=self.sim.network.communication_policy.stats,
                    grants=self.widths, waits=self.spans, examples=examples)


def patch_scratch():
    import inspect
    from textwrap import indent
    if Path(".git").exists() or not Path("fresh_case.py").exists():
        raise RuntimeError("Only run via run_wsl.py --time-replay")
    driver = Path("astermind/engine/request_driver.py")
    sched = Path("astermind/engine/compute/upstream/src/serving/backend/vllm_scheduler_process.py")
    def replace(path, items):
        src = path.read_text()
        for old, new in items:
            assert src.count(old)==1, old
            src = src.replace(old, new)
        compile(src, str(path), "exec")
        path.write_text(src)

    replace(driver, [
        ("        split = len(commands) > 1", "        self.probe.widths[len(commands)] += 1\n        split = len(commands) > 1"),
        ("self._receive(key, future.result())", "self._receive(key, self.probe.wait(future))"),
        ("self._receive(key, self.sim.cells[key].cell_worker.advance_requests(*args))",
         "self._receive(key, self.probe.single(self.sim.cells[key].cell_worker.advance_requests, args))"),
    ])
    # Use worker CPU time for individual phases. Record real start/end times
    # for interval union with the main thread's blocking calls.
    setup = """from collections import Counter
from time import thread_time_ns, perf_counter_ns
""" + inspect.getsource(Exclusive) + """
_cpu = Exclusive(thread_time_ns)
_intervals = []
_cpu.wrap(request_runner, "_record_load", "load_kv")
_cpu.wrap(request_runner, "_admit", "admit")
_cpu.wrap(request_runner.steps, "native_step", "audit_step")
_cpu.wrap(request_runner.backend, "complete_step", "complete")
_cpu.wrap(type(control_plane), "plan_step", "plan")
_cpu.wrap(cell_compute.predictor, "estimate", "compute")
_cpu.wrap(cell_compute.network, "price", "local_comm")
_cpu.wrap(cell_compute.network, "runtime_plan", "local_plan")
from astermind.engine.compute.fast_mode import quote as _quote
_cpu.wrap(_quote.BatchCommunication, "__call__", "operator_quote")
_cpu.wrap(_quote, "plan_communication", "comm_planner")
_cpu.wrap(cell_compute.network.pricing, "quote_batch", "rank_quote")
_bound = cell_compute.network.bound
if _bound is not None:
    _cpu.wrap(_bound, "_evaluate", "bound_eval")
    _cpu.wrap(_bound._partial, "price", "partial_lookup")
_predict = _cpu.timed("predict_other", _predict)
_cpu.wrap(cell_compute, "predict", "batch_digest")
_cpu.wrap(request_runner, "advance", "local_loop")
"""
    line = "            result = request_runner.advance(*command[1:5])"
    if Path("sharechat.json").exists():
        # No per-batch hashing or startup marks on the long run. Time each
        # worker with the same exclusive stack, including native vLLM.
        setup = inspect.getsource(Spans) + setup.split('_predict = _cpu.timed')[0] + """
_intervals = Spans(f"fresh/active-{os.getpid()}.bin")
_cpu.wrap(request_runner, "advance", "local_loop")
_cpu.wrap(cell_compute, "predict", "predict_other")
_cpu.wrap(type(control_plane.scheduler), "schedule", "native_schedule")
_op_counts = Counter()
_op_time = Counter()
_original_planner = _quote.plan_communication
def _observe_plan(network, policy, operator, *args, **kwargs):
    start = thread_time_ns()
    plan = _original_planner(network, policy, operator, *args, **kwargs)
    key = operator.operation
    _op_time[key] += thread_time_ns() - start
    _op_counts[key] += 1
    return plan
_quote.plan_communication = _observe_plan
"""
        close = '        elif name == "close":\n'
        save = """if request_runner is not None:
    _intervals.close()
    _summary = dict(cpu=_cpu.ns, calls=_cpu.calls, bound=dict(_bound.stats) if _bound is not None else None,
                    planner_ns=_op_time, planner_counts=_op_counts)
    Path(f"fresh/worker-{os.getpid()}.json").write_text(json.dumps(dict(
        pid=os.getpid(), replay=_summary, counts=dict(advance=_cpu.calls["local_loop"]))))
"""
        replace(sched, [
            (line, indent(setup,"                ") + "            _begin = perf_counter_ns()\n" + line +
             '\n            _intervals.append((_begin, perf_counter_ns(), result["counts"]["batches"]))'),
            (close, close + indent(save,"            ")),
        ])
        return
    anchor = '                batch_widths=_batch_widths if request_runner else None,'
    replace(sched, [
        ('            _stamp("advance")', indent(setup, "                ") + '            _stamp("advance")'),
        (line, "            _begin = perf_counter_ns()\n" + line +
         '\n            _intervals.append((_begin, perf_counter_ns(), result["counts"]["batches"]))'),
        (anchor, "                replay=dict(cpu=_cpu.ns, calls=_cpu.calls, intervals=_intervals, bound=dict(_bound.stats) if _bound is not None else None),\n" + anchor),
    ])


if __name__ == "__main__":
    patch_scratch()
