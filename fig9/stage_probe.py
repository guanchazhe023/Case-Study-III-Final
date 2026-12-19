"""Low-overhead stage probes for the disposable WSL replay copy only."""
import json
import os
import time
from collections import Counter
from pathlib import Path

clock = time.perf_counter_ns
cpu = time.thread_time_ns
marks = {}
def mark(key):
    marks[key] = clock()


class Sections:
    """Synchronous nested timings. Exclude children from each parent's total."""
    def __init__(self, timer):
        self.timer = timer
        self.times = Counter()
        self.calls = Counter()
        self.inner = 0

    def wrap(self, obj, name, label):
        original = getattr(obj, name)
        timer = self.timer
        def timed(*args, **kwargs):
            outer = self.inner
            self.inner = 0
            begin = timer()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = timer() - begin
                self.times[label] += elapsed - self.inner
                self.calls[label] += 1
                self.inner = outer + elapsed
        setattr(obj, name, timed)


def worker_init(runner):
    global wr, intervals, worker_id
    worker_id = runner.cell_id
    wr = Sections(cpu)
    intervals = []
    if os.environ["FIG9_STAGE_PROBE"] != "detail":
        return
    control = runner.backend.control
    sched = control.scheduler
    compute = runner.backend.compute
    for obj, names in [
        (runner, {"_admit":"admit", "_dispatch":"dispatch", "_complete_step":"commit",
                  "_record_load":"snapshot", "_step":"step_stats", "audit_device":"device_audit"}),
        (control, {"plan_step":"plan_adapter", "complete_step":"update_adapter"}),
        (sched, {"schedule":"vllm_schedule", "update_from_output":"vllm_update"}),
        (sched.kv_cache_manager, {"allocate_slots":"kv_allocate", "free":"kv_free",
                                  "get_computed_blocks":"kv_lookup"}),
        (compute, {"predict":"batch_inputs"}),
        (compute.predictor, {"estimate":"formula_other", "layer_formula":"attention",
                             "_ffn_price":"ffn"}),
        (compute.network, {"price":"comm_price"}),
        (runner.batch_executor, {"start_batch":"batch_timing"}),
    ]:
        for attr, label in names.items():
            wr.wrap(obj, attr, label)


def run_interval(runner, args):
    begin, used = clock(), cpu()
    result = runner.advance(*args)
    intervals.append((begin, clock(), cpu()-used, result["counts"]["batches"]))
    return result


def save_worker():
    if "worker_id" in globals():
        data = dict(cell=worker_id, marks=marks, intervals=intervals, cpu_ns=wr.times, calls=wr.calls)
        Path("profile-"+worker_id+".json").write_text(json.dumps(data))


def install_main(sim):
    from astermind.engine import request_driver as rd
    from astermind.engine.compute.serving import ServingScheduler
    host = Sections(clock)
    for obj, names in [
        (rd, {"select_request_paths":"paths"}),
        (ServingScheduler, {"bind_cell_compute":"bind", "report":"cell_report"}),
        (rd.RequestDriver, {"advance":"grants", "_receive":"unpack", "_prefill":"prefill",
                            "_complete":"completion"}),
        (sim, {"_arrive":"replay_admit", "_select":"select", "_submit":"transport_submit"}),
        (sim.host, {"run":"event_loop", "on_external_callback":"callbacks"}),
    ]:
        for attr, label in names.items():
            host.wrap(obj, attr, label)
    return host


def instrument_copy():
    if Path(".git").exists() or not Path("profile_case.py").exists():
        raise RuntimeError("use a disposable replay copy")
    path = Path("astermind/engine/compute/upstream/src/serving/backend/vllm_scheduler_process.py")
    src = path.read_text()
    def edit(anchor, replacement):
        nonlocal src
        if src.count(anchor) != 1:
            raise RuntimeError(anchor)
        src = src.replace(anchor, replacement)
    def before(anchor, label):
        space = anchor[:len(anchor)-len(anchor.lstrip())]
        edit(anchor, space+'stage_probe.mark("'+label+'")\n'+anchor)
    anchor = '        identity = vllm030_source_identity(source_root)'
    edit(anchor, '        import stage_probe\n        stage_probe.mark("entry")\n'+anchor)
    before('        baseline = _install_cpu_device_guard()', 'torch_guard')
    before('        from src.serving.kv_cache.vllm_allocation import allocate_vllm030_model_cache, vllm030_worker_cache_specs', 'imports')
    before('        model = load_model_config(requested.model)', 'model_inputs')
    if '            seed_private_cache(info_path)' in src:
        edit('            seed_private_cache(info_path)',
             '            stage_probe.mark("seeded" if seed_private_cache(info_path) else "miss")')
    before('        target_model = ModelConfig(', 'model_config')
    before('        target_parallel = ParallelConfig(tensor_parallel_size=requested.tensor_parallel_size,', 'parallel')
    before('        native = VllmConfig(', 'vllm_config')
    before('            from astermind.engine.compute.hybrid_session import start_hybrid_k3_session', 'hybrid_init')
    before('            connection.send(("ready", effective, control.runtime_info))', 'ready')
    edit('            result = request_runner.advance(*command[1:5])',
         '                import stage_probe\n                stage_probe.worker_init(request_runner)\n'
         '            result = stage_probe.run_interval(request_runner, command[1:5])')
    anchor = '        elif name == "close":\n            if len(command) != 1:'
    edit(anchor, '        elif name == "close":\n            if request_runner is not None:\n'
         '                stage_probe.save_worker()\n            if len(command) != 1:')
    compile(src, str(path), "exec")
    path.write_text(src)


if __name__ == "__main__":
    instrument_copy()

