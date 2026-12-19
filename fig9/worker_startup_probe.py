"""Mark cold worker startup in a disposable archive for the fresh Qwen3 case."""
from pathlib import Path

path = Path("astermind/engine/compute/upstream/src/serving/backend/vllm_scheduler_process.py")
if Path(".git").exists() or not Path("fresh_case.py").exists() or not Path("wsl_release.py").exists():
    raise SystemExit("Use run_wsl.py --fresh request --time-startup")
src = path.read_text()

def before(anchor, text):
    global src
    if src.count(anchor) != 1:
        raise ValueError(anchor)
    indent = anchor[:len(anchor)-len(anchor.lstrip())]
    src = src.replace(anchor, "".join(indent+line+"\n" for line in text.splitlines())+anchor)

before("        identity = vllm030_source_identity(source_root)", """import time as _clock
global _marks, _stamp
_marks = []
def _stamp(label):
    _marks.append((label, _clock.perf_counter_ns()))
_stamp("identity")""")
for anchor,label in [
    ("        baseline = _install_cpu_device_guard()", "torch_guard"),
    ("        from src.serving.kv_cache.vllm_allocation import allocate_vllm030_model_cache, vllm030_worker_cache_specs","imports"),
    ("        model = load_model_config(requested.model)","model_input"),
    ("        target_model = ModelConfig(", "model_config"),
    ("        target_parallel = ParallelConfig(tensor_parallel_size=requested.tensor_parallel_size,", "parallel"),
    ("        native = VllmConfig(", "vllm_config"),
    ("        workers, scheduler_cache = allocate_vllm030_model_cache(", "kv"),
    ("        scheduler = scheduler_class(native, scheduler_cache, StructuredOutputManager(native),", "scheduler_first"),
    ("        all_worker_specs = vllm030_worker_cache_specs(native, model)", "backend"),
    ("                scheduler = Scheduler(native, scheduler_cache, StructuredOutputManager(native),\n                                      block_size=scheduler_block_size)", "scheduler_session"),
    ("                control = StorageControlPlane.from_native_030(", "storage"),
    ("\n        connection.send((\"ready\", effective, control.runtime_info))\n        _serve_scheduler_commands(connection, control, baseline)", "ready"),
    ("            cell_compute = {\"fast\": CellCompute, \"detail\": DetailCompute}[mode](config, control_plane, paths)", "bind"),
    ("                request_runner = RequestWorker(control_plane, cell_compute, command[5], audit_device)", "request_runner"),
    ("            result = request_runner.advance(*command[1:5])", "advance"),
]:
    if label == "ready":
        assert src.count(anchor)==1
        src=src.replace(anchor,'\n        _stamp("ready")'+anchor)
        clone = '            control.runtime_info["worker_pid"] = os.getpid()'
        if clone in src:
            src = src.replace(clone, clone + '\n            globals()["_stamp"]("ready")')
    else:
        before(anchor, f'_stamp("{label}")')
before("                request_runner = RequestWorker(control_plane, cell_compute, command[5], audit_device)",
       """import hashlib as _hash
_digest = _hash.sha256()
_batch_widths = {}
_predict = cell_compute.predict
def _checked_predict(step):
    estimate = _predict(step)
    rows = [(r.request_id, r.phase, r.scheduled_tokens, r.computed_tokens)
            for r in step.schedule.requests]
    _batch_widths[len(rows)] = _batch_widths.get(len(rows), 0) + 1
    _digest.update(json.dumps((step.schedule.step_id, rows, estimate.stage_compute_s,
                               estimate.communication_s), allow_nan=False).encode() + b"\\n")
    return estimate
cell_compute.predict = _checked_predict""")
anchor = '        elif name == "close":\n'
assert src.count(anchor)==1
src=src.replace(anchor,anchor+'''            _stamp("close")
            from collections import Counter as _Counter
            _times = dict(_marks)
            _durations = {}
            for (_label, _at), (_next, _end) in zip(_marks, _marks[1:]):
                if _label == "ready":
                    break
                _durations[_label] = (_end-_at)*1e-9
            Path(f"fresh/worker-{os.getpid()}.json").write_text(json.dumps(dict(
                pid=os.getpid(), batches_sha256=_digest.hexdigest() if request_runner else None,
                batch_widths=_batch_widths if request_runner else None,
                counts=_Counter(label for label, _ in _marks),
                start_ns=_times["identity"], ready_ns=_times["ready"], startup_s=_durations,
                active_s=(_times["close"]-_times["ready"])*1e-9),indent=2))
''')
import os
if os.getenv("FIG9_TIME_SELECTION")=="1":
    before("                def _checked_predict(step):", """_examples = {}
_estimate = cell_compute.predictor.estimate
def _observed(rows, **kwargs):
    result = _estimate(rows, **kwargs)
    if not kwargs.get("runtime_detail"):
        batch = result[0] if kwargs.get("with_detail") else result
        _observed.last = batch
    return result
cell_compute.predictor.estimate = _observed""")
    before("                    return estimate\n                cell_compute.predict = _checked_predict", """key = ",".join(r[1] for r in rows)
if key not in _examples:
    batch = _observed.last
    hw = cell_compute.predictor.hardware
    _examples[key] = dict(step=step.schedule.step_id,rows=rows,replica_tokens=batch.replica_tokens,
        logits=batch.replica_logits,components=batch.stage_components,compute_s=estimate.stage_compute_s,
        communication_s=estimate.communication_s,live=estimate.runtime is not None,
        hardware=__import__("dataclasses").asdict(hw),layers=len(cell_compute.predictor.layers),
        unique_kinds=cell_compute.predictor.unique_kinds)""")
    before("                batch_widths=_batch_widths if request_runner else None,", "examples=_examples if request_runner else None,")
compile(src,str(path),"exec")
path.write_text(src)

