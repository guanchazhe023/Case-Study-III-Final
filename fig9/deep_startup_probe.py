"""Add phase markers only to the WSL scratch copy after wsl_release.py."""
from pathlib import Path

assert not Path(".git").exists() and Path("fresh_case.py").exists()
engine=Path("astermind/engine")
backend=engine/"compute/upstream/src/serving/backend"
sdk=backend/"vllm_scheduler_process.py"
server=backend/"case_fork.py"
sim=engine/"simulation.py"
Path("initclock.py").write_text('''import json,os,threading,time,sys
def mark(stage, detail=None):
    row=[time.perf_counter_ns(),os.getpid(),threading.get_native_id(),stage,detail,time.thread_time_ns()]
    with open("fresh/init-%s.jsonl"%row[1],"a") as out:
        out.write(json.dumps(row)+"\\n")
def timed(fn):
    def run(*args,**kw):
        c=sys._getframe(1)
        caller=[c.f_code.co_name,c.f_lineno,c.f_back.f_code.co_name]
        mark(fn.__name__+".begin",caller)
        result=fn(*args,**kw)
        mark(fn.__name__+".end",result[0] if fn.__name__=="_package_python_manifest" else None)
        return result
    return run
''')

def edit(file, edits):
    src=file.read_text()
    for anchor, change in edits:
        if src.count("\n"+anchor)!=1:
            raise ValueError((file,anchor,src.count(anchor)))
        indent=anchor[:len(anchor)-len(anchor.lstrip())]
        src=src.replace("\n"+anchor,"\n"+indent+change+"\n"+anchor)
    compile(src,str(file),"exec")
    file.write_text(src)

def tags(pairs):
    return [(line, '__import__("initclock").mark('+repr(label)+')') for line,label in pairs]

edit(sim,[
    ('            self._model_inspection = start(self.root,', '__import__("initclock").mark("launch")'),
    ('            self.cells = initialize_cells(','__import__("initclock").mark("pool")'),
    ('        report("ready")', '__import__("initclock").mark("pool.end")'),
    ('        from astermind.engine.compute.runtime import MidlayerCellConfig','__import__("initclock").mark("cell",cell.id)'),
    ('            validate_cell_deployment(cell, created.execution, executor.placements.values())','__import__("initclock").mark("validation")'),
    ('        return created\n','__import__("initclock").mark("cell.end",cell.id)'),
])
edit(engine/"compute/runtime.py",tags([
    ('    hardware_path = config.root / config.hardware_file', 'hw'),
    ('    if hardware.hardware_id != config.hardware_id:', 'hw.done'),
    ('    deployment = build_plan(', 'plan'),
    ('    execution = ServingExecutionContext(', 'execution'),
    ('            backends[pool] = create_scheduler(', 'create.backend'),
]))
edit(engine/"compute/factory.py",tags([
    ('    budgets, percentage, layers, layout, k3 = vllm030_byte_budget(config, model, hardware)','budget'),
    ('    if requested is None:\n        if not k3:', 'budget.done'),
    ('        control = VLLM030SchedulerProcess(\n            replace(settings, enable_prefix_caching=False), session_storage=True, **options,','scheduler.parent'),
]))
edit(server,tags([
    ('    from multiprocessing.connection import Connection','server'),
    ('            sdk.begin_case_release(source)','sdk'),
    ('            baseline = sdk._install_cpu_device_guard()','guard'),
    ('            import vllm.config','config'),
    ('            import vllm.v1.core.sched.scheduler','scheduler'),
    ('            import src.serving.kv_cache.vllm_allocation','astermind'),
    ('            sdk._verify_no_accelerator_access(baseline)','verify'),
    ('            pid = os.fork()\n            if pid == 0:', 'inspect'),
    ('            gc.collect()', 'freeze'),
    ('            children = set()', 'preloaded'),
    ('                read_end, write_end = os.pipe()', 'fork'),
    ('                os.close(handle)', 'fork.end'),
    ('                        sdk._vllm030_pipe_worker(handle, str(root/"ready"))','child'),
    ('        with self.lock:\n            self.pipe.send((env[','queue'),
    ('            self.pipe.send((env[','lock'),
]))
edit(sdk,[
    ('def vllm030_source_identity(', '@__import__("initclock").timed'),
    ('def _package_python_manifest(', '@__import__("initclock").timed'),
    ('            parent.send(startup)', '__import__("initclock").mark("send",process.pid)'),
]+tags([
    ('        startup_model = hashlib.sha256(config_file.read_bytes()).hexdigest()', 'process'),
    ('            self._startup_request = startup_request','received'),
    ('        native.cache_config.num_gpu_blocks = scheduler_cache.num_blocks\n        scheduler_block_size =','allocated'),
    ('        backend = VLLMBackend.from_vllm030_scheduler(\n            effective, requested, scheduler, source_root=source_root,','backend.bridge'),
    ('        control = backend._control_plane\n        control.runtime_info.update(\n            source_identity=identity','backend.return'),
    ('            info = control.runtime_info\n            control.close()', 'control.close'),
    ('        connection.send(("ready", effective, control.runtime_info))\n        _serve_scheduler_commands(connection, control, baseline)\n    except EOFError:', 'worker.ready'),
]))

