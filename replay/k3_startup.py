"""Prepare Final Cell runtimes before the first simulation event."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
from time import perf_counter


@contextmanager
def share_modelinfos(output, shared=False):
    """Share vLLM's source-keyed model metadata while keeping worker caches private."""
    variable = "ORBITServe_VLLM030_PYTHON"
    executable = os.environ.get(variable)
    if not executable:
        raise ValueError(f"set {variable} to the vLLM CPU worker Python")
    metadata = Path(output) / "vllm-modelinfos"
    metadata.mkdir()
    launcher = Path(output) / "vllm-worker"
    worker = str(Path(__file__).with_name("k3_shared_scheduler.py"))
    launcher.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "cache = os.environ.get('VLLM_CACHE_ROOT')\n"
        "if cache and len(sys.argv) > 2 and sys.argv[1] == '-c' and '_vllm030_pipe_worker' in sys.argv[2]:\n"
        "    root = Path(cache)\n"
        "    root.mkdir(parents=True, exist_ok=True)\n"
        f"    (root / 'modelinfos').symlink_to({str(metadata)!r}, target_is_directory=True)\n"
        + (f"    os.execv({executable!r}, [{executable!r}, {worker!r}, *sys.argv[3:]])\n" if shared else "")
        + f"os.execv({executable!r}, [{executable!r}, *sys.argv[1:]])\n",
        encoding="utf-8",
    )
    launcher.chmod(0o700)
    os.environ[variable] = str(launcher)
    try:
        yield
    finally:
        os.environ[variable] = executable


def warm_cells(output, identities, build, *, workers, shared=False):
    """Warm the metadata once, then construct Cells independently."""
    identities = tuple(sorted(identities))
    if not identities or workers < 1:
        raise ValueError("prewarm requires a nonempty deployment and positive concurrency")
    ready = {}
    started = perf_counter()
    local = shared and os.environ.get("ORBITServe_K3_LOCAL_SCHEDULER") == "1"
    if local:
        from k3_scheduler_local import local_cpu_scheduler

        preparation = local_cpu_scheduler()
    else:
        preparation = share_modelinfos(output, shared)
    with preparation:
        try:
            ready[identities[0]] = build(identities[0])
            if shared:
                owner = ready[identities[0]][0].backend._control_plane
                for identity in identities[1:]:
                    ready[identity] = build(identity, owner)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {identity: pool.submit(build, identity) for identity in identities[1:]}
                for identity, future in futures.items():
                    if not future.cancelled() and future.exception() is None:
                        ready[identity] = future.result()
                for future in futures.values():
                    future.result()
        except BaseException:
            for cell, _, _, _ in reversed(tuple(ready.values())):
                cell.close()
            raise
    return ready, dict(cell_count=len(ready), workers=1 if shared else workers,
                       shared_scheduler_process=shared and not local,
                       scheduler_host="replay_process" if local else "worker_process",
                       wall_s=perf_counter()-started)



def make_serving_cell(upstream, reuse, cell_id, timeline, quote_registry, on_complete,
                      *, on_output=None, owner=None, scheduler_options=None, pp_link=None):
    from astermind.engine.compute.runtime import create_midlayer_runtime
    from astermind.engine.compute.serving import ServingScheduler
    from k3_cell import fast_cell
    from k3_shared_scheduler import SharedControl
    from src.serving.backend.vllm import VLLMBackend

    config, host, network, executor = fast_cell(upstream, reuse, cell_id, timeline, quote_registry,
                                                 pp_link=pp_link)
    if scheduler_options:
        config = replace(config, **scheduler_options)
    cell = None
    try:
        if owner is None:
            cell = ServingScheduler.create(cell_id, host.timeline, config, on_complete,
                                           on_output=on_output, batch_executor=executor)
        else:
            _, execution, storage_enabled = create_midlayer_runtime(config, with_scheduler=False)
            backend = VLLMBackend(owner.backend_config, SharedControl(owner, cell_id))
            try:
                cell = ServingScheduler(cell_id, host.timeline, backend, execution, on_complete,
                                        max_model_len=config.max_model_len, on_output=on_output,
                                        batch_executor=executor, storage_enabled=storage_enabled,
                                        compact_session_storage=storage_enabled)
            except BaseException:
                backend.close()
                raise
        executor.configure(cell.execution, config)
        return cell, host, network, executor
    except BaseException:
        if cell is not None:
            cell.close()
        network.close()
        raise
