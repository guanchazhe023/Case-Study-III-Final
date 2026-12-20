"""Opt-in Linux CPU dependency sharing, restricted to one simulation."""
from pathlib import Path
from dataclasses import replace
from multiprocessing import get_context, reduction
import os
import select
import signal
import subprocess
import threading


class Child:
    """A private exit pipe signals death; only the original parent may kill."""
    def __init__(self, pid, fd, server):
        self.pid = pid
        self.fd = fd
        self.server = server
        self.event = select.poll()
        self.event.register(self.fd, select.POLLIN)

    def _ended(self, ms):
        if self.fd is None:
            return True
        if not self.event.poll(ms):
            return False
        os.close(self.fd)
        self.fd = None
        return True

    def poll(self):
        return 0 if self._ended(0) else None

    def wait(self, timeout):
        if not self._ended(int(timeout*1000)):
            raise subprocess.TimeoutExpired("Cell", timeout)
        return 0

    def terminate(self):
        if self.fd is not None:
            with self.server.lock:
                self.server.pipe.send(self.pid)
                self.server.pipe.recv()


class Server:
    def __init__(self, source, python, root, arch, env, hardware_files=()):
        if not hasattr(os, "fork") or not Path("/proc/self/task").exists():
            raise RuntimeError("CPU import sharing requires Linux")
        self.lock = threading.Lock()
        self.pipe, remote = get_context("spawn").Pipe()
        try:
            self.process = subprocess.Popen(
                [str(python), "-m", __name__, str(remote.fileno()), str(source), arch, str(root), *hardware_files],
                env=env, pass_fds=(remote.fileno(),))
        except BaseException:
            self.pipe.close()
            raise
        finally:
            remote.close()

    def spawn(self, child, env, startup):
        with self.lock:
            self.pipe.send((env["VLLM_CACHE_ROOT"], env.get("VLLM_PP_LAYER_PARTITION"), startup))
            reduction.send_handle(self.pipe, child.fileno(), self.process.pid)
            if not self.pipe.poll(180):
                raise TimeoutError("vLLM import server did not respond")
            result = self.pipe.recv()
            if isinstance(result, str):
                raise RuntimeError(result)
            return Child(result, reduction.recv_handle(self.pipe), self)

    def confirm(self):
        with self.lock:
            self.pipe.send("confirm")
            if not self.pipe.poll(180):
                raise TimeoutError("vLLM source confirmation did not respond")
            result = self.pipe.recv()
            if result is not None:
                raise RuntimeError(result)

    def close(self):
        self.pipe.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def check_single_thread():
    if len(list(Path("/proc/self/task").iterdir())) != 1:
        raise RuntimeError("refusing to fork a multithreaded vLLM interpreter")


def template_inputs(startup):
    """Compare every scheduler/allocator input except the random model directory."""
    requested, *args = startup
    return (replace(requested, model="<case>"), *args, (Path(requested.model)/"config.json").read_bytes())


def run(fd, source, arch, root, hardware_files=()):
    from multiprocessing.connection import Connection
    import gc
    import traceback
    from src.serving.backend import vllm_scheduler_process as sdk
    from src.serving.backend.case_model_info import HardwareInputs, fork_hardware, inspect
    with Connection(fd) as conn:
        try:
            sdk.begin_case_release(source)
            sdk.vllm030_source_identity(source)
            baseline = sdk._install_cpu_device_guard()
            import vllm.config
            import vllm.v1.core.sched.scheduler
            import vllm.v1.structured_output
            import src.serving.kv_cache.vllm_allocation
            import astermind.engine.compute.cell_compute
            import astermind.engine.compute.request_worker
            # Import pure code once, before the CPU-only fork. Construct all
            # model, plan, price, KV and graph state in the respective Cell.
            import astermind.engine.compute.runtime
            import astermind.engine.compute.fast_mode.lowering
            import astermind.engine.compute.fast_mode.plans
            import astermind.engine.compute.fast_mode.programs
            import src.serving.workload.traced_models
            import src.serving.workload.traced_forward
            import astermind.engine.compute.placement
            import astermind.builder.config.communication
            import astermind.engine.comm.frame_surrogate
            import src.kernel.component_tree
            # Avoid parsing YAML independently after each fork. The worker
            # rereads the file, looks up by content and builds its own HWSpec.
            documents = HardwareInputs()
            for path in hardware_files:
                documents.load(Path(path))
            fork_hardware.set(documents)
            sdk._verify_no_accelerator_access(baseline)
            check_single_thread()
            # Isolate the class inspection itself from the clean scheduler template.
            pid = os.fork()
            if pid == 0:
                try:
                    conn.close()
                    inspect(source, arch, root)
                except BaseException:
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
            if os.waitpid(pid, 0)[1] or not (root/"ready").is_dir():
                raise RuntimeError("CPU model inspection failed")
            gc.collect()
            gc.freeze()
            children = set()
            pristine = None
            # Only empty, synchronous CPU schedulers can be cloned. The packet
            # length distinguishes a plain scheduler from a session scheduler.
            # No RPC or admission ever runs in the parent.
            allow_template = arch != "KimiK3ForConditionalGeneration"
            while True:
                command = conn.recv()
                if command == "confirm":
                    sdk.confirm_case_release(source)
                    conn.send(None)
                    continue
                if isinstance(command, int):
                    if command in children:
                        if os.waitpid(command, os.WNOHANG)[0] == 0:
                            os.kill(command, signal.SIGTERM)
                        else:
                            children.remove(command)
                    conn.send(None)
                    continue
                cache, partition, startup = command
                handle = reduction.recv_handle(conn)
                requested = startup[0]
                clone = None
                if (allow_template and (len(startup) == 9 or (len(startup) == 10 and startup[9] is True))
                        and not requested.async_scheduling and not requested.mtp_num_speculative_tokens
                        and not requested.dspark_draft_model and not requested.trust_remote_code
                        and requested.simple_cpu_offload_bytes_per_rank is None):
                    key = template_inputs(startup)
                    if pristine is None:
                        if partition is not None:
                            os.environ["VLLM_PP_LAYER_PARTITION"] = partition
                        # Keep config.json alive independently of any one Cell.
                        (root/"config.json").write_bytes(key[-1])
                        packet = (replace(requested, model=str(root)), *startup[1:])
                        empty = sdk._vllm030_pipe_worker(None, str(root/"ready"), prepare=packet)
                        pristine = key, empty
                        template_partition = partition
                        os.environ.pop("VLLM_PP_LAYER_PARTITION", None)
                        import astermind.engine.compute.offline.prefix
                        gc.collect()
                        gc.freeze()
                    if partition == template_partition and key == pristine[0]:
                        clone = pristine
                check_single_thread()
                read_end, write_end = os.pipe()
                pid = os.fork()
                if pid == 0:
                    try:
                        os.close(read_end)
                        conn.close()
                        os.environ["VLLM_CACHE_ROOT"] = cache
                        if partition is not None:
                            os.environ["VLLM_PP_LAYER_PARTITION"] = partition
                        if clone is None:
                            sdk._vllm030_pipe_worker(handle, str(root/"ready"))
                        else:
                            sdk._vllm030_pipe_worker(handle, str(root/"ready"), pristine=clone)
                    except BaseException:
                        traceback.print_exc()
                        os._exit(1)
                    os._exit(0)
                os.close(handle)
                os.close(write_end)
                children.add(pid)
                conn.send(pid)
                reduction.send_handle(conn, read_end, os.getppid())
                os.close(read_end)
        except EOFError:
            for pid in children:
                os.waitpid(pid, 0)
            return
        except BaseException:
            conn.send(traceback.format_exc())
            raise


if __name__ == "__main__":
    import sys
    run(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), sys.argv[5:])

