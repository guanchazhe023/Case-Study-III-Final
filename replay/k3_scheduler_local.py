"""Run the pinned K3 CPU Scheduler directly in a dedicated Final replay."""

from contextlib import contextmanager
import os
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace

from k3_scheduler_direct import DirectCommands, command_loop
from k3_shared_scheduler import _clone_scheduler, cell_command_state
from src.serving.backend import vllm_scheduler_process as native


def _bind(function, **overrides):
    scope = dict(function.__globals__, **overrides)
    bound = FunctionType(function.__code__, scope, function.__name__,
                         function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


class _CellCommands:
    def __init__(self, template, baseline):
        self.template = template
        self.baseline = baseline
        self.serve = command_loop(native._serve_scheduler_commands)
        self.cells = {}
        self.incremental_kv = None
        if os.environ.get("ORBITServe_K3_INCREMENTAL_KV") in ("1", "audit"):
            from k3_incremental_kv import IncrementalK3KV

            self.incremental_kv = IncrementalK3KV(
                audit=os.environ["ORBITServe_K3_INCREMENTAL_KV"] == "audit",
            )
        self.open(None, template)

    def open(self, cell_id, control):
        if cell_id in self.cells:
            raise ValueError(f"duplicate Cell Scheduler {cell_id}")
        if self.incremental_kv is not None:
            self.incremental_kv.attach(control)
        self.cells[cell_id] = DirectCommands(self.serve, control, self.baseline), control

    def close(self, cell_id):
        command_stream, _ = self.cells[cell_id]
        reply = command_stream.request(("close",))
        command_stream.close()
        del self.cells[cell_id]
        return reply

    def request(self, arguments):
        command, *fields = arguments
        if command == "new_cell":
            cell_id, = fields
            if self.template.scheduler.requests or self.template.pending is not None:
                raise RuntimeError("new Cell construction must precede replay")
            self.open(cell_id, _clone_scheduler(self.template))
            return "ok", None
        if command == "close_cell":
            return self.close(*fields)
        if command == "close":
            if tuple(self.cells) != (None,):
                return "error", "RuntimeError", "close all Cell Schedulers before the shared Scheduler", ""
            return self.close(None)
        if command in ("cell_command", "cell_command_with_state"):
            cell_id, inner = fields
            stream, control = self.cells[cell_id]
            reply = stream.request(inner)
            if command != "cell_command_with_state" or reply[0] != "ok":
                return reply
            state = cell_command_state(control, inner[0])
            native._verify_no_cuda_context()
            return "ok", (reply[1], state)
        return self.cells[None][0].request(arguments)


class _Connection:
    def __init__(self):
        self.response = None
        self.commands = None
        self.closed = False
        self.started = False

    def setup(self, launch_args, *, env, pass_fds):
        if self.started or len(pass_fds) != 1 or "_vllm030_pipe_worker" not in launch_args[2]:
            raise RuntimeError("Final requires a single pinned vLLM 0.30 startup")
        for key in (
            "CUDA_VISIBLE_DEVICES", "VLLM_TARGET_DEVICE", "VLLM_PLUGINS",
            "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VLLM_NO_USAGE_STATS",
            "VLLM_CACHE_ROOT", "VLLM_PP_LAYER_PARTITION",
        ):
            if key in env:
                os.environ[key] = env[key]
            else:
                os.environ.pop(key, None)
        self.started = True
        return SimpleNamespace(poll=lambda: 0 if self.closed else None,
                               terminate=self.close, wait=lambda *, timeout: 0)

    def capture(self, _connection, template, baseline):
        if os.environ.get("ORBITServe_K3_OMIT_WORKER_TOKEN_COPIES") == "1":
            from k3_prompt_placeholders import omit_k3_worker_token_copies

            omit_k3_worker_token_copies(template)
        if os.environ.get("ORBITServe_K3_COMPACT_PLACEHOLDERS") == "1":
            from k3_prompt_placeholders import install_compact_k3_placeholders

            install_compact_k3_placeholders()
        if os.environ.get("ORBITServe_K3_HISTORY_HASH_CACHE") == "1":
            from k3_history_hash_cache import install_history_hash_cache

            install_history_hash_cache()
        template.runtime_info["bootstrap"] = "dedicated Final CPU replay; same pinned SDK"
        self.commands = _CellCommands(template, baseline)

    def send(self, arguments):
        if self.closed or self.response is not None:
            raise RuntimeError("invalid direct Scheduler command boundary")
        if self.commands is None:
            source = Path(arguments[1]).resolve()
            sys.path.insert(0, str(source))
            server = SimpleNamespace(
                recv=lambda: arguments, send=self.store_response, close=lambda: None,
            )
            boot = _bind(native._vllm030_pipe_worker, Connection=lambda _fd: server,
                         _serve_scheduler_commands=self.capture)
            boot(0)
        else:
            self.response = self.commands.request(arguments)
            self.closed = arguments[0] == "close"

    def store_response(self, response):
        self.response = response

    def recv(self):
        response, self.response = self.response, None
        return response

    def poll(self, _timeout=None):
        return self.response is not None

    def close(self):
        self.closed = True
        if self.commands is not None:
            for stream, _ in self.commands.cells.values():
                stream.close()
            self.commands.cells.clear()

@contextmanager
def local_cpu_scheduler():
    configured = Path(os.environ["ORBITServe_VLLM030_PYTHON"]).absolute()
    if configured != Path(sys.executable).absolute() or "vllm" in sys.modules:
        raise ValueError("the direct K3 Scheduler requires a fresh dedicated SDK Python replay")
    process = _Connection()
    child = SimpleNamespace(fileno=lambda: 0, close=lambda: None)
    pipe = SimpleNamespace(Pipe=lambda *, duplex: (process, child))
    factory = SimpleNamespace(get_context=lambda _method: pipe)
    owner = native.VLLM030SchedulerProcess
    original = owner.__init__
    owner.__init__ = _bind(original, multiprocessing=factory,
                           subprocess=SimpleNamespace(Popen=process.setup))
    try:
        yield
    finally:
        owner.__init__ = original
