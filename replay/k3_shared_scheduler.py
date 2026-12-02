"""Host independent K3 Schedulers in one pinned CPU worker process."""

from copy import deepcopy
from multiprocessing import Pipe
import os
from queue import Empty, SimpleQueue
import sys
from threading import Thread
import traceback

if __name__ == '__main__':
    sys.path.insert(0, sys.argv[2])

from src.serving.backend import vllm_scheduler_process as native
from astermind.engine.compute.hybrid_session import HybridK3SessionControl


_INLINE_STATE_FIELDS = {
    "add_request": ("has_work",),
    "add_requests": ("has_work",),
    "plan_step": ("referenced_bytes",),
    "complete_step": ("referenced_bytes", "has_work"),
}
_READ_ONLY_COMMANDS = frozenset(("has_work", "storage_snapshot", "inspect_prefix"))
_STOP = object()


def cell_command_state(control, command):
    state = {}
    for field in _INLINE_STATE_FIELDS[command]:
        if field == "has_work":
            state[field] = control.has_work()
        elif type(control) is HybridK3SessionControl:
            # Same byte count as the native snapshot. The inline reply does not
            # ask for waiting request IDs or cache-allocation audit records.
            pool = control.pool
            state[field] = (pool.num_gpu_blocks - 1 - pool.get_num_free_blocks()) * control.bytes_per_page
        else:
            state[field] = control.storage_snapshot(True)[field]
    return state


class _QueuePort:
    """In-process end of a duplex connection with FIFO shutdown semantics."""

    def __init__(self, inbox, outbox):
        self.inbox = inbox
        self.outbox = outbox

    def recv(self, timeout=None):
        item = self.inbox.get(timeout=timeout)
        if item is _STOP:
            raise EOFError
        return item

    def send(self, item):
        self.outbox.put(item)

    def close(self):
        self.outbox.put(_STOP)


def _duplex_queue():
    commands, replies = SimpleQueue(), SimpleQueue()
    return _QueuePort(replies, commands), _QueuePort(commands, replies)


class SharedControl(native.VLLM030SchedulerProcess):
    """Use the native command API with a Cell identity on the shared pipe."""

    def __init__(self, owner, cell_id):
        self.owner = owner
        self.cell_id = cell_id
        self.backend_config = owner.backend_config
        self.runtime_info = owner.runtime_info.copy()
        self._session_storage = True
        self._closed = False
        self._inline_state = os.environ.get("ORBITServe_K3_SHARED_STATE") == "1"
        self._state = {}
        if cell_id is not None:
            owner._rpc(("new_cell", cell_id))

    @property
    def cached_referenced_bytes(self):
        """Authoritative compact pool bytes from the most recent step RPC."""
        return self._state.get("referenced_bytes")

    def _rpc(self, command):
        if self._closed:
            raise RuntimeError("Cell Scheduler is closed")
        name = command[0]
        if name == "has_work" and "has_work" in self._state:
            return self._state["has_work"]
        if name not in _READ_ONLY_COMMANDS:
            self._state = {}
        if self._inline_state and name in _INLINE_STATE_FIELDS:
            result, self._state = self.owner._rpc(("cell_command_with_state", self.cell_id, command))
            return result
        return self.owner._rpc(("cell_command", self.cell_id, command))

    def close(self):
        if not self._closed:
            self._closed = True
            self._state = {}
            if not self.owner._closed:
                if self.cell_id is None:
                    self.owner.close()
                else:
                    self.owner._rpc(("close_cell", self.cell_id))


def _clone_scheduler(template):
    """Reuse the prepared geometry but construct fresh mutable state."""
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.structured_output import StructuredOutputManager

    config = deepcopy(template.scheduler.vllm_config)
    layout = deepcopy(template.scheduler.kv_cache_config)
    scheduler = Scheduler(config, layout, StructuredOutputManager(config),
                          block_size=template.config.kv_block_size_tokens)
    return type(template).create(scheduler, template.config, template.requested,
                                 template.runtime_info.copy())


def worker(fd):
    serve = native._serve_scheduler_commands
    transport = os.environ.get("ORBITServe_K3_SHARED_TRANSPORT", "pipe")
    if transport not in ("pipe", "queue", "direct"):
        raise ValueError(f"unsupported K3 in-worker transport: {transport!r}")
    if transport == "direct":
        from k3_scheduler_direct import DirectCommands, command_loop

        serve_direct = command_loop(serve)

    def multiplex(connection, template, baseline):
        if os.environ.get("ORBITServe_K3_OMIT_WORKER_TOKEN_COPIES") == "1":
            from k3_prompt_placeholders import omit_k3_worker_token_copies

            omit_k3_worker_token_copies(template)
        if os.environ.get("ORBITServe_K3_COMPACT_PLACEHOLDERS") == "1":
            from k3_prompt_placeholders import install_compact_k3_placeholders

            install_compact_k3_placeholders()
        if os.environ.get("ORBITServe_K3_HISTORY_HASH_CACHE") == "1":
            from k3_history_hash_cache import install_history_hash_cache

            install_history_hash_cache()
        entries = {}

        def open_cell(cell_id, control):
            if cell_id in entries:
                raise ValueError(f"duplicate Cell Scheduler {cell_id}")
            if transport == "direct":
                entries[cell_id] = DirectCommands(serve_direct, control, baseline), None, control
                return
            parent, child = _duplex_queue() if transport == "queue" else Pipe(duplex=True)

            def handle():
                try:
                    serve(child, control, baseline)
                except (EOFError, BrokenPipeError):
                    pass
                except Exception as error:
                    try:
                        child.send(("error", type(error).__name__, str(error), traceback.format_exc()))
                    except BrokenPipeError:
                        pass
                finally:
                    child.close()

            thread = Thread(target=handle, daemon=True)
            thread.start()
            entries[cell_id] = parent, thread, control

        def invoke(cell_id, command):
            parent, _, _ = entries[cell_id]
            if transport == "direct":
                return parent.request(command)
            parent.send(command)
            if transport == "queue":
                try:
                    return parent.recv(timeout=60)
                except Empty as exc:
                    raise TimeoutError(f"Cell {cell_id} Scheduler did not reply") from exc
            if not parent.poll(60):
                raise TimeoutError(f"Cell {cell_id} Scheduler did not reply")
            return parent.recv()

        def invoke_with_state(cell_id, command):
            reply = invoke(cell_id, command)
            if reply[0] != "ok":
                return reply
            # The thread has completed the native command and is awaiting the
            # next one. The multiplex loop is the sole command producer, so
            # these existing read-only queries see exactly its resulting state.
            control = entries[cell_id][2]
            state = cell_command_state(control, command[0])
            native._verify_no_cuda_context()
            return "ok", (reply[1], state)

        def close_cell(cell_id):
            reply = invoke(cell_id, ("close",))
            pipe, thread, _ = entries.pop(cell_id)
            pipe.close()
            if thread is not None:
                thread.join(timeout=5)
            return reply

        open_cell(None, template)
        try:
            while True:
                command = connection.recv()
                op, *fields = command
                if op == "new_cell":
                    cell_id, = fields
                    if template.scheduler.requests or template.pending is not None:
                        raise RuntimeError("new Cell construction must precede replay")
                    open_cell(cell_id, _clone_scheduler(template))
                    reply = "ok", None
                elif op == "cell_command":
                    reply = invoke(*fields)
                elif op == "cell_command_with_state":
                    reply = invoke_with_state(*fields)
                elif op == "close_cell":
                    reply = close_cell(*fields)
                elif op == "close":
                    if len(entries) != 1:
                        raise RuntimeError("close the shared worker after its Cell Schedulers")
                    connection.send(close_cell(None))
                    return
                else:
                    reply = invoke(None, command)
                connection.send(reply)
        finally:
            for pipe, _, _ in entries.values():
                pipe.close()
            for _, thread, _ in entries.values():
                if thread is not None:
                    thread.join(timeout=1)

    native._serve_scheduler_commands = multiplex
    native._vllm030_pipe_worker(fd)


if __name__ == "__main__":
    # The stock per-Cell command passes the CPU SDK's upstream import path.
    worker(int(sys.argv[1]))
