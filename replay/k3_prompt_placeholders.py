"""Store simulated K3 prompt placeholders without allocating repeated zeros."""

from collections.abc import Sequence
import inspect
from itertools import chain, repeat
from operator import index
from textwrap import dedent


class _NativeTokenSequence(Sequence):
    __slots__ = ("prompt_length", "generated")

    def __init__(self, prompt_length):
        self.prompt_length = prompt_length
        self.generated = []

    def __len__(self):
        return self.prompt_length + len(self.generated)

    def __iter__(self):
        return chain(repeat(0, self.prompt_length), self.generated)

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step != 1:
                return [self[position] for position in range(start, stop, step)]
            if stop <= self.prompt_length:
                return [0] * max(0, stop - start)
            if start >= self.prompt_length:
                return self.generated[start - self.prompt_length:stop - self.prompt_length]
            return [0] * (self.prompt_length - start) + self.generated[:stop - self.prompt_length]
        position = index(key)
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError(key)
        return 0 if position < self.prompt_length else self.generated[position - self.prompt_length]

    def append(self, token):
        self.generated.append(token)

    def extend(self, tokens):
        self.generated.extend(tokens)

    def copy(self):
        # The pinned Scheduler's worker-facing output still receives a plain list.
        return [0] * self.prompt_length + self.generated


class _ZeroPrompt(_NativeTokenSequence):
    __slots__ = ()

    def copy(self):
        # vLLM Request copies the prompt into its mutable all-token storage.
        return _NativeTokenSequence(self.prompt_length)


def install_compact_k3_placeholders():
    from astermind.engine.compute.hybrid_session import HybridK3SessionControl
    from astermind.engine.compute.native_cell_storage import StorageControlPlane

    stock = StorageControlPlane.add_request
    source = dedent(inspect.getsource(stock))
    allocation = "[0] * spec.input_tokens"
    if source.count(allocation) != 1:
        raise RuntimeError("Final K3 token placeholders require the pinned native admission")
    shadow = source.replace(allocation, "_ZeroPrompt(spec.input_tokens)")
    namespace = {}
    scope = dict(stock.__globals__, _ZeroPrompt=_ZeroPrompt)
    exec(compile(shadow, "<final K3 token placeholders>", "exec"), scope, namespace)
    compact = namespace[stock.__name__]

    def admit(control, request):
        if type(control) is HybridK3SessionControl and not control.runtime_info["exports_k3_session_state"]:
            return compact(control, request)
        return stock(control, request)

    StorageControlPlane.add_request = admit


def omit_k3_worker_token_copies(control):
    """Keep native scheduling while omitting token payloads for absent GPU workers."""
    scheduler = control.scheduler
    if (control.runtime_info["exports_k3_session_state"]
            or control.runtime_info["physical_model_execution"]
            or scheduler.connector is not None):
        raise ValueError("token payload omission requires the standalone K3 CPU Scheduler")
    scheduler_type = type(scheduler)
    stock = scheduler_type._make_cached_request_data
    source = dedent(inspect.getsource(stock))
    begin = source.index("        # NOTE: In PP+async scheduling")
    end = source.index("        if idx >= num_running_reqs:", begin)
    payload = (
        "        if not self.use_v2_model_runner:  # noqa: SIM102\n"
        "            if req_id not in self.prev_step_scheduled_req_ids:\n"
        "                all_token_ids[req_id] = req.all_token_ids.copy()\n"
    )
    if source.count(payload) != 1 or "new_token_ids.append(token_ids)" not in source[begin:end]:
        raise RuntimeError("Final K3 token payload omission requires the pinned Scheduler")
    projected = (source[:begin] + source[end:]).replace(payload, "")
    namespace = {}
    exec(compile(projected, "<final K3 cached CPU requests>", "exec"), stock.__globals__, namespace)
    scheduler_type._make_cached_request_data = namespace[stock.__name__]
