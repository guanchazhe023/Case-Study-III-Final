"""Resume the pinned native Scheduler dispatcher without an internal thread."""

import inspect
from textwrap import dedent
import traceback


def command_loop(implementation):
    """Keep the native dispatcher and its local pending/audit state per Cell."""
    lines, first_line = inspect.getsourcelines(implementation)
    source = dedent("".join(lines))
    boundary = "command = connection.recv()"
    if source.count(boundary) != 1:
        raise RuntimeError("K3 direct dispatcher requires one native receive boundary")
    namespace = implementation.__globals__.copy()
    program = "\n" * (first_line - 1) + source.replace(boundary, "command = yield")
    code = compile(program, inspect.getsourcefile(implementation), "exec")
    exec(code, namespace)
    return namespace[implementation.__name__]


class DirectCommands:
    """Drive one Cell's original command handler synchronously in the worker."""

    def __init__(self, serve, control, baseline):
        self._loop = serve(self, control, baseline)
        self._response = None
        self._closed = False
        next(self._loop)

    def send(self, response):
        if self._response is not None:
            raise RuntimeError("Native Scheduler produced multiple replies to one command")
        self._response = response

    def request(self, command):
        if self._closed:
            raise EOFError("Cell Scheduler has closed its command loop")
        try:
            self._loop.send(command)
        except StopIteration:
            self._closed = True
        except Exception as exc:
            self._closed = True
            return "error", type(exc).__name__, str(exc), traceback.format_exc()
        response, self._response = self._response, None
        if response is None:
            raise RuntimeError("Native Scheduler command produced no response")
        return response

    def close(self):
        self._closed = True
        self._loop.close()
