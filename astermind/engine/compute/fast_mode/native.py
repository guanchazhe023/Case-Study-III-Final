"""Optional native backend for per-Cell binary dependency instructions."""
from ctypes import CDLL, POINTER, c_double, c_int32, c_size_t
from functools import lru_cache
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[2] / "build" / "fast_operators.so"


@lru_cache(maxsize=1)
def _native():
    if not LIBRARY.is_file():
        return None
    solve = CDLL(str(LIBRARY)).astermind_dag_v1
    solve.argtypes = (POINTER(c_int32), c_size_t, POINTER(c_double), c_size_t, POINTER(c_double))
    solve.restype = c_double
    return solve


class NativeDAG:
    """One worker executes one step at a time. No cost or end-time lookup."""
    def __init__(self, function, tape):
        self.function = function
        self.length = len(tape)
        self.code = (c_int32 * (self.length * 3))(*(v for op in tape for v in op))
        self.scratch = (c_double * (self.length + 1))()

    def solve(self, prices):
        vector = prices if not isinstance(prices, tuple) else pack(prices)
        finish = self.function(self.code, self.length, vector, len(vector), self.scratch)
        if finish < 0:
            raise ValueError("invalid operator graph or service")
        return finish


def compile_local(tape):
    function = _native() if tape else None
    return NativeDAG(function, tape) if function else None


def pack(prices):
    return (c_double * len(prices))(*prices)
