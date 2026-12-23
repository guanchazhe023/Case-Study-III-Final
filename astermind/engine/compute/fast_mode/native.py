"""Optional native backend for per-Cell binary dependency instructions."""
from array import array
from ctypes import (CDLL, POINTER, c_char_p, c_double, c_int32, c_int64, c_size_t,
                    c_uint32, c_void_p, cast, create_string_buffer)
from functools import lru_cache
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[2] / "build" / "fast_operators.so"


@lru_cache(maxsize=1)
def _cta_queue():
    try:
        solve = CDLL(str(LIBRARY)).astermind_cta_schedule_v1
    except (AttributeError, OSError):
        return None
    solve.argtypes = (POINTER(c_double), c_size_t, c_uint32, POINTER(c_double),
                      POINTER(c_uint32), POINTER(c_uint32))
    solve.restype = c_int32
    return solve


def schedule_ctas(costs, workers):
    """Optional binary64 queue for a single service with no first-read state."""
    if not 0 < workers <= 65536 or not 0 < len(costs) < 2**32:
        return None
    solve = _cta_queue()
    if solve is None:
        return None
    vector = array('d', costs)
    load = (c_double * workers)()
    assigned = (c_uint32 * workers)()
    if solve((c_double * len(vector)).from_buffer(vector), len(vector), workers, load,
             assigned, (c_uint32 * workers)()):
        return [[v, n] for v, n in zip(load, assigned)]
    return None


@lru_cache(maxsize=1)
def _crypto_library():
    try:
        import _hashlib
        lib = CDLL(_hashlib.__file__)
        if hasattr(lib, "SHA256"):
            return lib
    except (AttributeError, ImportError, OSError):
        pass
    # Some isolated scheduler environments link Python statically.
    return CDLL("libcrypto.so.3")


@lru_cache(maxsize=1)
def _block_encoder():
    try:
        encode = CDLL(str(LIBRARY)).astermind_token_blocks_v1
        digest = _crypto_library().SHA256
    except (AttributeError, ImportError, OSError):
        return None
    encode.argtypes = (c_char_p, c_size_t, c_uint32, c_uint32, c_uint32, c_char_p,
                       c_void_p, c_size_t, c_void_p, c_size_t, c_void_p)
    encode.restype = c_int32
    return encode, digest


def token_blocks(label, first, width, count, parent):
    """Encode whole blocks inside one symbolic run, or defer to Python."""
    if (type(parent) is not bytes or len(parent) != 32 or first < 0 or
            not 0 < count <= 65536 or not 0 < width <= 65536 or first + width*count >= 2**32):
        return None
    functions = _block_encoder()
    if functions is None:
        return None
    text = label.encode()
    capacity = 32 + width*(len(text)+18)
    if capacity > 2**20:
        return None
    encode, digest = functions
    buffer = create_string_buffer(32*count)
    if encode(text, len(text), first, width, count, parent, buffer, len(buffer),
              create_string_buffer(capacity), capacity, digest):
        data = buffer.raw
        return [data[i:i+32] for i in range(0, len(data), 32)]
    return None


@lru_cache(maxsize=1)
def _uniform_draw():
    try:
        sha256 = _crypto_library().SHA256
        draw = CDLL(str(LIBRARY)).astermind_uniform_histogram_v1
    except (AttributeError, ImportError, OSError):
        return None
    draw.argtypes = (c_char_p, c_size_t, c_uint32, c_uint32, c_uint32, POINTER(c_uint32), c_void_p)
    draw.restype = c_int32
    return draw, sha256


@lru_cache(maxsize=1)
def _incremental_draw():
    """Bind OpenSSL's EVP context-copy interface if this host exports it."""
    try:
        scalar = _uniform_draw()
        if scalar is None:
            return None
        lib = _crypto_library()
        draw = CDLL(str(LIBRARY)).astermind_uniform_histogram_v2
        names = ("MD_CTX_new", "MD_CTX_free", "sha256", "DigestInit_ex",
                 "DigestUpdate", "MD_CTX_copy_ex", "DigestFinal_ex")
        interface = (c_void_p * len(names))(*(cast(getattr(lib, "EVP_" + n), c_void_p) for n in names))
    except (AttributeError, OSError):
        return None
    draw.argtypes, draw.restype = scalar[0].argtypes, scalar[0].restype
    return draw, interface


def _uniform_prefix(tokens, experts, k, routing, group):
    if (routing.distribution != "maximum_entropy_uniform_topk_v1"
            or routing.hot_expert_count is not None or routing.hot_expert_weight is not None
            or not 0 < tokens < 2**32 or not 0 < k <= experts <= 4096
            or not routing.source_id or type(routing.root_seed) is not int or routing.root_seed < 0):
        return None
    from src.serving.workload.runtime_inputs import _SEEDED_ROUTING_ALGORITHM
    return (f"midlayer:{_SEEDED_ROUTING_ALGORITHM}:{routing.source_id}:"
            f"{routing.root_seed}:{group}:{routing.distribution}:None:None").encode()


@lru_cache(maxsize=1)
def _occupancy():
    method = _incremental_draw()
    if method is None:
        return None
    try:
        draw = CDLL(str(LIBRARY)).astermind_uniform_occupancy_v1
    except (AttributeError, OSError):
        return None
    draw.argtypes, draw.restype = method[0].argtypes, c_uint32
    return draw, method[1]


def uniform_active(tokens, experts, k, routing, group):
    """Count distinct experts up to saturation with the real invocation ID."""
    prefix = _uniform_prefix(tokens, experts, k, routing, group)
    method = _occupancy()
    if prefix is None or method is None:
        return None
    draw, api = method
    counts = (c_uint32 * experts)()
    used = draw(prefix, len(prefix), tokens, experts, k, counts, api)
    if used:
        return experts if used < tokens else experts - tuple(counts).count(0), used
    return None


def uniform_counts(tokens, experts, k, routing, group):
    """Optional exact fast path for verified, unweighted per-token draws."""
    prefix = _uniform_prefix(tokens, experts, k, routing, group)
    functions = _uniform_draw()
    if prefix is None or functions is None:
        return None
    for method in (_incremental_draw(), functions):
        if method is not None:
            draw, api = method
            counts = (c_uint32 * experts)()
            if draw(prefix, len(prefix), tokens, experts, k, counts, api):
                return tuple(counts)
    return None


@lru_cache(maxsize=1)
def _native():
    if not LIBRARY.is_file():
        return None
    solve = CDLL(str(LIBRARY)).astermind_dag_v1
    solve.argtypes = (POINTER(c_int32), c_size_t, POINTER(c_double), c_size_t, POINTER(c_double))
    solve.restype = c_double
    return solve


@lru_cache(maxsize=1)
def _tick_solver():
    try:
        solve = CDLL(str(LIBRARY)).astermind_tick_dag_v1
    except (AttributeError, OSError):
        return None
    solve.argtypes = (POINTER(c_int32), c_size_t, POINTER(c_int64), c_size_t, POINTER(c_int64))
    solve.restype = c_int64
    return solve


class NativeDAG:
    """One worker executes one step at a time. No cost or end-time lookup."""
    scalar = c_double

    def __init__(self, function, tape):
        self.function = function
        self.length = len(tape)
        words = array("i", (v for op in tape for v in op))
        if words.itemsize != 4:
            raise RuntimeError("Fast DAG requires 32-bit instruction words")
        self.code = (c_int32 * len(words)).from_buffer(words)
        self.scratch = (self.scalar * (self.length + 1))()

    def solve(self, prices):
        vector = prices if not isinstance(prices, tuple) else pack(prices)
        finish = self.function(self.code, self.length, vector, len(vector), self.scratch)
        if finish < 0:
            raise ValueError("invalid operator graph or service")
        return finish


class TickServices(tuple):
    """Ordinary clock services plus the actual writes to an immutable seed.

    A local ISL chain can replay just the changed slots into an integer
    buffer. All other consumers see the same full tuple as before.
    """
    def __new__(cls, base, updates):
        changes = tuple((tuple(indices), value) for indices, value in updates)
        values = list(base)
        for indices, value in changes:
            for index in indices:
                values[index] = value
        if not isinstance(base, tuple):
            return tuple(values)
        item = super().__new__(cls, values)
        item.base, item.changes = base, changes
        return item

    def __reduce__(self):
        return tuple, (tuple(self),)


class TickDAG(NativeDAG):
    scalar = c_int64

    def solve(self, prices):
        try:
            costs = prices if isinstance(prices, array) and prices.typecode == "q" else array("q", prices)
            vector = (c_int64 * len(costs)).from_buffer(costs)
        except (OverflowError, TypeError):
            return None
        end = self.function(self.code, self.length, vector, len(vector), self.scratch)
        return end if end >= 0 else None


def compile_ticks(tape):
    function = _tick_solver() if tape else None
    return TickDAG(function, tape) if function else None


def compile_local(tape):
    function = _native() if tape else None
    return NativeDAG(function, tape) if function else None


def pack(prices):
    # ctypes holds the backing buffer alive. Bulk conversion avoids invoking
    # a separate ctypes constructor for every service in the graph.
    return (c_double * len(prices)).from_buffer(array("d", prices))
