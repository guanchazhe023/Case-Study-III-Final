"""Sparse packing for the existing native FlowSim allocation in Fast.

Only path coefficients survive a tick. They are immutable for an attempt,
including resource-pool charges and protocol overhead. Each invocation reads
the active order and current capacities and recomputes every flow's rate.
"""
from array import array
from ctypes import c_double, c_int, c_void_p, sizeof


class PathAllocation:
    def __init__(self, allocator):
        self.allocate = getattr(allocator.lib, "comm_allocate_paths_v1", None)
        if self.allocate is not None:
            self.allocate.argtypes = (c_int,) * 4 + (c_void_p,) * 9
            self.allocate.restype = c_int
        if array("i").itemsize != sizeof(c_int) or array("d").itemsize != sizeof(c_double):
            self.allocate = None
        self.reset()

    def reset(self):
        self.rows = {}
        self.demands = []
        self.offsets = array("i", [0])
        self.keys = {}
        self.columns = array("i")
        self.cost = array("d")

    def _remember(self, demand):
        # Keep the actual mapping alive so its address cannot be recycled.
        p = len(self.demands)
        self.rows[id(demand)] = p
        self.demands.append(demand)
        for key, coefficient in demand.items():
            self.columns.append(self.keys.setdefault(key, len(self.keys)))
            self.cost.append(coefficient)
        self.offsets.append(len(self.columns))
        return p

    def solve(self, demands, capacities):
        n = len(demands)
        if not n or self.allocate is None:
            return None
        if len(self.rows) > max(512, 2*n):
            self.reset()
        indices = self.rows.get
        paths = array("i", (self._remember(d) if (p := indices(id(d))) is None else p
                            for d in demands.values()))
        keys = list(self.keys)
        m = len(keys)
        # A resource in an expired attempt need not exist in this frame.
        # A missing resource on an active path must keep the original error.
        supply = array("d", (capacities.get(k, -1.) for k in keys))
        rates, used = (c_double*n)(), (c_double*m)()
        counts, order = (c_int*m)(), (c_int*m)()
        if not m or max(n, m, len(self.rows), len(self.columns)) >= 2**31:
            return None
        # All arrays remain owned by this single-threaded runtime until
        # the synchronous call returns. No native pointer escapes the call.
        status = self.allocate(n, m, len(self.rows), len(self.columns),
                               paths.buffer_info()[0], self.offsets.buffer_info()[0],
                               self.columns.buffer_info()[0], self.cost.buffer_info()[0],
                               supply.buffer_info()[0], rates, used, counts, order)
        if status:
            return None
        usage = {}
        for j in order:
            if j < 0:
                break
            usage[keys[j]] = used[j], counts[j]
        return dict(zip(demands, rates)), usage
