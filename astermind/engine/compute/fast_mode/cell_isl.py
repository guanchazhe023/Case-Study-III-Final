"""Private inference bandwidth domain for one Fast Cell.

The host distributes route and capacity data only. The same ISLSim planner,
flow allocator and retry logic run in each Cell with a fresh usage ledger.
"""
from array import array
from copy import copy
from dataclasses import dataclass
from itertools import permutations
from types import SimpleNamespace
from weakref import ref

from astermind.engine.clock import Time, TICKS_PER_NS
from astermind.engine.comm.event_runtime import RuntimeCommunication
from astermind.engine.comm.flow_allocator import FlowAllocator
from astermind.engine.comm.frame_surrogate import NoRouteError
from astermind.engine.comm.operator import CommunicationOperator
from astermind.engine.comm.target_network import TargetRoutes
from astermind.engine.timeline import GlobalTimeline
from ..offline.summary import _CountOnly
from .idle_windows import IsolatedOperator
from .ordered_waves import OrderedWaves
from .relay import CellTransfers
from .native import TickServices, compile_ticks


@dataclass(frozen=True, slots=True)
class _TransferTape:
    """Only a certified dependency chain. Contains no routes or link times."""
    nodes: tuple
    successors: tuple
    compiled: object
    slots: frozenset
    count: int

    def rebind(self, graph, descriptors, samples):
        if (graph.nodes is not self.nodes or graph.successors is not self.successors
                or self.slots != descriptors.keys()):
            return None
        item = OrderedServices()
        item.graph, item.compiled, item.count = graph, self.compiled, self.count
        item.remote = {i: samples[fields].elapsed for i, (_, fields) in descriptors.items()}
        return item


class OrderedServices:
    """Evaluate the local DAG with frame-local ISL prices in integer ticks.

    Only for a dependency chain of transfers. Independent compute branches
    still join by max. An overlapping transfer needs the live allocator.
    """
    def __init__(self):
        self._last = None
        self._seed = None

    @classmethod
    def build(cls, graph, descriptors, samples):
        parents = [[] for _ in graph.nodes]
        for i, children in enumerate(graph.successors):
            for child in children:
                if child <= i:
                    return None
                parents[child].append(i)
        tape, regs, frontier = [], [], []
        remote = {}
        count = last = 0
        for i, (slot, _, link) in enumerate(graph.nodes):
            ancestor = max((frontier[j] for j in parents[i]), default=0)
            if link:
                if ancestor != last or slot not in descriptors:
                    return None
                sample = samples.get(descriptors[slot][1])
                if sample is None:
                    return None
                remote[slot] = sample.elapsed
                count += 1
                last = ancestor = i+1
            frontier.append(ancestor)
            deps = [regs[j] for j in parents[i]]
            while len(deps) > 2:
                tape.append((-1, deps.pop(), deps.pop()))
                deps.append(len(tape))
            tape.append((slot, *(deps + [0]*(2-len(deps)))))
            regs.append(len(tape))
        compiled = compile_ticks(tape)
        if not compiled or not count:
            return None
        item = cls()
        item.graph, item.compiled, item.remote, item.count = graph, compiled, remote, count
        return item

    def solve(self, prices):
        # The same immutable service tuple can recur for many consecutive
        # decodes. The recipe belongs to a single graph and network frame.
        # Rebinding wire sizes or receiving a frame creates a fresh recipe.
        if self._last is not None and self._last[0] is prices:
            return self._last[1]
        if isinstance(prices, TickServices):
            return self._updated(prices)
        values = list(prices)
        for slot, duration in self.remote.items():
            if values[slot] is not None:
                return None
            values[slot] = duration
        if None in values:
            return None
        span = self.compiled.solve(values)
        if span is not None and type(prices) is tuple:
            self._last = prices, span
        return span

    def _updated(self, prices):
        # Never update a previous projection in place. Reuse only the
        # current frame's physical link costs and the original seed vector.
        try:
            if self._seed is None or self._seed[0] is not prices.base:
                base = list(prices.base)
                for slot, duration in self.remote.items():
                    if base[slot] is not None:
                        return None
                    base[slot] = duration
                self._seed = prices.base, array("q", base)
            values = self._seed[1][:]
            for indices, cost in prices.changes:
                for slot in indices:
                    if prices.base[slot] is None:
                        return None
                    values[slot] = cost
        except (OverflowError, TypeError):
            return None
        span = self.compiled.solve(values)
        if span is not None:
            self._last = prices, span
        return span

    def tape(self):
        return _TransferTape(self.graph.nodes, self.graph.successors, self.compiled,
                             frozenset(self.remote), self.count)

    def rebind(self, graph, descriptors, samples):
        return self.tape().rebind(graph, descriptors, samples)


def project(routes, devices):
    """Include transit satellites, reverse edges and shared capacity gates."""
    frame = copy(routes.frame)
    paths, keys = {}, set()
    nodes = set(devices)
    for a, b in permutations(devices, 2):
        try:
            path = routes.route(a, b, 1)
        except NoRouteError:
            continue
        paths[a, b] = path
        nodes.update(path["path"])
        for link, src, dst in path["resources"]:
            keys.add((link, src, dst))
            keys.add((link, dst, src))
    edges = {k: routes.edges[k] for k in keys if k in routes.edges}
    pools = {p for edge in edges.values() for p in edge["shared_pools"]}
    frame.node_states = {k: frame.node_states[k] for k in nodes}
    owners = {n.satellite_id for n in frame.node_states.values()}
    frame.intra_by_owner = {k:v for k,v in frame.intra_by_owner.items() if k in owners}
    frame.shared_capacity_pools_bps = {p: frame.shared_capacity_pools_bps[p] for p in pools
                                       if p in frame.shared_capacity_pools_bps}
    frame.established_topology_graph = ()
    frame.expand = None
    return frame, routes.routing_policy, paths, edges


class CellFrames:
    def __init__(self, comm, cells):
        self.comm = comm
        self.devices = {}
        self.sent = {}
        for key, cell in cells.items():
            placements = cell.batch_executor.placements.values()
            if len({p.satellite_id for p in placements}) > 1:
                self.devices[key] = tuple(dict.fromkeys(p.gpu_device_id for p in placements))

    def attach(self, key, options, replies):
        if key not in self.devices:
            return replies
        options["private_isl"] = True
        options["cell_horizon"] = self.comm.network.horizon
        routes = self.comm._refresh()
        previous = self.sent.get(key)
        if previous is None or previous() is not routes:
            replies = SimpleNamespace(frame=project(routes, self.devices[key]), replies=replies)
            self.sent[key] = ref(routes)
        return replies


class CellRoutes(TargetRoutes):
    def __init__(self, packet):
        frame, policy, self.paths, edges = packet
        super().__init__(SimpleNamespace(host=SimpleNamespace(spec=SimpleNamespace(routing_policy=policy))), frame)
        self.edges = edges
        for key in edges:
            self.adj[key[1]].append(key)

    def _select_route(self, source, target):
        try:
            return self.paths[source, target]
        except KeyError:
            raise NoRouteError("no_current_route") from None

    def route(self, source, target, size, *, first_hop=None):
        if source == target:
            return self._result((source,), (), size)
        path = self._select_route(source, target)
        if first_hop is not None and path["path"][1] != first_hop:
            raise ValueError("first hop disagrees with the selected route")
        return path


class CellISL:
    # Task lifetimes are bounded by the worker's inclusive case horizon.
    # Keep a single deadline there instead of one closure per operator.
    horizon = None

    def __init__(self, loop, policy, end):
        self.loop, self.end = loop, end
        self.runtime = RuntimeCommunication(self, loop, policy, shared_bandwidth=True)
        self.runtime.prepare_fast_frames()
        self.runtime.trace = _CountOnly()
        self.plans = CellTransfers()
        self.tapes = {}
        self.version = 0
        self.operators = self.reuses = self.previous = self.last_batch = 0

    def state_version(self):
        return self.version

    def frame_at(self, now):
        return self.router.frame

    def routes(self, frame):
        return self.router

    def refresh(self, packet):
        self.since = self.loop.now_s
        self.version += 1
        self.router = CellRoutes(packet)
        self.until = self.router.frame.valid_until_s
        # Frame delivery is fenced by the Engine. No second frame timer.
        self.router.frame.valid_until_s = None
        # Graph dependencies survive a frame. Every measured duration,
        # route and payload binding is scoped to the newly delivered frame.
        self.samples, self.layouts, self.ordered = {}, {}, {}
        self.point_paths = {}
        self.runtime.network_changed()

    def submit(self, op, done, failed, task_id):
        self.operators += 1
        self.runtime.submit(op, done, failed, task_id=task_id)

    def clear_finished(self):
        self.last_batch = self.operators - self.previous
        self.previous = self.operators
        c = self.runtime
        if not c.tasks:
            c.used_ids.clear()
            c.delivery_paths.clear()

    def measure(self, fields):
        # The planner's ordinary cross-satellite send_recv is one flow.
        # Prove this for each ordered pair in this physical frame against
        # a full probe. Only the byte count can change on subsequent calls.
        runtime = self.runtime
        size = fields[3]
        if (fields[0] != "send_recv" or len(fields[2]) != 2 or fields[4] != "payload"
                or type(size) is not int or size <= 0 or any(fields[5:9])
                or runtime.tasks or runtime.active or runtime.flows or runtime.isl.usage
                or type(runtime.allocator) is not FlowAllocator or "rates" in vars(runtime.allocator)):
            return self._probe(fields)
        key = fields[:3] + fields[4:]
        if key in self.point_paths:
            route = self.point_paths[key]
            if route is not None:
                result = self._point_service(route, size)
                if result is not None:
                    return result
            return self._probe(fields)
        sample = self._probe(fields)
        route = self.router.paths.get(fields[2])
        if (sample is None or route is None or sample.flows != 2 or sample.allocations != 2
                or sample.path != tuple(route["path"])
                or self._point_service(route, size) != sample):
            route = None
        if len(self.point_paths) >= 256:
            self.point_paths.clear()
        self.point_paths[key] = route
        return sample

    def _point_service(self, route, size):
        """Same ISLSim budget, FlowSim rate and three integer deadlines as a probe."""
        c = self.runtime
        budget = c.isl.budget(self.router, route, size, c.policy, c.capacities)
        demand = budget["demand"]
        if not demand or any(k not in c.capacities for k in demand):
            return None
        rate = c.allocator.rates({0: demand}, c.capacities)[0]
        if rate <= 0:
            return None
        transfer = Time.from_ns(max(float(size)/rate, 1e-6)).ticks
        # A residual wake-up must use the native settlement loop.
        if size - rate*(transfer/TICKS_PER_NS) > max(1e-9, size*1e-12):
            return None
        settle = Time.from_ns(budget["startup"]).ticks + transfer
        elapsed = settle + Time.from_ns(budget["tail"]).ticks
        return IsolatedOperator(0, 0, elapsed, settle, 2, 2, tuple(route["path"]), (), ())

    def _probe(self, fields):
        # An entire collective is simulated together, including competition
        # across all its simultaneous P2P flows. Never sample a live queue.
        loop = GlobalTimeline()
        # FlowAllocator owns the native library binding only. Each call
        # supplies fresh demands, capacities and result buffers.
        allocator = self.runtime.allocator
        probe = RuntimeCommunication(self, loop, self.runtime.policy,
            allocator=allocator if type(allocator) is FlowAllocator and "rates" not in vars(allocator) else None)
        probe.trace = _CountOnly()
        done = []
        probe.submit(CommunicationOperator(*fields, "probe"), lambda _: done.append(loop.now_s.ticks),
                     lambda _: None, task_id="probe")
        loop.run()
        if (not done or probe.tasks or probe.flows or probe.isl.usage
                or "probe" not in probe.delivery_paths):
            return None
        return IsolatedOperator(0, 0, done[0], probe.last_time.ticks, probe.serial,
                                probe.generation, probe.delivery_paths["probe"], (), ())

    def _measure_fields(self, fields):
        if len(fields) > 256:
            return False
        if len(self.samples) + len(fields) > 512:
            self.samples.clear()
        for f in fields:
            if f not in self.samples:
                self.samples[f] = self.measure(f)
            if self.samples[f] is None:
                return False
        return True

    def duration(self, schedule, executor, step_id, pool, execution, calls):
        if self.runtime.tasks or self.runtime.active:
            return None
        graph, prices = schedule.program, schedule.services
        recipe = self.ordered.get(id(graph))
        if recipe is None:
            # OperatorGraph payload updates deliberately have independent
            # identities. Only the unchanged, proven chain can use its tape.
            template = self.tapes.get(id(graph.nodes))
            if template is not None:
                from astermind.engine.comm.native_intra import native_enabled
                if native_enabled(executor.comm.policy, executor.cell_id):
                    return None
                desc = self.plans.descriptors(schedule, executor, step_id, pool, execution, calls)
                if desc and self._measure_fields({d[1] for d in desc.values()}):
                    recipe = template.rebind(graph, desc, self.samples)
                    if recipe is not None:
                        if len(self.ordered) >= 32:
                            self.ordered.clear()
                        self.ordered[id(graph)] = recipe
        if recipe is not None and recipe.graph is graph:
            # Avoid hashing thousands of services just to check the transfer
            # cache. A validated chain is sufficient for this idle frame.
            # _finish still checks the actual start and both time fences.
            value = recipe.solve(prices)
            if value is not None:
                return self._finish(value, recipe.count)
        binding = self.plans.prepare(schedule, executor, step_id, pool, execution, calls)
        if binding is None:
            return None
        tag, new = binding
        if new is not None or tag not in self.layouts:
            plan = self.plans.programs[tag][2]
            self.layouts[tag] = None
            fields = {desc[1] for desc in plan.descriptors[1:]}
            if not self._measure_fields(fields):
                return None
            waves = OrderedWaves(plan, None, self.samples)
            if waves.instructions:
                self.layouts[tag] = waves.span[1], len(waves.ops)
                wire = self.plans.wire.get(id(graph))
                # Confirm both the dependency proof and exact reference
                # span before sharing a tape across resized payloads.
                if (wire is not None and wire[0] is graph
                        and id(graph) not in self.ordered):
                    recipe = OrderedServices.build(graph, wire[1], self.samples)
                    if len(self.ordered) >= 32:
                        self.ordered.clear()
                    # Remember failed admission too. A long batch or missing
                    # native extension must not trigger compilation every step.
                    valid = recipe and recipe.solve(prices) == waves.span[1] and recipe.count == len(waves.ops)
                    self.ordered[id(graph)] = recipe if valid else None
                    if valid:
                        if len(self.tapes) >= 32:
                            self.tapes.clear()
                        self.tapes[id(graph.nodes)] = recipe.tape()
        item = self.layouts[tag]
        if item is None:
            return None
        return self._finish(*item)

    def _finish(self, duration, count):
        # A DAG with overlapping branches or a change of physical supply
        # goes through the live local allocator, even on a program hit.
        end = self.loop.now_s.ticks + duration
        if (self.until is not None and end >= self.until.ticks) or (
                self.end is not None and end >= self.end.ticks):
            return None
        self.operators += count
        self.reuses += 1
        return duration
