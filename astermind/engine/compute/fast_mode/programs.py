"""Compile operator service samples from the actual deployment in this Cell.

Each sample owns a per-kernel cost vector, never an end time. On every step
the device dependency graph is evaluated again. Transfers crossing satellites
are emitted to the normal runtime, and never acquire a sampled duration.
"""
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field, replace

from .live import LiveGraph, LiveSchedule, clock_services
from .phase_plans import PhasePlans
from .native import NativeDAG, compile_local, pack


class WireNames(Mapping):
    """Defer step-specific identifiers until a new transfer program is needed."""
    __slots__ = ("step", "wire", "names")

    def __init__(self, step, wire):
        self.step, self.wire, self.names = step, wire, None

    def __len__(self):
        return len(self.wire)

    def __iter__(self):
        return (row[0] for row in self.wire)

    def __getitem__(self, index):
        if self.names is None:
            self.names = {row[0]: self.step + row[1] for row in self.wire}
        return self.names[index]


class WireCalls(Mapping):
    """Materialize named TimedCalls only when a worker needs to bind an operator."""
    __slots__ = ("wire", "ids", "calls")

    def __init__(self, wire, ids):
        self.wire, self.ids, self.calls = wire, ids, None

    def __len__(self):
        return len(self.wire)

    def __iter__(self):
        return iter(self.ids.values())

    def __getitem__(self, key):
        if self.calls is None:
            from ..cell_compute import TimedCall
            ids = self.ids
            self.calls = {ids[i]: TimedCall(ids[i], pool, rank, kind, (), None, hw, transfer)
                          for i, _, pool, rank, kind, hw, transfer in self.wire}
        return self.calls[key]


@dataclass(frozen=True, slots=True)
class OperatorGraph:
    # Negative predecessors point to the zero-valued origin sentinel.
    edges: tuple
    remote: frozenset
    wire: tuple
    instructions: tuple = field(init=False, repr=False)
    live: LiveGraph | None = field(init=False, repr=False)
    native: NativeDAG | None = field(init=False, repr=False, compare=False)
    wire_template: InitVar["OperatorGraph | None"] = None

    def __post_init__(self, wire_template):
        if wire_template is not None:
            if (self.edges is not wire_template.edges or self.remote is not wire_template.remote
                    or not self.remote or tuple(t[:-1] for t in self.wire)
                    != tuple(t[:-1] for t in wire_template.wire)):
                raise ValueError("a payload update requires identical transfer slots and dependencies")
            # Keep an independent relay identity but share the large,
            # immutable successor and dependency arrays across widths.
            object.__setattr__(self, "live", replace(wire_template.live))
            object.__setattr__(self, "native", None)
            object.__setattr__(self, "instructions", ())
            return
        # Register 0 is the time origin. A node with k>2 inputs uses k-2
        # zero-duration joins before its actual kernel. No critical path is
        # picked at compilation time.
        registers = {-1: 0}
        tape = []
        if not self.remote:
            for i, (op, a, b, rest, _, _) in enumerate(self.edges):
                left, right = registers[a], registers[b]
                for parent in rest:
                    tape.append((-1, left, right))
                    left, right = len(tape), registers[parent]
                tape.append((op, left, right))
                registers[i] = len(tape)
        object.__setattr__(self, "instructions", tuple(tape))
        object.__setattr__(self, "native", compile_local(tape))
        object.__setattr__(self, "live", LiveGraph.compile(self.edges, self.remote) if self.remote else None)

    @classmethod
    def compile(cls, calls, layout, step_id):
        edges = []
        for index, occurrence, parents, position in layout.order:
            first = parents[0] if parents else -1
            second = parents[1] if len(parents) > 1 else -1
            edges.append((index, first, second, parents[2:], occurrence, position))
        wire = ()
        if layout.remote:
            # Retain only scalar placement and immutable transfer descriptors.
            wire = tuple((i, c.call_id[len(step_id):], c.pool_name, c.rank, c.kernel_spec.kind,
                          c.kernel_spec.hardware_id, c.kernel_spec.transfer)
                         for i, c in enumerate(calls) if i in layout.remote)
        return cls(tuple(edges), layout.remote, wire)

    def ordered_transfers(self):
        """True if all ISL occurrences form a chain under the actual edges.

        The cold per-event walk and warm BFS can order simultaneous branches
        differently. Use the projection on the first sample only when there
        can be no such ties. Local branches remain fully parallel.
        """
        frontier = []
        last = -1
        for i, (op, a, b, rest, _, _) in enumerate(self.edges):
            ancestor = max((frontier[j] for j in (a, b, *rest) if j >= 0), default=-1)
            if op in self.remote:
                if ancestor != last:
                    return False
                last = ancestor = i
            frontier.append(ancestor)
        return True

    def solve(self, prices):
        # Accumulate in native order with the same rounding as Detail.
        if self.remote:
            raise ValueError("ISL nodes require network completion callbacks")
        if self.native is not None:
            return self.native.solve(prices)
        costs = prices + (0.,)
        end = [0.]
        append = end.append
        for op, a, b in self.instructions:
            left, right = end[a], end[b]
            append((left if left > right else right) + costs[op])
        return max(end)

    def bind(self, step_id, prices):
        from ..cell_compute import TimedPlan
        if not self.remote:
            return TimedPlan({}, (), None, dict(duration=self.solve(prices), offsets={}))

        ids = WireNames(step_id, self.wire)
        calls = WireCalls(self.wire, ids)
        return TimedPlan(calls, LiveSchedule(self.live, prices, ids), None, {})


class OperatorPrograms:
    """Cell-local exact service vectors and independently reusable DAGs."""

    def __init__(self, execution, capacity=192):
        self.execution = execution
        self.stats = execution.fast_plans.stats
        self.entries = OrderedDict()
        self.capacity = capacity
        self.pending = None
        self.graphs = {}
        self.phase_plans = PhasePlans()
        self.enabled = (not execution.host_launch_profiles and not execution.host_runtime_prepare_profiles
                        and execution._prediction_memo is not None and not execution.fresh_kernel_predictions)

    def prediction_inputs(self, step):
        """Make the existing anonymous MLA embedding fallback visible before template lookup.

        Some grouped schedulers carry lengths only. prepare_scheduled_step
        already lowers their missing IDs as a tuple of vLLM dummy tokens.
        Only the Fast predictor gets this view. The original backend step
        is still passed to the scheduler, storage and completion checks.
        """
        from src.serving.schedule.schedule_step import BackendStep
        if (type(step) is not BackendStep or step.embedding_token_ids is not None
                or step.embedding_token_source is not None or step.model_source_inputs is not None
                or self.execution.model.attention_layout == "standard_gqa"
                or step.schedule.attention_kv_layout != "mla" or not step.schedule.requests):
            return step
        from src.serving.backend.vllm import VLLMSchedulerConfig
        ids = (VLLMSchedulerConfig.dummy_token_id,) * step.schedule.token_count
        self.stats["length_only_inputs"] += 1
        return replace(step, embedding_token_ids=ids, embedding_token_source="vllm_length_only_simulation")

    def lookup(self, step, requests=None):
        self.pending = None
        self.phase_plans.capture = None
        schedule = step.schedule
        if (not self.enabled or step.model_source_inputs is not None
                or not schedule.requests or schedule.preempted_request_ids
                or any(e.action.value in ("load", "store", "evict") for e in step.kv_cache_events)):
            self.stats["program_bypass"] += 1
            return None
        pool = self.execution.deployment.worker_pools[schedule.pool_name]
        if pool.parallel_plan.config.data_parallel_size != 1:
            self.stats["program_bypass"] += 1
            return None
        rows = []
        emitted = getattr(step, "generated_tokens", None)
        for r in schedule.requests:
            if (r.resumed_from_preemption or r.recomputed_tokens or r.prefix_replay_tokens
                    or r.mtp_proposed_tokens or r.mtp_proposer_tokens or r.mtp_verified_tokens):
                self.stats["program_bypass"] += 1
                return None
            rows.append((r.phase, r.data_parallel_rank, r.scheduled_tokens, r.computed_tokens,
                         requests[r.request_id].input_tokens if requests is not None else None,
                         emitted.get(r.request_id) if emitted is not None else None))

        # Routing is step dependent. Even equal lengths must reach the native
        # router. Reuse the graph structure separately from the service vector.
        key = None
        if not self.execution.model.num_experts:
            source = getattr(step, "embedding_token_source", None)
            ids = None if source == "vllm_length_only_simulation" else step.embedding_token_ids
            key = (schedule.pool_name, tuple(rows), source, None if ids is None else tuple(ids))
            entry = self.entries.get(key)
            if entry is not None:
                self.entries.move_to_end(key)
                return self._bind(step, entry)
        self.pending = (schedule, key)
        self.stats["program_misses"] += 1
        return None

    def _bind(self, step, entry):
        graph, prices = entry
        if graph.native is not None:
            self.stats["native_graphs"] += 1
        self.stats["program_hits"] += 1
        self.stats["operator_calls"] += len(graph.edges)
        self.stats["isl_plans" if graph.remote else "compact_plans"] += 1
        self.execution._executed_workloads += 1
        return graph.bind(step.schedule.step_id, prices)

    def observe(self, calls, layout, predictions):
        sample, self.pending = self.pending, None
        if sample is None:
            return
        schedule, key = sample
        step_id = schedule.step_id
        if any(not c.call_id.startswith(step_id + ":") or
               (c.kernel_spec.transfer is not None and c.kernel_spec.transfer.traffic_matrix_bytes)
               for c in calls):
            return
        # Reuse topology independently of the service values. A new transfer
        # descriptor (including byte count) requires a different wire program.
        signature = (layout.order, tuple(
            (i, c.call_id[len(step_id):], c.pool_name, c.rank, c.kernel_spec.hardware_id,
             c.kernel_spec.transfer) for i, c in enumerate(calls) if i in layout.remote
        ) if layout.remote else ())
        if signature not in self.graphs:
            if len(self.graphs) >= 8:
                self.graphs.clear()
            self.graphs[signature] = OperatorGraph.compile(calls, layout, step_id)
        graph = self.graphs[signature]
        prices = tuple(None if i in layout.remote else predictions[c.call_id].t_total_s
                       for i, c in enumerate(calls))
        if graph.remote:
            prices = clock_services(prices)
        self.phase_plans.observe(self.execution, schedule, graph, calls, layout, predictions)
        return self.remember(sample, graph, prices)

    def remember(self, sample, graph, prices):
        self.stats["operator_calls"] += len(graph.edges)
        _, key = sample
        if key is not None:
            self.entries[key] = graph, pack(prices) if graph.native is not None else prices
            if len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
        return graph, prices
