"""Compile operator service samples from the actual deployment in this Cell.

Each sample owns a per-kernel cost vector, never an end time. On every step
the device dependency graph is evaluated again. Transfers crossing satellites
are emitted to the normal runtime, and never acquire a sampled duration.
"""
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from .live import LiveGraph, LiveSchedule, clock_services
from .geometry import DecodeProfile, RowProfiles, decode_key, projection_key
from .native import NativeDAG, compile_local, pack
from src.kernel.kernel_spec import KernelKind
from src.serving.workload.runtime_inputs import (
    _shared_routing_group_id, seeded_expert_token_counts,
)


def _context_tile(tokens):
    # Preserve short-context tile boundaries, then limit relative width.
    width = max(128, 1 << max(0, (tokens - 1).bit_length() - 4))
    return (tokens + width - 1) // width * width


def _expert_load(execution, schedule, identity, raw):
    """Same per-stage draws as Uni3Sim. Never freeze a prior step's routing."""
    model = execution.model
    routing = execution.runtime_inputs.expert_routing
    pool = execution.deployment.worker_pools[schedule.pool_name]
    config = pool.parallel_plan.config
    experts, topk = model.num_experts, model.num_experts_per_tok
    loads = []
    for stage in range(config.pipeline_parallel_size):
        ranks = pool.physical_ranks_for_pipeline_stage(stage)
        if not config.enable_expert_parallel:
            ranks = ranks[:1]
        group = _shared_routing_group_id(
            step_id=schedule.step_id, layer_index=0, tokens=schedule.token_count,
            num_experts=experts, topk=topk, model_config_sha256=identity,
            pool_name=schedule.pool_name, tensor_parallel_size=config.tensor_parallel_size,
            expert_parallel_size=config.expert_parallel_size, expert_rank_group=ranks,
            expert_placement_strategy="linear")
        counts = seeded_expert_token_counts(
            schedule.token_count, experts, topk, source_id=routing.source_id,
            root_seed=routing.root_seed, moe_invocation_id=group,
            distribution=routing.distribution, hot_expert_count=routing.hot_expert_count,
            hot_expert_weight=routing.hot_expert_weight)
        # Expert weights have equal geometry. Keep multiplicities *within*
        # each linear shard; exchanging hot and cold ranks is not equivalent.
        raw.append(counts)
        width = experts // len(ranks)
        loads.append(tuple(tuple(sorted(counts[i:i + width])) for i in range(0, experts, width)))
    return tuple(loads)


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

    def __post_init__(self):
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


class ExpertServices:
    """Factor the current routed expert services out of the attention graph.

    For identical homogeneous weights on a linear shard, only the sorted
    local histogram is reused. Each sample is an individual native operator
    service. Unknown loads go through native lowering to obtain a new sample.
    """
    def __init__(self):
        self.services = OrderedDict()
        self.programs = OrderedDict()

    @staticmethod
    def _price(spec, counts, execution, remote):
        # Rebuild just this routed kernel. Keep original expert IDs, the
        # placement and the full per-expert draw, including inactive experts.
        from astermind.engine.clock import ticks
        from src.serving.kernel_lowering.kernel_predict import _predict_with_memory
        owned = spec.attributes["owned_experts"]
        local = [0] * len(counts)
        for j in owned:
            local[j] = counts[j]
        updated = replace(spec, attributes=dict(spec.attributes, tokens_per_expert=counts,
                                                local_tokens_per_expert=tuple(local)))
        service = _predict_with_memory(updated, execution.hardware_by_id[spec.hardware_id],
                                       execution.prediction_method, None).t_total_s
        return ticks(service) if remote else service

    def bind(self, shape, loads, raw, execution):
        program = self.programs.get(shape)
        if program is None:
            return None
        graph, base, groups, specs = program
        prices = list(base)
        for group, indices in groups:
            stage, rank, geometry = group
            key = geometry, loads[stage][rank]
            service = self.services.get(key)
            if service is None:
                spec = specs.get(group)
                if spec is None:
                    return None
                try:
                    service = self._price(spec, raw[stage], execution, graph.remote)
                except (ValueError, NotImplementedError):
                    return None
                self.services[key] = service
                if len(self.services) > 1024:
                    self.services.popitem(last=False)
                execution.fast_plans.stats["expert_kernel_predictions"] += 1
            for index in indices:
                prices[index] = service
        self.programs.move_to_end(shape)
        return graph, tuple(prices)

    def observe(self, execution, shape, loads, calls, graph, prices):
        pool = execution.deployment.worker_pools[shape[0]]
        parallel = pool.parallel_plan.config
        stages = {rank: s for s in range(parallel.pipeline_parallel_size)
                  for rank in pool.physical_ranks_for_pipeline_stage(s)}
        groups, samples, specs = {}, {}, {}
        base = list(prices)
        for i, call in enumerate(calls):
            spec = call.kernel_spec
            if spec.kind is KernelKind.COMMUNICATION:
                if spec.transfer.operation not in ("send_recv", "all_reduce", "all_gather"):
                    return
            if spec.kind is not KernelKind.FUSED_MOE:
                continue
            attr = spec.attributes
            if (spec.variant != "routed_experts" or attr.get("routed_weight_dtype") not in ("bf16", "fp16")
                    or not all(field in attr for field in ("local_tokens_per_expert", "expert_rank",
                                                           "owned_experts", "expert_parallel_size"))):
                return
            stage = stages[call.rank]
            rank = attr["expert_rank"]
            if attr["expert_parallel_size"] != len(loads[stage]) or not 0 <= rank < len(loads[stage]):
                return
            counts = attr["local_tokens_per_expert"]
            if len(counts) != execution.model.num_experts:
                return
            histogram = tuple(sorted(counts[j] for j in attr["owned_experts"]))
            if histogram != loads[stage][rank]:
                return
            geometry = (bool(graph.remote), spec.hardware_id, spec.dtype, spec.variant, tuple(sorted(spec.shape.items())),
                        attr["expert_parallel_size"], attr["routed_weight_dtype"])
            key = geometry, histogram
            if key in samples and samples[key] != prices[i]:
                return
            samples[key] = prices[i]
            group = stage, rank, geometry
            groups.setdefault(group, []).append(i)
            width = len(loads[stage][rank])
            if (attr.get("mathematical_program") != "unquantized_bf16_grouped_swiglu_v1"
                    or spec.launch is not None or call.memory_bindings is not None
                    or tuple(attr["owned_experts"]) != tuple(range(rank * width, (rank+1) * width))
                    or "tokens_per_expert" not in attr or spec.anonymous_l2_dirty_bytes
                    or specs.setdefault(group, spec) != spec):
                specs[group] = None
            base[i] = None
        if not groups:
            return
        self.services.update(samples)
        while len(self.services) > 1024:
            self.services.popitem(last=False)
        # A launch, side-stream penalty or memory context can invalidate a
        # stand-alone prediction. Verify the seed before enabling new loads.
        for group, spec in specs.items():
            if spec is not None:
                try:
                    check = self._price(spec, spec.attributes["tokens_per_expert"], execution, graph.remote)
                except (ValueError, NotImplementedError):
                    check = None
                if check != prices[groups[group][0]]:
                    specs[group] = None
        self.programs[shape] = (graph, tuple(base), tuple(groups.items()), specs)
        if len(self.programs) > 64:
            self.programs.popitem(last=False)


class OperatorPrograms:
    """Bounded, per-execution operator programs for the private Cell worker."""

    def __init__(self, execution, capacity=192):
        self.execution = execution
        self.stats = execution.fast_plans.stats
        self.entries = OrderedDict()
        self.capacity = capacity
        self.pending = None
        self.graphs = {}
        self.experts = ExpertServices()
        self.rows = RowProfiles()
        self.decode = OrderedDict()
        self.routing_identity = ((execution.model.expert_routing_assumption_semantics_sha256
                                  or execution.model.config_sha256) if execution.model.num_experts else None)
        self.enabled = (not execution.host_launch_profiles and not execution.host_runtime_prepare_profiles
                        and execution._prediction_memo is not None and not execution.fresh_kernel_predictions)

    def key(self, step):
        self.current_counts = []
        schedule = step.schedule
        if (not self.enabled or step.model_source_inputs is not None
                or not schedule.requests or schedule.preempted_request_ids
                or any(e.action.value in ("load", "store", "evict") for e in step.kv_cache_events)):
            return None
        rows = []
        for r in schedule.requests:
            if (r.resumed_from_preemption or r.recomputed_tokens or r.prefix_replay_tokens
                    or r.mtp_proposed_tokens or r.mtp_proposer_tokens or r.mtp_verified_tokens):
                return None
            q = r.scheduled_tokens
            rows.append((r.phase, r.data_parallel_rank, q, _context_tile(r.computed_tokens + q)))
        execution = self.execution
        pool = execution.deployment.worker_pools[schedule.pool_name]
        parallel = pool.parallel_plan.config
        if parallel.data_parallel_size != 1:
            return None
        routing = ()
        if execution.model.num_experts:
            if (execution.runtime_inputs.expert_routing.source_kind != "explicit_assumption"
                    or execution.model.num_experts % parallel.expert_parallel_size):
                return None
            routing = _expert_load(execution, schedule, self.routing_identity, self.current_counts)
        # Explicit token content can change the vocabulary-shard work.
        source = getattr(step, "embedding_token_source", None)
        ids = None if source == "vllm_length_only_simulation" else step.embedding_token_ids
        return schedule.pool_name, tuple(rows), routing, ids

    def lookup(self, step):
        self.pending = None
        key = self.key(step)
        if key is None:
            self.stats["program_bypass"] += 1
            return None
        entry = self.entries.get(key)
        if entry is not None:
            self.entries.move_to_end(key)
        elif key[2]:
            entry = self.experts.bind((key[0], key[1], key[3]), key[2],
                                      self.current_counts, self.execution)
            if entry is not None:
                self.stats["expert_rebinds"] += 1
                if entry[0].remote:
                    # Reuse the same individual services on an exact repeat
                    # of the routed load. Never specialize a network rate.
                    self.entries[key] = entry
                    if len(self.entries) > self.capacity:
                        self.entries.popitem(last=False)
        if entry is None and self.decode:
            tile = decode_key(key)
            profile = self.decode.get(tile)
            if profile is not None:
                self.decode.move_to_end(tile)
                entry = profile.bind(step.schedule)
                self.stats["decode_projections"] += 1
        row_key = None
        if entry is None and not key[2]:
            row_key = projection_key(step)
            if row_key is not None:
                entry = self.rows.lookup(row_key, step.schedule)
                if entry is not None:
                    self.stats["row_projections"] += 1
        if entry is None:
            self.pending = (step.schedule, key, row_key)
            self.stats["program_misses"] += 1
            return None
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
        schedule, key, row_key = sample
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
        if key[2]:
            self.experts.observe(self.execution, (key[0], key[1], key[3]), key[2], calls, graph, prices)
        elif row_key is not None:
            self.rows.learn(row_key, schedule, graph, calls, predictions, prices,
                            self.execution.hardware_by_id)
        self.stats["operator_calls"] += len(layout.order)
        tile = decode_key(key)
        if tile is not None:
            profile = DecodeProfile.learn(schedule, graph, calls, predictions, prices)
            if profile is not None:
                self.decode[tile] = profile
                if len(self.decode) > self.capacity:
                    self.decode.popitem(last=False)
                return graph, prices
        self.entries[key] = graph, pack(prices) if graph.native is not None else prices
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        return graph, prices
