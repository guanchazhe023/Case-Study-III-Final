"""Compile operator service samples from the actual deployment in this Cell.

Each sample owns a per-kernel cost vector, never an end time. On every step
the device dependency graph is evaluated again. Transfers crossing satellites
are emitted to the normal runtime, and never acquire a sampled duration.
"""
from collections import OrderedDict
from dataclasses import dataclass, field

from src.kernel.kernel_spec import KernelKind
from src.serving.workload.runtime_inputs import (
    _shared_routing_group_id, seeded_expert_token_counts,
)


def _context_tile(tokens):
    # Preserve short-context tile boundaries, then limit relative width.
    width = max(128, 1 << max(0, (tokens - 1).bit_length() - 4))
    return (tokens + width - 1) // width * width


def _expert_load(execution, schedule):
    """Same per-stage draws as Uni3Sim. Never freeze a prior step's routing."""
    model = execution.model
    routing = execution.runtime_inputs.expert_routing
    pool = execution.deployment.worker_pools[schedule.pool_name]
    config = pool.parallel_plan.config
    experts, topk = model.num_experts, model.num_experts_per_tok
    identity = model.expert_routing_assumption_semantics_sha256 or model.config_sha256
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
        width = experts // len(ranks)
        loads.append(tuple(tuple(sorted(counts[i:i + width])) for i in range(0, experts, width)))
    return tuple(loads)


@dataclass(frozen=True, slots=True)
class OperatorGraph:
    # Negative predecessors point to the zero-valued origin sentinel.
    edges: tuple
    remote: frozenset
    wire: tuple
    instructions: tuple = field(init=False, repr=False)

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
            wire = tuple((c.call_id[len(step_id):], c.pool_name, c.rank, c.kernel_spec.kind,
                          c.kernel_spec.hardware_id, c.kernel_spec.transfer)
                         for c in calls)
        return cls(tuple(edges), layout.remote, wire)

    def solve(self, prices):
        # Accumulate in native order with the same rounding as Detail.
        if self.remote:
            raise ValueError("ISL nodes require network completion callbacks")
        costs = prices + (0.,)
        end = [0.]
        append = end.append
        for op, a, b in self.instructions:
            left, right = end[a], end[b]
            append((left if left > right else right) + costs[op])
        return max(end)

    def bind(self, step_id, prices):
        from ..cell_compute import TimedCall, TimedPlan
        if not self.remote:
            return TimedPlan({}, (), None, dict(duration=self.solve(prices), offsets={}))

        ids = [step_id + c[0] for c in self.wire]
        # Dependencies include all serialized resources from the native graph.
        calls = {ids[i]: TimedCall(ids[i], pool, rank, kind, (), prices[i], hardware, transfer)
                 for i, (_, pool, rank, kind, hardware, transfer) in enumerate(self.wire)}
        keys = [(ids[i], occ) for i, _, _, _, occ, _ in self.edges]
        logical = tuple((keys[j], tuple(keys[k] for k in (a, b, *rest) if k >= 0), pos, None)
                        for j, (_, a, b, rest, _, pos) in enumerate(self.edges))
        return TimedPlan(calls, logical, None, {})


class OperatorPrograms:
    """Bounded, per-execution operator programs for the private Cell worker."""

    def __init__(self, execution, capacity=64):
        self.execution = execution
        self.stats = execution.fast_plans.stats
        self.entries = OrderedDict()
        self.capacity = capacity
        self.pending = None
        self.graphs = {}
        self.enabled = (not execution.host_launch_profiles and not execution.host_runtime_prepare_profiles
                        and execution._prediction_memo is not None and not execution.fresh_kernel_predictions)

    def key(self, step):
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
            routing = _expert_load(execution, schedule)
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
        if entry is None:
            self.pending = (step.schedule.step_id, key)
            self.stats["program_misses"] += 1
            return None
        self.entries.move_to_end(key)
        graph, prices = entry
        self.stats["program_hits"] += 1
        self.stats["operator_calls"] += len(graph.edges)
        self.stats["isl_plans" if graph.remote else "compact_plans"] += 1
        self.execution._executed_workloads += 1
        return graph.bind(step.schedule.step_id, prices)

    def observe(self, calls, layout, predictions):
        sample, self.pending = self.pending, None
        if sample is None:
            return
        step_id, key = sample
        if any(not c.call_id.startswith(step_id + ":") or
               (c.kernel_spec.transfer is not None and c.kernel_spec.transfer.traffic_matrix_bytes)
               for c in calls):
            return
        # Reuse topology independently of the service values. A new transfer
        # descriptor (including byte count) requires a different wire program.
        signature = (id(layout), tuple(c.kernel_spec.transfer for c in calls
                                      if c.kernel_spec.kind is KernelKind.COMMUNICATION)
                     if layout.remote else ())
        if signature not in self.graphs:
            if len(self.graphs) >= 8:
                self.graphs.clear()
            self.graphs[signature] = (layout, OperatorGraph.compile(calls, layout, step_id))
        _, graph = self.graphs[signature]
        prices = tuple(None if i in layout.remote else predictions[c.call_id].t_total_s
                       for i, c in enumerate(calls))
        self.entries[key] = graph, prices
        self.stats["operator_calls"] += len(layout.order)
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
