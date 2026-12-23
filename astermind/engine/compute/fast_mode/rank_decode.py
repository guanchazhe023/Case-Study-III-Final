"""Consecutive Decode for coordinated native schedulers.

Only a fixed ordered set of requests on the same replicas qualifies. Two
source traces must agree on the complete DAG, partition sizes, retained
inputs and non-routed services. Expert selection is performed on every
step, including padded and dummy rows declared by the actual source.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from types import SimpleNamespace

from src.kernel.kernel_spec import KernelKind
from .attention import ProjectionSlot, _shard_kernels
from .programs import _expert_load


def _history(execution, pool):
    """Retained values are immutable and scoped to one physical pool."""
    cache = execution._source_program_cache
    if cache.dspark_sources or cache.glm_mtp_legacy_states:
        return None
    states = []
    for index in (cache.qwen_legacy_inputs, cache.glm_legacy_inputs,
                  cache.kimi_input_history.states):
        for key, value in index.items():
            if getattr(value, "pool", None) is not pool or not hasattr(value, "step_ids"):
                return None
            states.append((index, key, value))
    return states


def _draw(programs, schedule, tokens):
    # The physical row count can exceed schedule.token_count due to
    # per-replica empty runs or model sequence padding.
    physical = SimpleNamespace(pool_name=schedule.pool_name, step_id=schedule.step_id,
                               token_count=tokens)
    counts = []
    _expert_load(programs.execution, physical, programs.routing_identity, counts)
    return counts


@dataclass(slots=True)
class _Observation:
    graph: object
    services: tuple
    contracts: tuple
    shards: tuple
    tokens: int
    retained: tuple
    certified: bool = False
    uses: int = 0
    slopes: tuple | None = None

    def reprice(self, programs, counts, *, advance=False):
        prices = list(self.services)
        remote = bool(self.graph.remote)
        if advance and self.slopes:
            delta = self.uses + 1
            for i, slope in self.slopes:
                prices[i] += slope*delta
        for stage, spec, slots in self.shards:
            if isinstance(spec, ProjectionSlot):
                value = spec.price(programs, counts[stage], remote)
            else:
                value = programs.experts.price_shard(spec, counts[stage], programs.execution, remote)
            for i in slots:
                prices[i] = value
        return tuple(prices)

    def agrees(self, other, programs, counts):
        if (self.uses or self.tokens != other.tokens or self.retained != other.retained
                or self.contracts != other.contracts or self.graph.edges != other.graph.edges
                or self.graph.remote != other.graph.remote or self.graph.wire != other.graph.wire):
            return False
        expected = self.reprice(programs, counts)
        slopes = []
        for i, (old, new) in enumerate(zip(expected, other.services, strict=True)):
            if old == new:
                continue
            if (old is None or new is None or old > new or new-old > .003*new
                    or self.contracts[i][3] in (KernelKind.FUSED_MOE, KernelKind.COMMUNICATION)):
                return False
            slopes.append((i, new-old))
        other.slopes = tuple(slopes)
        # A variable KV service needs a third trace witnessing the slope.
        # Fixed expert work is independently recomputed above.
        if slopes:
            if self.slopes is None or len(slopes) != len(self.slopes):
                return False
            for (j, before), (i, after) in zip(self.slopes, slopes, strict=True):
                if i != j or abs(before-after) > .0001*other.services[i]:
                    return False
        return True


class RankDecode:
    """One rolling witness per execution. Never stores a solved duration."""
    def __init__(self, execution):
        self.execution = execution
        self.programs = execution.fast_plans.programs
        self.stats = execution.fast_plans.stats
        self.reset()

    def reset(self):
        self.key = self.previous = self.last = self.pending = None

    def try_step(self, step):
        schedule = step.schedule
        rows = schedule.requests
        routing = self.execution.runtime_inputs.expert_routing
        pool = self.execution.deployment.worker_pools[schedule.pool_name]
        cfg = pool.parallel_plan.config
        if (not cfg.enable_expert_parallel or not self.execution.model.num_experts
                or self.execution.model.num_experts % cfg.expert_parallel_size
                or routing.source_kind != "explicit_assumption"
                or any(r.phase != "decode" or r.scheduled_tokens != 1
                       or r.computed_tokens < 128 for r in rows)):
            self.reset()
            return None
        # Never cross a KV tile. Cap horizontal prediction distance as
        # well, even for very long contexts.
        contexts = tuple(r.computed_tokens for r in rows)
        key = (schedule.pool_name, tuple((r.request_id, r.data_parallel_rank) for r in rows),
               tuple(k//32 for k in contexts), schedule.attention_kv_layout,
               step.embedding_token_ids, getattr(step, "embedding_token_source", None))
        if self.pending is not None or self.key != key or tuple(x+1 for x in self.last) != contexts:
            self.previous = None
        self.key, self.last, self.pending = key, contexts, schedule
        anchor = self.previous
        if not anchor or not anchor.certified or anchor.uses >= 14:
            return None
        states = _history(self.execution, pool)
        if states is None or tuple(replace(v, step_ids=()) for _, _, v in states) != anchor.retained:
            self.reset()
            return None
        if any(schedule.step_id in v.step_ids for _, _, v in states):
            self.reset()
            return None
        try:
            counts = _draw(self.programs, schedule, anchor.tokens)
            prices = anchor.reprice(self.programs, counts, advance=True)
        except (ValueError, NotImplementedError):
            self.previous = None
            return None
        timed = anchor.graph.bind(schedule.step_id, prices)
        for index, k, state in states:
            index[k] = replace(state, step_ids=state.step_ids + (schedule.step_id,))
        self.pending = None
        anchor.uses += 1
        self.stats["coordinated_decode_hits"] += 1
        self.stats["coordinated_shard_predictions"] += len(anchor.shards)
        self.stats["isl_plans" if anchor.graph.remote else "compact_plans"] += 1
        self.execution._executed_workloads += 1
        return timed

    def observe(self, graph, calls, prices):
        schedule, self.pending = self.pending, None
        if schedule is None:
            return
        last, self.previous = self.previous, None
        pool = self.execution.deployment.worker_pools[schedule.pool_name]
        states = _history(self.execution, pool)
        if states is None or any(not v.step_ids or v.step_ids[-1] != schedule.step_id for _, _, v in states):
            return
        stages = {r: s for s in range(pool.parallel_plan.config.pipeline_parallel_size)
                  for r in pool.physical_ranks_for_pipeline_stage(s)}
        groups = defaultdict(list)
        contracts = []
        tokens = None
        for i, c in enumerate(calls):
            spec = c.kernel_spec
            contracts.append((c.pool_name, c.rank, c.resource, spec.kind, spec.variant,
                              spec.hardware_id, spec.dtype, spec.transfer))
            if spec.kind is KernelKind.FUSED_MOE:
                shard = spec.attributes.get("expert_rank")
                n = spec.shape.get("tokens")
                if type(n) is not int or type(shard) is not int or (tokens is not None and tokens != n):
                    return
                tokens = n
                groups[stages[c.rank], shard, spec.variant, c.rank].append(i)
        if not groups:
            return
        counts = _draw(self.programs, schedule, tokens)
        self.programs.current_counts = counts
        shards = _shard_kernels(self.programs, calls, groups, prices, bool(graph.remote),
                                decode=True, fixed_partitions=True)
        if not shards:
            self.stats["coordinated_shard_fallbacks"] += 1
            return
        retained = tuple(replace(v, step_ids=()) for _, _, v in states)
        current = _Observation(graph, prices, tuple(contracts), shards, tokens, retained)
        if last is not None:
            try:
                current.certified = last.agrees(current, self.programs, counts)
            except (ValueError, NotImplementedError):
                pass
        self.previous = current
        self.stats["coordinated_decode_checks"] += 1
        if current.certified:
            self.stats["coordinated_decode_matches"] += 1
