"""Rebind logical KV selections for mathematical single-token attention.

The native caller selects rows in a persistent cache arena. A new context
tile changes those selections, not the number of query rows or collective
payloads. Keep the native predictor, its typed readiness event and the
existing Fast tile key. Physical/page-based kernels still use full lowering.
"""
from collections import OrderedDict
from dataclasses import dataclass, replace

from src.kernel.kernel_spec import KernelKind
from src.kernel.memory_access import LogicalSelectionView
from src.serving.kernel_lowering.kernel_predict import _predict_with_memory
from astermind.engine.clock import ticks
from .decode_costs import DecodeGQA
from .native import pack


def _key(key):
    pool, rows, routing, ids = key
    if not rows or any(phase != "decode" or q != 1 for phase, rank, q, length in rows):
        return None
    # Preserve the original expert load on every shard and explicit
    # embedding IDs. Keep the shard order, not just the total row count.
    return pool, tuple(row[1] for row in rows), routing, ids


def _lengths(schedule):
    return tuple(r.computed_tokens + r.scheduled_tokens for r in schedule.requests)


@dataclass(slots=True)
class Attention:
    spec: object
    bindings: object
    positions: list
    formula: object = None

    def predict(self, lengths, execution):
        if self.formula is not None and min(lengths) >= 1 and len(lengths) == self.formula.queries:
            key = "gqa_formula_calls" if isinstance(self.formula, DecodeGQA) else "mla_formula_calls"
            execution.fast_plans.stats[key] += 1
            return self.formula.seconds(lengths)
        if self.spec.variant != "mla_decode":
            raise ValueError("query rows changed during context rebinding")
        spec = replace(self.spec, shape=dict(self.spec.shape, kv_len=max(lengths)),
                       attributes=dict(self.spec.attributes, kv_lens=lengths))
        binding = self.bindings
        # Only change the logical selection and its matching availability
        # event. Cache allocation, ordering and Q/O/LSE views stay intact.
        view = binding.views[1]
        selected = replace(view, shape=(sum(lengths), *view.shape[1:]))
        event_id = binding.input_ready[1].node_id
        events = tuple(replace(e, region=selected.region()) if e.event_id == event_id else e
                       for e in binding.events)
        updated = replace(binding, views=(binding.views[0], selected, *binding.views[2:]), events=events)
        hardware = execution.hardware_by_id[spec.hardware_id]
        service = _predict_with_memory(spec, hardware, execution.prediction_method, updated).t_total_s
        if execution.prediction_method in ("midlayer", "roofline"):
            from .decode_costs import DecodeMLA
            self.formula = DecodeMLA.build(spec, hardware, lengths, service)
        return service


class ContextPrograms:
    def __init__(self):
        self.profiles = OrderedDict()
        self.budgets = {}

    def decode_groups(self, key, graph):
        """Return only the certified single-query services of this graph."""
        if key is None:
            return None
        profile = self.profiles.get(_key(key))
        return profile[2] if profile is not None and profile[0] is graph else None

    def stable_span(self, key, entry, lengths, limit):
        """Extend only certified single-query operators across KV tiles."""
        identity = _key(key)
        profile = self.profiles.get(identity)
        graph, prices = entry
        if profile is None or graph is not profile[0]:
            return 0
        attention = profile[2]
        if any(g.formula is None or g.formula.queries != len(lengths) for g in attention):
            return 0
        if identity not in self.budgets:
            from .decode_costs import attention_budget
            self.budgets[identity] = attention_budget(graph, profile[1], attention)
        budget = self.budgets[identity]
        clock = ticks if graph.remote else float
        # For q=1 each demand term is monotone in sum(KV). Check both
        # endpoints against the actual stored vector, including its rounding.
        while limit >= 2:
            future = tuple(x + limit for x in lengths)
            if all(abs(clock(g.formula.seconds(xs))-prices[g.positions[0]]) <= budget
                   for g in attention for xs in (lengths, future)):
                return limit
            limit //= 2
        return 0

    def observe(self, key, schedule, calls, graph, prices, execution):
        identity = _key(key)
        if identity is None or identity in self.profiles:
            return
        profile = self.compile(key, schedule, calls, graph, prices, execution)
        if profile is None:
            return
        self.profiles[identity] = profile
        if len(self.profiles) > 32:
            removed, _ = self.profiles.popitem(last=False)
            self.budgets.pop(removed, None)
        return profile

    def compile(self, key, schedule, calls, graph, prices, execution, *, reprice_experts=False):
        """Verify all non-attention slots before separating KV from routing."""
        lengths = _lengths(schedule)
        groups = {}
        for i, call in enumerate(calls):
            spec = call.kernel_spec
            if spec.kind is KernelKind.FLASH_ATTN:
                attrs = spec.attributes
                standard = (spec.variant == "decode" and attrs.get("mathematical_program") == "gqa_softmax_v1"
                            and execution.fast_plans.programs.approximate_decode
                            and execution.prediction_method in ("midlayer", "roofline"))
                if ((not standard and (spec.variant != "mla_decode"
                                       or attrs.get("mathematical_program") != "bf16_mla_decode_softmax_v1"))
                        or spec.launch is not None
                        or tuple(attrs["kv_lens"]) != lengths or tuple(attrs["q_lens"]) != (1,)*len(lengths)
                        or spec.anonymous_l2_dirty_bytes):
                    return
                binding = call.memory_bindings
                cache = ("key", "value") if standard else ("compressed_kv",)
                if (binding is None or binding.read_views != ("query", *cache)
                        or len(binding.views) <= len(cache)
                        or any(not isinstance(view, LogicalSelectionView) or view.view_id != label
                               or view.parent_view_id is not None or view.shape[0] != sum(lengths)
                               for label, view in zip(cache, binding.views[1:]))):
                    return
                if standard and (call.source_launches is not None
                                 or spec.l2_execution_context.same_program_operand_replays):
                    return
                contract = execution._prediction_memo.contract_key(spec)
                group = groups.setdefault((spec.hardware_id, contract), Attention(spec, binding, []))
                if standard and not group.positions:
                    hardware = execution.hardware_by_id[spec.hardware_id]
                    try:
                        ref = _predict_with_memory(spec, hardware, execution.prediction_method, binding).t_total_s
                    except (NotImplementedError, ValueError):
                        return
                    group.formula = DecodeGQA.build(spec, hardware, lengths, ref)
                    if group.formula is None:
                        return
                if group.positions and prices[i] != prices[group.positions[0]]:
                    return
                group.positions.append(i)
            elif spec.kind is KernelKind.COMMUNICATION:
                if spec.transfer.operation not in ("send_recv", "all_reduce", "all_gather"):
                    return
            elif spec.kind is KernelKind.FUSED_MOE:
                if not key[2] or (not reprice_experts and spec.variant != "routed_experts"):
                    return
            elif spec.kind not in (KernelKind.VECTOR, KernelKind.GEMM, KernelKind.KV_CACHE):
                return
            elif "kv_lens" in spec.attributes or "kv_len" in spec.shape:
                return
        if not groups:
            return
        profile = graph, prices, tuple(groups.values())
        # Verify the entire vector, including native clock rounding and any
        # side-stream costs. Fall back if the source cannot be rebound.
        if self._bind(profile, lengths, execution) != prices:
            return
        return profile

    def refresh(self, profile, schedule, execution):
        """Refresh attention before substituting a different expert draw."""
        return self._bind(profile, _lengths(schedule), execution)

    @staticmethod
    def _bind(profile, lengths, execution):
        graph, base, groups = profile
        result = list(base)
        for group in groups:
            try:
                duration = group.predict(lengths, execution)
            except (NotImplementedError, ValueError):
                return None
            value = ticks(duration) if graph.remote else duration
            for i in group.positions:
                result[i] = value
        return tuple(result)

    def lookup(self, key, schedule, execution):
        identity = _key(key)
        profile = self.profiles.get(identity)
        if profile is None:
            return None
        values = self._bind(profile, _lengths(schedule), execution)
        if values is None:
            return None
        self.profiles.move_to_end(identity)
        graph = profile[0]
        return graph, pack(values) if graph.native is not None else values
