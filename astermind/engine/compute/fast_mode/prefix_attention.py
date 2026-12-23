"""Re-select noncausal attention launches for the current cached prompt.

The unbound stages have to reproduce all the seed prices, including the
metadata preparation and the optional reduction. A change in node count
requires another graph. The source split count itself may change.
"""
from dataclasses import dataclass, field
from math import isclose

from src.kernel.kernel_spec import KernelKind
from src.serving.kernel_lowering.kernel_predict import _predict_with_memory


@dataclass(slots=True)
class PrefixAttention:
    spec: object
    slots: tuple
    layout: tuple
    measured: dict = field(default_factory=dict)

    def prices(self, execution, inputs):
        spec = self.spec
        device = execution.hardware_by_id[spec.hardware_id]
        qs = tuple(q for q, _, prompt in inputs if prompt)
        ks = tuple(k for _, k, prompt in inputs if prompt)
        if not qs or not min(ks):
            return None
        key = qs, ks
        if key in self.measured:
            execution.fast_plans.stats["prefix_attention_exact_hits"] += 1
            return self.measured[key]
        attrs = dict(spec.attributes, q_lens=qs, kv_lens=ks)
        shape = dict(spec.shape, batch=len(qs), q_len=max(qs), kv_len=max(ks))
        try:
            parts = device.fa3_mla_forward_specs(
                shape, spec.dtype, spec.variant, attrs, scheduler_metadata_precomputed=False)
            if tuple((p.variant, p.launch.algorithm) for p in parts) != self.layout:
                return None
            # First iteration still witnesses the full native seed. Later
            # calls preserve its public source and reselect every launch.
            context = None
            if self.measured and execution.prediction_method == "midlayer":
                from .fa3_stages import stages_for
                context = stages_for(execution).context
            values = tuple(((context(p, device) if context else None) or _predict_with_memory(
                p, device, execution.prediction_method, None)).t_total_s for p in parts)
            if len(self.measured) >= 16:
                self.measured.pop(next(iter(self.measured)))
            self.measured[key] = values
            return values
        except (KeyError, NotImplementedError, ValueError):
            return None


def prefix_stages(execution, calls, predictions, inputs):
    """Bind only a complete, measured prepare/main[/combine] dependency chain."""
    targets = {}
    for c in calls:
        spec = c.kernel_spec
        if (spec.kind is KernelKind.FLASH_ATTN and spec.variant == "mla_prefill"
                and spec.launch is not None and spec.attributes.get("causal") is False):
            targets[c.call_id] = c
    if not targets:
        return (), ()
    qs = tuple(q for q, _, prompt in inputs if prompt)
    ks = tuple(k for _, k, prompt in inputs if prompt)
    records, positions, reductions = {}, {}, {}
    for i, c in enumerate(calls):
        if c.kernel_spec.variant not in ("fa3_prepare_varlen", "mla_prefill", "combine"):
            continue
        records[c.call_id] = c
        positions.setdefault(c.call_id, []).append(i)
        if c.kernel_spec.variant == "combine":
            for dependency in c.dependencies:
                if dependency in targets:
                    reductions[dependency] = c
    groups = {}
    used = set()
    for name, call in targets.items():
        spec = call.kernel_spec
        if (spec.attributes.get("q_lens") != qs or spec.attributes.get("kv_lens") != ks
                or spec.attributes.get("full_cuda_graphs") or "graph_logical_tokens" in spec.attributes):
            return None
        meta = [records[d] for d in call.dependencies
                if d in records and records[d].kernel_spec.variant == "fa3_prepare_varlen"]
        if len(meta) != 1:
            return None
        chain = (*meta, call, reductions[name]) if name in reductions else (*meta, call)
        if any(s.rank != call.rank or s.kernel_spec.launch is None
               or s.kernel_spec.anonymous_l2_dirty_bytes
               or s.kernel_spec.l2_execution_context.same_program_operand_replays
               or len(positions[s.call_id]) != len(positions[name]) for s in chain):
            return None
        layout = tuple((s.kernel_spec.variant, s.kernel_spec.launch.algorithm) for s in chain)
        key = execution.fast_plans.calibration.contract_key(spec), layout
        if key not in groups:
            service = PrefixAttention(spec, tuple([] for _ in chain), layout)
            prices = service.prices(execution, inputs)
            if prices is None:
                return None
            groups[key] = service, prices
        service, prices = groups[key]
        for stage, price, slots in zip(chain, prices, service.slots, strict=True):
            if not isclose(price, predictions[stage.call_id].t_total_s, rel_tol=1e-7):
                return None
            slots.extend(positions[stage.call_id])
            used.update(positions[stage.call_id])
    return tuple(s for s, _ in groups.values()), used
