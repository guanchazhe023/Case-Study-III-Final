"""Cell-local Fast compilation of native Uni3Sim plans. No batch prices are stored."""
from collections import Counter, OrderedDict
from dataclasses import dataclass
from time import perf_counter

from src.kernel.kernel_spec import KernelKind
from src.serving.execution import _metadata_collection_scope
from src.serving.kernel_lowering import execution_timeline as graph
from src.serving.kernel_lowering import kernel_predict as kernel
from src.serving.kernel_lowering.attention_memory_bindings import (
    _FA3SourceCallContext, fa3_plan_call_groups, predict_fa3_plan_call,
)
from src.serving.kernel_lowering.kernel_plan import hardware_for_call


def _spans_satellites(call, owners):
    spec = call.kernel_spec
    if spec.kind is not KernelKind.COMMUNICATION:
        return False
    transfer = spec.transfer
    ranks = ((transfer.source_rank, transfer.destination_rank)
             if transfer.operation == "send_recv" else transfer.participants)
    return len({owners[call.pool_name, r] for r in ranks}) > 1


@dataclass(frozen=True, slots=True)
class Layout:
    """Compiled slots use positions, never a previous step's call IDs or tensors."""
    remote: frozenset
    order: tuple
    groups: tuple

    @classmethod
    def compile(cls, plan, calls, owners, execution):
        positions = {c.call_id: i for i, c in enumerate(calls)}
        resources = tuple(graph.call_reserved_resource_ids(c) for c in calls)
        if owners:
            # The summary path omits per-call record creation and its placement lookup.
            missing = {(c.pool_name, c.rank) for c in calls}.difference(owners)
            if missing:
                raise KeyError(f"Missing Cell placements: {sorted(missing)}")
        split = len(set(owners.values())) > 1
        remote = frozenset(i for i, c in enumerate(calls) if split and _spans_satellites(c, owners))
        # Candidate classes only. Recheck current contracts before sharing work.
        candidates = {}
        memo = execution._prediction_memo
        for i, c in enumerate(calls):
            if c.memory_bindings is None and i not in remote:
                key = (c.kernel_spec.hardware_id, memo.contract_key(c.kernel_spec))
                candidates.setdefault(key, []).append(i)

        # Expand repeats once, including feedback edges and all resource predecessors.
        slots, last, order = {}, {}, []
        inputs = graph._plan_schedule_inputs(plan)
        for key, deps, position, _ in graph._logical_schedule(plan, *inputs):
            index = positions[key[0]]
            parents = {slots[d] for d in deps}
            slot = len(order)
            for resource in resources[index]:
                if resource in last:
                    parents.add(last[resource])
                last[resource] = slot
            slots[key] = slot
            order.append((index, key[1], tuple(sorted(parents)), position))
        if len(order) != plan.logical_call_count:
            raise RuntimeError("Fast schedule lost a native occurrence")
        return cls(remote, tuple(order), tuple(tuple(g) for g in candidates.values()))

    def live_schedule(self, calls):
        """Bind graph edges to current IDs. ISL service is still scheduled live."""
        keys = [(calls[i].call_id, occurrence) for i, occurrence, _, _ in self.order]
        return tuple((key, tuple(keys[p] for p in parents), position, None)
                     for key, (_, _, parents, position) in zip(keys, self.order, strict=True))

    def solve(self, calls, predictions, summary):
        """Device-only, exclusive resources. Keep native float addition order."""
        durations = tuple(predictions[c.call_id].t_total_s for c in calls)
        ends = []
        offsets = {}
        for index, occurrence, parents, _ in self.order:
            start = max(map(ends.__getitem__, parents), default=0.0)
            end = start + durations[index]
            ends.append(end)
            if not summary:
                offsets[calls[index].call_id, occurrence] = start, end
        return dict(duration=max(ends), offsets=offsets)


class FastPlans:
    """One bounded set of templates per execution, shared only within one Cell."""
    def __init__(self, capacity=4):
        self.templates = OrderedDict()
        self.capacity = capacity
        self.stats = Counter()
        # Private calibration already stores scalar per-operator services.
        # Retain only a small working set of the unbound native contracts.
        self.calibration = kernel.KernelPredictionMemo(max_entries=256)

    def bind(self, plan, execution, owners):
        calls = plan.topological_order()
        # IDs include the scheduler step. Uni3Sim normalizes only the common
        # prefix. Include extra fields that affect endpoint or MEMCPY resources.
        structure = graph._plan_structure_key(calls, plan.block_repeats, graph._common_id_prefix(plan))
        endpoints = tuple((t.destination_hardware_id, t.algorithm, t.direction)
                          for c in calls if (t := c.kernel_spec.transfer) is not None)
        key = (structure, endpoints, tuple(sorted(owners.items())),
               bytes(c.memory_bindings is not None for c in calls))
        layout = self.templates.get(key)
        if layout is None:
            layout = Layout.compile(plan, calls, owners, execution)
            self.templates[key] = layout
            if len(self.templates) > self.capacity:
                self.templates.popitem(last=False)
            self.stats["plan_builds"] += 1
        else:
            self.templates.move_to_end(key)
            self.stats["plan_hits"] += 1
        return calls, layout

    @kernel.memory_prediction_source_scope()
    def price(self, execution, calls, layout, plan, external, *, sample=False):
        """Use the original source-aware predictors, including FA3 validation."""
        started = perf_counter()
        memo = self.calibration if sample else execution._prediction_memo
        # A source binding may own a very large memory-access tree, unique to
        # this one calibration. Evaluate it directly, dropping the tree instead
        # of freezing it as a second persistent lookup key.
        predict_bound = kernel._predict_with_memory if sample else memo.predict
        method = execution.prediction_method
        hardware = execution.hardware_by_id
        context = _FA3SourceCallContext(calls)
        fa3 = fa3_plan_call_groups(calls, source_context=context)
        predictions = {}
        # A calibration sample is local to this actual schedule. Only collapse
        # source identities for repeated operator geometry on the same rank.
        # FA3 service depends on its companion kernels as well as the main spec.
        samples = {}
        for c in calls:
            name = c.call_id
            if name in external:
                predictions[name] = c.kernel_spec.transfer
                continue
            if name not in fa3 and c.memory_bindings is None:
                continue
            if sample and c.kernel_spec.kind is not KernelKind.COMMUNICATION:
                companions = tuple(memo.contract_key(node.kernel_spec) for node in fa3[name]) if name in fa3 else ()
                signature = (c.pool_name, c.rank, c.resource, type(c.memory_bindings),
                             memo.contract_key(c.kernel_spec), companions)
                if signature in samples:
                    predictions[name] = samples[signature]
                    self.stats["sampled_operators"] += 1
                    continue
            else:
                signature = None
            if name in fa3:
                predictions[name] = predict_fa3_plan_call(
                    c, fa3[name], hardware_for_call(c, hardware), method,
                    predict_bound, source_calls=context)
            elif c.memory_bindings is not None:
                predictions[name] = predict_bound(
                    c.kernel_spec, hardware_for_call(c, hardware), method,
                    memory_bindings=c.memory_bindings)
            if signature is not None:
                samples[signature] = predictions[name]

        # Different dynamic shapes can split a previous group. A valid but
        # newly mergeable pair may stay separate; the native memo still applies.
        for group in layout.groups:
            leader = None
            for i in group:
                c = calls[i]
                if c.call_id in predictions:
                    continue
                spec = c.kernel_spec
                if leader is not None and (spec is leader or memo.contract_key(spec) == contract):
                    predictions[c.call_id] = value
                    self.stats["grouped_calls"] += 1
                    continue
                current = memo.contract_key(spec)
                result = memo.predict(spec, hardware_for_call(c, hardware), method, contract_key=current)
                predictions[c.call_id] = result
                if leader is None:
                    leader, contract, value = spec, current, result
        if len(predictions) != len(calls):
            raise RuntimeError("Fast plan did not price every call")
        predictions = execution._add_side_stream_fork_node_boundary(
            plan, predictions, external=bool(external), external_ids=external)
        execution._phase_wall_time_s["kernel_prediction"] += perf_counter() - started
        execution._executed_workloads += 1
        return predictions

    @_metadata_collection_scope()
    def evaluate(self, plan, execution, owners, *, summary, batch_state=None):
        if (execution.host_launch_profiles or execution.host_runtime_prepare_profiles
                or execution._prediction_memo is None or execution.fresh_kernel_predictions
                or any((c.kernel_spec.transfer is not None and c.kernel_spec.transfer.traffic_matrix_bytes)
                       or kernel._bound_fp8_source_call(c, execution.prediction_method)
                       for c in plan.calls)):
            self.stats["fallbacks"] += 1
            return None
        calls, layout = self.bind(plan, execution, owners)
        external = {calls[i].call_id for i in layout.remote}
        predictions = self.price(execution, calls, layout, plan, external,
                                 sample=summary and self.programs.pending is not None)
        if external:
            sample = self.programs.observe(calls, layout, predictions) if summary else None
            self.stats["isl_plans"] += 1
            if summary and batch_state is not None:
                if sample is not None and batch_state.get("project_first") and sample[0].ordered_transfers():
                    compiled, services = sample
                    batch_state["first_plan"] = compiled.bind(batch_state["step"], services)
                else:
                    batch_state["fast_schedule"] = layout.live_schedule(calls)
            return predictions, external, {}
        if any(graph._call_bandwidth_services(c, predictions[c.call_id]) is not None for c in calls):
            # Fractional services require the native capacity calendar.
            self.stats["calendar_plans"] += 1
            return predictions, external, None
        if summary:
            self.programs.observe(calls, layout, predictions)
        self.stats["compact_plans"] += 1
        return predictions, external, layout.solve(calls, predictions, summary)
