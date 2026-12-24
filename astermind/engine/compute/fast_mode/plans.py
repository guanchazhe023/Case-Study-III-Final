"""Cell-local Fast compilation of native Uni3Sim plans. No batch prices are stored."""
from collections import Counter, OrderedDict
from dataclasses import dataclass
from time import perf_counter

from src.kernel.kernel_spec import KernelKind
from src.kernel.memory_access_builder import (
    ElementwiseBindings, MemoryBindings, bound_prediction_memory_program,
    prediction_memory_numeric_projection, prediction_memory_program_reuse,
)
from src.serving.execution import _metadata_collection_scope
from src.serving.kernel_lowering import execution_timeline as graph
from src.serving.kernel_lowering import kernel_predict as kernel
from src.serving.kernel_lowering.attention_memory_bindings import (
    _FA3SourceCallContext, fa3_plan_call_groups, predict_fa3_plan_call,
)
from src.serving.kernel_lowering.kernel_plan import hardware_for_call


def _bound_price(call, device, method, prices, stats):
    """Reuse a declared numerical projection within this one sampled plan.

    A local address, rank or launch name alone says nothing about traffic.
    Validate the actual caller's source first. Only projections declared by
    the native memory model may share timing across otherwise independent
    ranks. Transfers, readiness, storage and the graph remain rank-local.
    """
    spec, bindings = call.kernel_spec, call.memory_bindings
    with prediction_memory_program_reuse():
        try:
            program = bound_prediction_memory_program(spec, device, bindings, method)
            projection = prediction_memory_numeric_projection(spec, device, program)
            key = None if projection is None else (
                id(device), method, kernel._contract_cache_key(spec),
                kernel.freeze_contract_value(projection))
        except (NotImplementedError, TypeError, ValueError):
            # Unsupported projections never bypass normal caller validation.
            key = None
        if key is not None and key in prices:
            stats["bound_projection_hits"] += 1
            return prices[key]
        result = kernel._predict_with_memory(spec, device, method, memory_bindings=bindings)
        if key is not None:
            prices[key] = result
            stats["bound_projection_samples"] += 1
        return result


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
        # The offline Engine can own an entire plan when the scheduler
        # needs several ranks. Opt in independently of cross-step templates.
        self.sample_full_plan = False
        self.coordinated = None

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
        # Samples live only for this plan. Bound operands stay rank-local.
        # For a completely unbound launch group the device and the exact
        # ordered specs determine the cost. Still validate each caller before
        # sharing the numerical prediction across ranks.
        samples = {}
        unbound = {}
        projected = {}

        def price_unbound(spec, device, method, *, memory_bindings):
            if memory_bindings is not None:
                return predict_bound(spec, device, method, memory_bindings=memory_bindings)
            key = (id(device), method, kernel._contract_cache_key(spec), group_specs)
            if key not in unbound:
                unbound[key] = predict_bound(spec, device, method, memory_bindings=None)
            else:
                self.stats["unbound_group_reuses"] += 1
            return unbound[key]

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
                device = hardware_for_call(c, hardware)
                stages = fa3[name]
                evaluator = predict_bound
                if signature is not None and all(s.memory_bindings is None for s in stages):
                    group_specs = tuple(kernel._contract_cache_key(s.kernel_spec) for s in stages)
                    evaluator = price_unbound
                predictions[name] = predict_fa3_plan_call(
                    c, stages, device, method,
                    evaluator, source_calls=context)
            elif c.memory_bindings is not None:
                spec = c.kernel_spec
                device = hardware_for_call(c, hardware)
                # A full native plan can reuse the same validated scalar
                # projection as a sampled plan. Each distinct caller still
                # goes through the native application and memory checks.
                if (method == "midlayer" and spec.launch is not None
                        and spec.kind in (KernelKind.GEMM, KernelKind.VECTOR)
                        and type(c.memory_bindings) in (MemoryBindings, ElementwiseBindings)
                        and c.source_launches is None and not spec.anonymous_l2_dirty_bytes
                        and not spec.l2_execution_context.same_program_operand_replays):
                    predictions[name] = _bound_price(c, device, method, projected, self.stats)
                else:
                    predictions[name] = predict_bound(spec, device, method, memory_bindings=c.memory_bindings)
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
                device = hardware_for_call(c, hardware)
                predictions[c.call_id] = memo.predict(spec, device, method, contract_key=current)
                if leader is None:
                    leader, contract, value = spec, current, predictions[c.call_id]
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
        # A missing reusable program precludes cross-batch extrapolation,
        # but an equivalent launch on the same rank in this step is still
        # a candidate. Never coalesce network calls or occurrences in the DAG.
        sampling = self.sample_full_plan or (summary and self.programs.pending is not None)
        predictions = self.price(execution, calls, layout, plan, external, sample=sampling)
        if external:
            if self.coordinated is not None:
                self.coordinated.observe(calls, layout, predictions)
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
        if self.coordinated is not None:
            self.coordinated.observe(calls, layout, predictions)
        self.stats["compact_plans"] += 1
        return predictions, external, layout.solve(calls, predictions, summary)
