"""Cell-local full DAGs with per-step pricing of representative layers.

The first native plan fixes every logical occurrence, device dependency and
transfer slot. Only the trace used to obtain current *service inputs* is
shortened. No layer is removed from the execution timeline.
"""
from dataclasses import dataclass, replace
from itertools import groupby
import re

from src.serving.kernel_lowering.execution_timeline import (
    _call_bandwidth_services, _plan_structure_key, _transfer_structure_key, call_reserved_resource_ids,
)
from src.serving.kernel_lowering.kernel_predict import _bound_fp8_source_call
from src.serving.workload.traced_forward import trace_layer_inputs
from .live import clock_services


_LAYER = re.compile(r"(?<=:)layer-(\d+)(?=:)")


def _contract(call):
    spec = call.kernel_spec
    op = spec.transfer
    wire = None if op is None else (
        _transfer_structure_key(op), op.algorithm, op.direction, op.destination_hardware_id,
        op.backend, bool(op.partition_bytes), bool(op.traffic_matrix_bytes))
    return (call.pool_name, call.rank, call.resource, spec.hardware_id, spec.kind, spec.variant,
            spec.dtype, getattr(spec.launch, "algorithm", None), type(call.memory_bindings), wire,
            "local_tokens_per_expert" in spec.attributes)


def _prefill_variant(programs, step, lengths):
    """Classify prefix-aware templates. Partial queries must not train the
    fresh-prompt service interpolator. A cached prefix can add attention
    kernels, so learn that topology separately for each phase.
    """
    if (not programs.approximate_prefill or
            getattr(step, "embedding_token_source", None) != "vllm_length_only_simulation"):
        return None
    emitted = getattr(step, "generated_tokens", None)
    rows = step.schedule.requests
    if emitted is None or len(rows) != len(lengths):
        return None
    mixed = context = partial = False
    for row, prompt in zip(rows, lengths, strict=True):
        if row.phase == "decode" and row.scheduled_tokens == 1:
            mixed = True
            continue
        # A one-token query can take the decode kernel path. Preserve
        # normal lowering for ambiguous or nonstandard schedules.
        if row.phase != "prefill" or row.scheduled_tokens <= 1:
            return None
        end = row.computed_tokens + row.scheduled_tokens
        if end > prompt or emitted.get(row.request_id) != int(end == prompt):
            return None
        context |= row.computed_tokens > 0
        partial |= end < prompt
    if not (context or partial):
        return None
    phase = "mixed" if mixed else "prefill"
    return phase + "_context" if context else phase


def _phase(programs, step, lengths):
    if programs.pending is None:
        return None
    if programs.reuse.current is None:
        return _prefill_variant(programs, step, lengths)
    family, _, lengths = programs.reuse.current
    # A single row may use a different logits graph. Give it a separate
    # template so context changes need not rebuild every decoder layer.
    return "single_decode" if family[1] == "decode" and len(lengths) == 1 else family[1]


@dataclass(slots=True)
class LayerPattern:
    """Cross-layer dependencies from a full trace; no kernel times or KV data."""
    pool: str
    mapping: tuple
    runs: tuple
    incoming: dict
    compact: dict
    terminal: "LayerPattern | None" = None

    @staticmethod
    def layer(name):
        match = _LAYER.search(name)
        return int(match[1]) if match else None

    @classmethod
    def read(cls, schedule, calls, layout, mapping, slots, names):
        # Interleaved layers and native block repeats need their own scheduler.
        if any(i != n or rep != -1 or pos != n
               for n, (i, rep, _, pos) in enumerate(layout.order)):
            return None
        runs = tuple(k for k, _ in groupby(map(cls.layer, names)))
        if tuple(k for k in runs if k is not None) != tuple(range(len(mapping))):
            return None
        translated = dict(zip(names, slots, strict=True))
        # Short traces wire a stage output to the last layer *present*,
        # which need not represent the original terminal layer. Keep this
        # projection separate from the full graph's real dependencies.
        kept = frozenset(mapping)
        previous = []
        for i in range(len(mapping)):
            previous.append(i if i in kept else previous[-1])

        def projected(parent, layer):
            source = cls.layer(parent)
            if source is not None and source not in kept and (layer is None or source == layer-1):
                candidate = _LAYER.sub(f"layer-{previous[source]}", parent)
                if candidate in translated:
                    return candidate
            return translated[parent]

        incoming, compact = {}, {}
        for c, name, slot in zip(calls, names, slots, strict=True):
            layer = cls.layer(name)
            deps = tuple(d[len(schedule.step_id):] for d in c.dependencies
                         if cls.layer(d) != layer)
            if deps:
                incoming[name] = deps
                if name == slot:
                    compact[name] = (_contract(c), frozenset(projected(d, layer) for d in deps))
        return cls(schedule.pool_name, tuple(mapping), runs, incoming, compact)

    def with_terminal_layers(self, stages, contracts):
        """Project the same verified full DAG onto stage-ending producers.

        A compact forward may require the original last layer of a stage
        even when its service is identical to an earlier layer. Preserve
        the real producer names and recompute just the cross-layer edges
        for that cut. The new trace still has to prove every boundary.
        """
        mapping = tuple(i if i + 1 == len(stages) or stages[i] != stages[i+1] else rep
                        for i, rep in enumerate(self.mapping))
        if mapping == self.mapping:
            return None
        previous = []
        for i, rep in enumerate(mapping):
            previous.append(i if i == rep else previous[-1])

        def project(parent, consumer):
            i = self.layer(parent)
            if i is None or i == mapping[i]:
                return parent
            if consumer is None or i + 1 == consumer:
                nearest = _LAYER.sub(f"layer-{previous[i]}", parent)
                if nearest in contracts:
                    return nearest
            return _LAYER.sub(f"layer-{mapping[i]}", parent)

        compact = {}
        for name, deps in self.incoming.items():
            layer = self.layer(name)
            if layer is None or layer == mapping[layer]:
                compact[name] = contracts[name], frozenset(project(d, layer) for d in deps)
        return LayerPattern(self.pool, mapping, self.runs, self.incoming, compact)

    def expand(self, execution, step, prepared, owners):
        """Substitute current layer bodies only when every boundary still matches."""
        from .programs import OperatorGraph
        layers = frozenset(self.mapping)
        if prepared.block_repeats or step.schedule.pool_name != self.pool:
            return None
        calls, layout = execution.fast_plans.bind(prepared, execution, owners)
        prefix = step.schedule.step_id
        chunks, boundary, contracts = {}, {}, {}
        order = []
        for i, c in enumerate(calls):
            if not c.call_id.startswith(prefix + ":"):
                return None
            name = c.call_id[len(prefix):]
            layer = self.layer(name)
            if not order or order[-1] != layer:
                order.append(layer)
            internal, external = [], []
            for dep in c.dependencies:
                target = dep[len(prefix):]
                (internal if self.layer(target) == layer else external).append(target)
            contracts[name] = _contract(c)
            if external:
                boundary[name] = (contracts[name], frozenset(external))
            chunks.setdefault(len(order)-1, []).append(
                (name, tuple(internal), call_reserved_resource_ids(c), i in layout.remote, c))
        if tuple(order) != tuple(k for k in self.runs if k is None or k in layers):
            return None
        incoming = self.incoming
        if boundary != self.compact:
            incoming = self._remap_boundary(boundary, contracts)
            if incoming is None:
                for other in execution.fast_plans.programs.phase_plans.alternatives:
                    if (other is not self and other.mapping == self.mapping
                            and other.runs == self.runs and other.pool == self.pool):
                        incoming = (other.incoming if boundary == other.compact else
                                    other._remap_boundary(boundary, contracts))
                        if incoming is not None:
                            break
            if incoming is None:
                return None
        # Keep the current within-layer order. Restore the original edges at
        # each boundary, then reapply per-device serialization in that order.
        groups = {k: chunks[i] for i, k in enumerate(order) if k is not None}
        outer = iter(chunks[i] for i, k in enumerate(order) if k is None)
        ids, slots, edges, wire = [], [], [], []
        index, last, remote = {}, {}, set()
        for layer in self.runs:
            group = next(outer) if layer is None else groups[self.mapping[layer]]
            for slot, deps, resources, external, c in group:
                name = slot
                if layer is not None and layer != self.mapping[layer]:
                    name = _LAYER.sub(f"layer-{layer}", slot)
                    deps = tuple(_LAYER.sub(f"layer-{layer}", d) for d in deps)
                parents = {index.get(d) for d in deps + incoming.get(name, ())}
                if None in parents or name in index:
                    return None
                pos = len(ids)
                for resource in resources:
                    if resource in last:
                        parents.add(last[resource])
                    last[resource] = pos
                ordered = sorted(parents)
                edges.append((pos, ordered[0] if ordered else -1, ordered[1] if len(ordered) > 1 else -1,
                              tuple(ordered[2:]), -1, pos))
                if external:
                    remote.add(pos)
                    wire.append((pos, name, c.pool_name, c.rank, c.kernel_spec.kind,
                                 c.kernel_spec.hardware_id, c.kernel_spec.transfer))
                ids.append(name)
                slots.append(slot)
                index[name] = pos
        if not incoming.keys() <= index.keys():
            return None
        graph = OperatorGraph(tuple(edges), frozenset(remote), tuple(wire))
        return PhasePlan(graph, layers, tuple(slots), contracts, tuple(ids), ())

    def _remap_boundary(self, boundary, contracts):
        """Translate phase-qualified names only for isomorphic layer edges.

        The consumer can change its local launch (e.g. paged attention).
        Every producer and consumer must still be present on the same rank
        with the same resource, kernel kind, dtype and transfer contract.
        No ambiguous aliases, new edges or old service costs are accepted.
        """
        from src.kernel.kernel_spec import KernelKind
        from src.kernel.memory_access_builder import ElementwiseBindings

        def role(name):
            return name.replace(":prefill:", ":").replace(":decode:", ":")

        def topology(edge):
            contract, parents = edge
            # Variant and launch are re-selected by this trace. They are
            # part of the rebuilt PhasePlan, not inherited dependencies.
            # A split/unsplit attention consumer can bind the output
            # explicitly or have the source group own that binding. This
            # affects pricing, not the dependency on shared metadata.
            # Keep both the producer IDs and the consuming rank/resource.
            # expand() installs the *new* full contracts and bind() then
            # validates and prices the actual launches and their bindings.
            tail = contract[8:]
            if (contract[4] is KernelKind.FLASH_ATTN and contract[9] is None
                    and contract[8] in (type(None), ElementwiseBindings)):
                tail = contract[9:]
            return (contract[:5], contract[6], tail,
                    tuple(sorted(role(p) for p in parents)))

        if len(self.compact) != len(boundary):
            return None
        roles = {role(name): name for name in contracts}
        if len(roles) != len(contracts):
            return None
        expected = {role(n): topology(e) for n, e in self.compact.items()}
        if (len(expected) != len(boundary)
                or expected != {role(n): topology(e) for n, e in boundary.items()}):
            return self._numbered_ports(boundary, contracts)

        def translate(name):
            layer = self.layer(name)
            if layer is None:
                return roles[role(name)]
            slot = _LAYER.sub(f"layer-{self.mapping[layer]}", name)
            return _LAYER.sub(f"layer-{layer}", roles[role(slot)])

        try:
            updated = {translate(n): tuple(map(translate, deps)) for n, deps in self.incoming.items()}
        except KeyError:
            return None
        return updated if len(updated) == len(self.incoming) else None

    def _numbered_ports(self, boundary, contracts):
        """A launch split can change the ordinal of an edge endpoint.

        Learn a one-to-one substitution only from the current cross-layer
        edges. Neither a matching name inside a layer nor the presence of
        another kernel of the same kind suffices. All logical edges, ranks,
        activation dependencies and transfer contracts must still match.
        """
        def ports(edges):
            names, shape = {}, {}

            def port(name, producer):
                stem, _, suffix = name.rpartition(":")
                key = (producer, stem if suffix.isdecimal() else name)
                if names.setdefault(key, name) != name:
                    raise ValueError("ambiguous boundary ordinal")
                return key

            for name, (contract, parents) in edges.items():
                shape[port(name, False)] = (contract[:5], contract[6], contract[9:],
                                            frozenset(port(p, True) for p in parents))
            return names, shape

        try:
            old, expected = ports(self.compact)
            new, actual = ports(boundary)
        except ValueError:
            return None
        if expected != actual or old.keys() != new.keys() or old == new:
            return None
        aliases = {}
        for key, old_name in old.items():
            layer = self.layer(old_name)
            source = old_name if layer is None else _LAYER.sub("layer-0", old_name)
            target = new[key] if layer is None else _LAYER.sub("layer-0", new[key])
            if aliases.setdefault(source, target) != target:
                return None

        def translate(name):
            layer = self.layer(name)
            if layer is None:
                result = aliases.get(name, name)
                check = result
            else:
                source = _LAYER.sub("layer-0", name)
                target = aliases.get(source, source)
                check = _LAYER.sub(f"layer-{self.mapping[layer]}", target)
                result = _LAYER.sub(f"layer-{layer}", target)
            if check not in contracts:
                raise KeyError(check)
            return result

        try:
            updated = {translate(n): tuple(map(translate, deps)) for n, deps in self.incoming.items()}
        except KeyError:
            return None
        return updated if len(updated) == len(self.incoming) else None


@dataclass(slots=True)
class PhasePlan:
    graph: object
    layers: frozenset | None
    slots: tuple
    contracts: dict
    call_ids: tuple
    order: tuple
    structure: tuple | None = None
    service_signature: bytes | None = None

    @classmethod
    def compile(cls, execution, schedule, graph, calls, layout, predictions, *,
                decode=False, retain_stage_ends=False, record_pattern=True):
        pool = execution.deployment.worker_pools[schedule.pool_name]
        prefix = len(schedule.step_id)
        names = tuple(c.call_id[prefix:] for c in calls)
        signatures = tuple(map(_contract, calls))
        contracts = dict(zip(names, signatures, strict=True))
        if len(contracts) != len(calls):
            return None
        # Preserve native repeat blocks, including their feedback edges.
        # They already describe multiple layers with one set of inputs.
        native = cls(graph, None, names, contracts, names, layout.order)
        stages = pool.parallel_plan.layer_to_pipeline_stage
        if len(graph.edges) != len(calls) or not stages:
            return native
        # Infer layer types from actual ranked calls, kernel contracts and
        # measured services. No architecture, chip or parallelism whitelist.
        groups = [{} for _ in stages]
        matches = tuple(_LAYER.search(name) for name in names)
        for i, match in enumerate(matches):
            if not match:
                continue
            layer = int(match[1])
            if layer >= len(groups):
                return native
            role = names[i][:match.start(1)], names[i][match.end(1):]
            call = calls[i]
            price = predictions[call.call_id]
            value = price if i in graph.remote else price.t_total_s
            groups[layer][role] = (signatures[i], execution._prediction_memo.contract_key(call.kernel_spec), value)
        if not all(groups):
            return native
        representatives = {}
        mapping = []
        for i, group in enumerate(groups):
            # Some source traces require the real final producer before
            # each pipeline transfer, even with identical layer bodies.
            # Preserve those identities only after a compact trace fails.
            frontier = retain_stage_ends and (i+1 == len(stages) or stages[i+1] != stages[i])
            key = stages[i], frontier, frozenset(group.items())
            mapping.append(representatives.setdefault(key, i))
        if len(mapping) == len(representatives):
            return native
        slots = tuple(name if not m else
                      name[:m.start(1)] + str(mapping[int(m[1])]) + name[m.end(1):]
                      for name, m in zip(names, matches, strict=True))
        if record_pattern:
            phases = execution.fast_plans.programs.phase_plans
            pattern = LayerPattern.read(schedule, calls, layout, mapping, slots, names)
            if pattern is not None and not retain_stage_ends and stages[0] != stages[-1]:
                pattern.terminal = pattern.with_terminal_layers(stages, contracts)
            if pattern is not None and not any(
                    p.mapping == pattern.mapping and p.compact == pattern.compact
                    for p in phases.alternatives):
                phases.alternatives.append(pattern)
                del phases.alternatives[:-6]
            if decode:
                if phases.decode_pattern is None:
                    phases.decode_pattern = pattern
            elif phases.pattern is None:
                phases.pattern = pattern
        return cls(graph, frozenset(mapping), slots, {s: contracts[s] for s in slots}, names, layout.order)

    def bind(self, execution, step, plan, owners):
        fast = execution.fast_plans
        if len(plan.calls) != len(self.contracts):
            return None
        prefix = step.schedule.step_id
        records = {}
        for call in plan.calls:
            name = call.call_id[len(prefix):]
            op = call.kernel_spec.transfer
            if (not call.call_id.startswith(prefix + ":") or self.contracts.get(name) != _contract(call)
                    or (op is not None and op.traffic_matrix_bytes)
                    or _bound_fp8_source_call(call, execution.prediction_method)):
                return None
            records[name] = call
        if len(records) != len(self.contracts):
            return None
        calls, layout = fast.bind(plan, execution, owners)
        if self.layers is None and (layout.order != self.order or layout.remote != self.graph.remote):
            return None
        structure = _plan_structure_key(calls, plan.block_repeats, prefix)
        if self.structure is not None and structure != self.structure:
            return None
        external = {calls[i].call_id for i in layout.remote}
        prices = fast.price(execution, calls, layout, plan, external, sample=True)
        if not external and any(_call_bandwidth_services(c, prices[c.call_id]) is not None for c in calls):
            return None
        current = tuple(records[key] for key in self.slots)
        graph = self.graph
        if graph.remote:
            wire = tuple((*fields, current[fields[0]].kernel_spec.transfer) for *fields, _ in graph.wire)
            if graph.wire != wire:
                graph = replace(graph, wire=wire, wire_template=graph)
        values = tuple(None if i in graph.remote else prices[c.call_id].t_total_s
                       for i, c in enumerate(current))
        self.structure = structure
        return graph, clock_services(values) if graph.remote else values, current, prices


class PhasePlans:
    # Per phase, per Cell. Keep topology variants, never a bucket per KV length.
    MAX_VARIANTS = 3

    def __init__(self):
        self.plans = {}
        self.pattern = None
        self.decode_pattern = None
        self.alternatives = []
        self.stage_ends = set()
        self.full_trace = set()
        # A context or width change may alter launch algorithms, bindings or
        # dependencies even when all operator names stay the same.
        self.context_variants = {}
        self.capture_structure = None
        self.capture = None
        self.prefix = None

    def observe(self, execution, schedule, graph, calls, layout, predictions, prices):
        kind, self.capture = self.capture, None
        if kind is None:
            return
        programs = execution.fast_plans.programs
        if self.prefix is not None:
            programs.prompts.learn_prefix(self.prefix, schedule, graph, calls, predictions,
                                         prices, programs.current_counts)
        plan = PhasePlan.compile(execution, schedule, graph, calls, layout, predictions,
                                 decode=kind in ("single_decode", "decode"),
                                 retain_stage_ends=bool(self.stage_ends))
        if kind in self.plans:
            primary = self.plans[kind]
            if plan is None or primary is None or plan.layers != primary.layers:
                return
            variants = self.context_variants.setdefault(kind, [])
            if len(variants) >= self.MAX_VARIANTS:
                return
            plan.structure = self.capture_structure
            variants.append(plan)
        else:
            self.plans[kind] = plan
        if plan is not None:
            execution.fast_plans.stats["phase_plans_built"] += 1

    def lookup(self, programs, step, lengths, owners):
        self.capture = None
        self.capture_structure = None
        self.prefix = None
        if step.model_source_inputs is not None:
            return None
        kind = _phase(programs, step, lengths)
        if kind is None:
            if programs.pending is not None:
                programs.stats["phase_plan_bypasses"] += 1
            return None
        if programs.reuse.current is None:
            self.prefix = programs.prompts.prefix_key(step)
            entry = programs.prompts.bind_prefix(self.prefix, step.schedule, programs.current_counts)
            if entry is not None:
                programs.pending = None
                programs.stats["program_misses"] -= 1
                programs.stats["prefix_input_hits"] += 1
                return programs._bind(step, entry)
        # Existing exact/formula paths have priority. Use this fallback only
        # after the scheduler prompt, chunk and emission checks in _phase.
        entry = programs.attention.lookup(programs, step, programs.pending[1])
        if entry is not None:
            programs.pending = None
            programs.stats["program_misses"] -= 1
            return programs._bind(step, entry)
        if kind in self.full_trace:
            # No compact source was accepted for this phase. Keep the
            # ordinary full lowering and all its source validations.
            programs.stats["phase_full_trace_required"] += 1
            return None
        # A first Decode can inherit the stage/layer partition of a real
        # prompt in this Cell. Only inherit the *structural hypothesis*:
        # trace the current kernels, verify every dependency boundary,
        # rebuild the graph and reprice all its representatives. No prompt
        # services or already priced transfers survive the phase change.
        decode = kind in ("single_decode", "decode")
        pattern = self.decode_pattern if decode else self.pattern
        trial = (decode and pattern is None and kind not in self.plans
                 and self.pattern is not None and programs.approximate_decode)
        if trial:
            pattern = self.pattern
        if kind not in self.plans and pattern is None:
            self.capture = kind
            return None
        plan = self.plans.get(kind)
        if plan is None and kind in self.plans:
            return None
        layers = plan.layers if plan is not None else frozenset(pattern.mapping)
        if self.stage_ends and layers is not None:
            stages = programs.execution.deployment.worker_pools[step.schedule.pool_name].parallel_plan.layer_to_pipeline_stage
            if all(i in layers or stages[i] == stages[i+1] for i in range(len(stages)-1)):
                self.stage_ends.add(kind)
        from ..runtime import prepare_scheduled_step
        try:
            with trace_layer_inputs(layers):
                prepared = prepare_scheduled_step(programs.execution, step, lengths)
        except (NotImplementedError, ValueError, AssertionError) as error:
            if layers is None or (isinstance(error, AssertionError) and str(error) !=
                                  "each logical source node must map to its lowered KernelCall"):
                raise
            # The caller retries this step with the complete native source.
            # Use that successful trace to distinguish otherwise identical
            # terminal producers on the next bind. If that too is rejected,
            # skip the known-invalid attempt for this Cell and phase only.
            programs.stats["phase_plan_fallbacks"] += 1
            pool = programs.execution.deployment.worker_pools[step.schedule.pool_name]
            stages = pool.parallel_plan.layer_to_pipeline_stage
            missing = any(i not in layers and stages[i] != stages[i+1]
                          for i in range(len(stages)-1))
            if missing and kind not in self.stage_ends:
                self.stage_ends.add(kind)
                programs.stats["phase_retain_stage_ends"] += 1
                self.plans.pop(kind, None)
                self.context_variants.pop(kind, None)
                if pattern is not None and pattern.terminal is not None:
                    # One bounded retry with the actual producer at each PP
                    # boundary. It uses no previous timings or routing draws.
                    for attr in ("pattern", "decode_pattern"):
                        old = getattr(self, attr)
                        if old is not None and old.terminal is not None:
                            setattr(self, attr, old.terminal)
                    self.alternatives[:] = [a.terminal or a for a in self.alternatives]
                    programs.stats["phase_terminal_retries"] += 1
                    return self.lookup(programs, step, lengths, owners)
                if pattern is None:
                    self.alternatives.clear()
                self.capture = kind
            else:
                self.full_trace.add(kind)
            return None
        variants = self.context_variants.get(kind, ())
        result = plan.bind(programs.execution, step, prepared, owners) if plan else None
        if result is None:
            for variant in variants:
                result = variant.bind(programs.execution, step, prepared, owners)
                if result is not None:
                    plan = variant
                    programs.stats["phase_variant_hits"] += 1
                    break
        if (result is None and pattern is not None and layers == frozenset(pattern.mapping)
                and len(variants) < self.MAX_VARIANTS):
            rebuilt = pattern.expand(programs.execution, step, prepared, owners)
            if rebuilt is not None:
                result = rebuilt.bind(programs.execution, step, prepared, owners)
                if result is not None:
                    if trial:
                        self.decode_pattern = pattern
                        programs.stats["phase_partition_reuses"] += 1
                    if plan is None:
                        self.plans[kind] = rebuilt
                    else:
                        self.context_variants.setdefault(kind, []).append(rebuilt)
                    plan = rebuilt
                    programs.stats["phase_graph_expansions"] += 1
        if result is None:
            programs.stats["phase_plan_fallbacks"] += 1
            if plan is None or len(variants) < self.MAX_VARIANTS:
                # A full trace certifies the new layer map and services.
                # Match the exact failed compact DAG on subsequent binds.
                self.capture = kind
                if plan is not None:
                    self.capture_structure = _plan_structure_key(
                        prepared.topological_order(), prepared.block_repeats, step.schedule.step_id)
            # A complete native trace is still valid on an unexpected shape.
            return prepared if layers is None else None
        graph, prices, calls, predictions = result
        sample, programs.pending = programs.pending, None
        stats = programs.stats
        stats["phase_representative_hits" if plan.layers is not None else "phase_native_hits"] += 1
        stats["phase_" + kind.removesuffix("_context") + "_hits"] += 1
        if programs.reuse.current is None:
            stats["phase_context_hits" if kind.endswith("_context") else "phase_partial_hits"] += 1
        stats["program_misses"] -= 1
        stats["program_hits"] += 1
        stats["isl_plans" if graph.remote else "compact_plans"] += 1
        if kind in ("decode", "single_decode"):
            # Let the existing length/width and consecutive-token paths
            # learn new Decode shapes from the freshly priced operators.
            programs.remember(sample, calls, graph, prices, predictions, plan.call_ids)
        else:
            programs.attention.observe(programs, sample, calls, graph, prices, predictions)
            if self.prefix is not None:
                programs.prompts.learn_prefix(self.prefix, step.schedule, graph, calls, predictions,
                                             prices, programs.current_counts)
            if kind == "mixed" and sample[3] is not None:
                programs.prompts.learn_mixed(sample[3], step.schedule, graph, calls, predictions,
                                            prices, programs.current_counts)
            programs.reuse.observe(programs, sample, calls, graph, prices, plan.call_ids)
            stats["operator_calls"] += len(graph.edges)
        return graph.bind(step.schedule.step_id, prices)
