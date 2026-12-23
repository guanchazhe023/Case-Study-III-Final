"""Cell-local approximation of operator services for nearby attention shapes.

Learn only from freshly priced plans. Reuse the dependency program, never the
network service or batch duration. All projections are relative to the measured
point, not the last lookup. The exact and Detail paths do not use this module.
"""
from collections import OrderedDict
from dataclasses import dataclass, replace

from astermind.engine.clock import ticks
from src.kernel.kernel_spec import KernelKind
from src.serving.workload.runtime_inputs import K3SourceInputs
from .decode_widths import _local_price
from .geometry import row_region, _response
from .gqa import PackedAttention, panel_service, split_services
from .kv_services import (
    context_contracts, fit_context, same_queries, selection_limit, selection_region, sparse_slots,
)
from .prefill import _payload
from .query_services import QueryPrograms
from .native import TickServices

_ATTN = (KernelKind.FLASH_ATTN, KernelKind.EAGER_ATTN, KernelKind.SPARSE_ATTN,
         KernelKind.SPARSE_ATTN_INDEXER)


def hybrid_state(step, model, runtime=None):
    """Keep scheduler ownership and recurrent state separate from KV length."""
    state = step.model_source_inputs
    if type(state) is not K3SourceInputs or not getattr(model, "kimi_k3_semantics", None):
        return None
    rows = step.schedule.requests
    if (state.request_ids != tuple(r.request_id for r in rows)
            or len(state.slot_mapping) != step.schedule.token_count
            or step.embedding_token_ids is None
            or len(step.embedding_token_ids) != step.schedule.token_count
            or sum(r.computed_tokens + r.scheduled_tokens for r in rows) > state.cache_capacity_tokens
            or any(bool(indices) != (layer == "kda") for layer, indices in zip(
                model.kimi_k3_semantics.layer_attention_types, state.state_indices_by_layer, strict=True))):
        return None
    # Reject unsupported source geometries before *any* cache lookup. A
    # successful fresh prompt does not authorize an arbitrary continuation.
    prompts = [r for r in rows if r.phase == "prefill"]
    if prompts:
        p = prompts[0]
        if (len(prompts) != 1 or rows[-1] is not p or len(rows) > 2
                or state.prefill_output_source != "supports_out"
                or (len(rows) == 2 and (p.computed_tokens or p.scheduled_tokens < 512))
                or (p.computed_tokens and (p.scheduled_tokens < 512
                    or p.scheduled_tokens % 64 or p.computed_tokens > 65536))):
            return None
    elif state.prefill_output_source is not None:
        return None
    if any(r.phase != "prefill" and (r.phase != "decode" or r.scheduled_tokens != 1
                                     or r.computed_tokens <= 0) for r in rows):
        return None
    if runtime is not None:
        max_len = runtime.symbolic_source_max_model_len
        max_tokens = runtime.symbolic_source_max_batched_tokens
        if (not max_len or not max_tokens or step.schedule.token_count > max_tokens
                or max(r.computed_tokens + r.scheduled_tokens for r in rows) > max_len):
            return None
    # Reuse only for contiguous writes to the same request-owned cache region.
    bases = []
    offset = 0
    for r in rows:
        size = r.scheduled_tokens
        slots = state.slot_mapping[offset:offset + size]
        if not slots or slots[-1] - slots[0] != size - 1 or any(
                slot != slots[0] + n for n, slot in enumerate(slots)):
            return None
        bases.append(slots[0] - r.computed_tokens)
        offset += size
    return (state.request_ids, state.state_indices_by_layer, state.state_pool_slots,
            state.cache_capacity_tokens, state.prefill_output_source, tuple(bases))


def _triangle(q, k, cap=0):
    # Sum min(k+i, cap) for all 1 <= i <= q without expanding the tokens.
    n = min(q, max(0, cap-k)) if cap else q
    return n*k + n*(n+1)//2 + (q-n)*cap


def _compressed(end, ratio, cap):
    """Sum min(i // ratio, cap) over 1..end in constant time."""
    stop = min(end, cap * ratio) if cap else end
    blocks, tail = divmod(stop, ratio)
    return blocks*(blocks-1)//2 * ratio + blocks*(tail+1) + (end-stop)*cap


def _work(rows, model):
    top = model.index_topk
    window = model.window_size
    # Distinct compression schedules can coexist within one checkpoint.
    ratios = set(r for r in model.compress_ratios if r > 1)
    terms = dict(total=0, outputs=len(rows), prompt=0, context=0, decode=0, suffix=0, prefix=0,
                 sparse_decode=0, sparse_prompt=0)
    for ratio in ratios:
        terms["sparse_prompt", ratio] = terms["sparse_decode", ratio] = 0
    for q, k, prompt in rows:
        pairs = _triangle(q, k)
        sparse = _triangle(q, k, top)
        if window:
            sparse = _triangle(q, k, window)
            for ratio in ratios:
                axis = "sparse_prompt" if prompt else "sparse_decode"
                terms[axis, ratio] += (sparse + _compressed(k+q, ratio, top)
                                       - _compressed(k, ratio, top))
        terms["total"] += q
        if prompt:
            terms["prompt"] += q
            terms["context"] += k
            terms["suffix"] += q*(q+1)//2
            terms["prefix"] += q*k
            terms["sparse_prompt"] += sparse
        else:
            terms["decode"] += pairs
            terms["sparse_decode"] += sparse
    terms["prompt_pairs"] = terms["suffix"] + terms["prefix"]
    terms["decode_rows"] = terms["total"] - terms["prompt"]
    terms["pairs"] = terms["prompt_pairs"] + terms["decode"]
    terms["sparse_mixed"] = terms["sparse_decode"] + terms["sparse_prompt"]
    return terms


def _limits(model):
    top = model.index_topk
    limits = {512, model.window_size, top, selection_limit(model)}
    if top and model.window_size:
        limits.update(top*r for r in model.compress_ratios if r > 1)
    return tuple(sorted(n for n in limits if n))


def _shape(step, programs, source):
    if getattr(step, "embedding_token_source", None) != "vllm_length_only_simulation":
        return None
    schedule = step.schedule
    emitted = getattr(step, "generated_tokens", None)
    model = programs.execution.model
    layout, inputs = [], []
    prompts = 0
    # Decode retains the same sparse kernel when its selection saturates.
    # _work caps each layer analytically. A folded run must still stop at
    # the transition so that the new slope can be evaluated.
    limits = tuple(n for n in (512, model.window_size) if n)
    for row in schedule.requests:
        q, k = row.scheduled_tokens, row.computed_tokens
        prompt = row.phase == "prefill"
        if prompt:
            if not programs.approximate_prefill or q <= 1 or emitted is None:
                return None
            prompts += 1
            output = emitted.get(row.request_id)
            if output not in (0, 1):
                return None
        elif row.phase != "decode" or q != 1 or k < 1 or not programs.approximate_decode:
            return None
        else:
            output = 1
        # Preserve row order, cached vs fresh queries, output rows, split
        # regions and the fresh-prefill dense/sparse source switch.
        region = tuple(k+q > lim for lim in limits)
        if source is not None:
            region += ((q + 63)//64, q % 64 == 0, q >= 512)
        layout.append((row.data_parallel_rank, prompt, bool(k), output, region,
                       row_region(q), q > model.index_topk if model.index_topk else False))
        inputs.append((q, k, prompt))
    phase = "decode" if not prompts else "prefill" if prompts == len(inputs) else "mixed"
    return (schedule.pool_name, phase, tuple(layout), row_region(schedule.token_count), source,
            selection_region(model, inputs)), tuple(inputs)


def _axis(spec, work):
    kind = spec.kind
    if kind is KernelKind.SPARSE_ATTN_INDEXER:
        return "pairs"
    if kind is KernelKind.SPARSE_ATTN:
        if (spec.variant or "").endswith("mixed"):
            return "sparse_mixed"
        axis = "sparse_decode" if (spec.variant or "").endswith("decode") else "sparse_prompt"
        ratio = spec.shape.get("compress_ratio")
        return (axis, ratio) if (axis, ratio) in work else axis
    if kind in _ATTN:
        if spec.variant in ("combine", "split_combine"):
            return "total"
        if spec.variant == "mla_decode":
            return "decode" if work["decode"] else "prompt_pairs"
        if spec.variant == "mla_prefill":
            return "suffix" if spec.attributes.get("causal", True) else "prefix"
        if sum(spec.attributes.get("q_lens", ())) == work["prompt"]:
            return "prompt_pairs"
        return "pairs"
    if kind is KernelKind.KV_CACHE:
        return "total"
    if kind is KernelKind.VECTOR:
        # Recurrent updates scale with new tokens, not the entire history.
        if spec.shape.get("rows") == work["total"]:
            return "total"
        if spec.shape.get("rows") == work["context"] and work["context"]:
            return "context"
    return None


@dataclass(slots=True)
class ProjectionSlot:
    """Physical projection or one of its unbound, row-dependent services."""
    spec: object
    policy: str | None
    owned: tuple
    samples: dict | None = None

    def price(self, programs, counts, remote, *, approximate=False):
        spec = self.spec
        execution = programs.execution
        if self.samples is None:
            return programs.experts.price_projection(
                spec, counts, execution, remote, approximate=approximate, policy=self.policy)
        # The companion's entire varying operand is the number of rows on
        # this rank. Look up only after resolving the current stage's draw.
        rows = sum(counts[self.owned[0]:self.owned[-1]+1])
        if rows <= 0 or rows > spec.shape["tokens"] * spec.shape["topk"]:
            raise ValueError("routed row count outside the certified vector domain")
        value = self.samples.get(rows)
        if value is None:
            from src.kernel.launch_config.select_launch_config import select_launch_config
            from src.serving.kernel_lowering.kernel_predict import _predict_with_memory
            hw = execution.hardware_by_id[spec.hardware_id]
            attrs = dict(spec.attributes, routed_rows=rows)
            launch = spec.launch
            if launch is not None:
                selection = attrs if self.policy is None else dict(attrs, launch_policy=self.policy)
                try:
                    launch = select_launch_config(spec.hardware_id, spec.kind, spec.shape, spec.dtype,
                                                  spec.variant, selection, hardware=hw)
                except KeyError as exc:
                    raise ValueError("routed vector requires more source inputs") from exc
                if launch.algorithm != spec.launch.algorithm:
                    raise ValueError("routing changed the vector algorithm")
            current = replace(spec, attributes=attrs, launch=launch)
            value = _predict_with_memory(current, hw, execution.prediction_method, None).t_total_s
            if len(self.samples) >= 128:
                self.samples.pop(next(iter(self.samples)))
            self.samples[rows] = value
            programs.stats["routed_vector_predictions"] += 1
        else:
            programs.stats["routed_vector_hits"] += 1
        return ticks(value) if remote else value


def _projection_kernels(programs, calls, experts, prices, remote):
    """Certify the independent physical W1/W2 kernels of each linear shard.

    A vector depending only on local routed rows can follow its projection.
    Ordered histograms and bound operations require the full native recipe.
    """
    from src.kernel.predictors.fused_moe import ROUTING_ORDER_SENSITIVE_RECIPE_VARIANTS

    routed = {"routed_rows", "tokens_per_expert", "local_tokens_per_expert"}
    fields = {"tokens_per_expert", "local_tokens_per_expert", "expert_parallel_size",
              "expert_rank", "owned_experts", "expert_weight_tile_rows"}
    vectors = []
    for i, call in enumerate(calls):
        spec = call.kernel_spec
        if spec.variant in ROUTING_ORDER_SENSITIVE_RECIPE_VARIANTS:
            return ()
        if spec.kind is not KernelKind.FUSED_MOE and routed.intersection(spec.attributes):
            if (spec.kind is not KernelKind.VECTOR or "routed_rows" not in spec.attributes
                    or set(spec.attributes) - {"routed_rows", "mathematical_program", "local_experts"}
                    or spec.anonymous_l2_dirty_bytes or spec.l2_execution_context.same_program_operand_replays
                    or call.memory_bindings is not None or call.source_launches is not None
                    or call.memory_source is None):
                return ()
            vectors.append((i, call))
    groups = {}
    physical = {}
    for (stage, rank, _, _), positions in experts.items():
        if stage >= len(programs.current_counts):
            return ()
        for i in positions:
            call = calls[i]
            spec = call.kernel_spec
            if (spec.launch is None or spec.variant not in ("w1", "w2")
                    or spec.anonymous_l2_dirty_bytes or spec.l2_execution_context.same_program_operand_replays
                    or call.memory_bindings is not None or call.source_launches is not None):
                return ()
            pair = groups.setdefault((stage, rank), {})
            if physical.setdefault(call.rank, (stage, rank)) != (stage, rank):
                return ()
            policy = call.memory_source.attributes.get("launch_policy") if call.memory_source else None
            exemplar, saved, indices = pair.setdefault(spec.variant, (spec, policy, []))
            if spec != exemplar or policy != saved:
                return ()
            indices.append(i)
    kernels = []
    for (stage, rank), pair in groups.items():
        if len(pair) != 2:
            return ()
        counts = programs.current_counts[stage]
        expected = pair["w1"][0].attributes.get("expert_parallel_size")
        if (type(expected) is not int or expected <= 1 or len(counts) % expected
                or not 0 <= rank < expected
                or any((stage, r) not in groups for r in range(expected))):
            return ()
        for spec, policy, indices in pair.values():
            attrs = spec.attributes
            if (attrs.keys() != fields or attrs["expert_rank"] != rank
                    or attrs["expert_weight_tile_rows"] is not None
                    or attrs["expert_parallel_size"] != expected):
                return ()
            width = len(counts) // expected
            owned = tuple(range(rank * width, (rank + 1) * width))
            if (tuple(attrs["owned_experts"]) != owned
                    or len(attrs["local_tokens_per_expert"]) != len(counts)
                    or sorted(attrs["local_tokens_per_expert"][j] for j in owned)
                    != sorted(counts[j] for j in owned)):
                return ()
            slot = ProjectionSlot(spec, policy, owned)
            try:
                price = slot.price(programs, counts, remote)
            except (ValueError, NotImplementedError):
                return ()
            if any(prices[i] != price for i in indices):
                return ()
            kernels.append((stage, slot, tuple(indices)))
    companions = {}
    for i, call in vectors:
        if call.rank not in physical:
            return ()
        stage, rank = physical[call.rank]
        projection = groups[stage, rank]["w1"][0]
        owned = tuple(projection.attributes["owned_experts"])
        spec, attrs = call.kernel_spec, call.memory_source.attributes
        if (attrs.get("expert_rank") != rank or tuple(attrs.get("owned_experts", ())) != owned
                or attrs.get("expert_parallel_size") != projection.attributes["expert_parallel_size"]
                or spec.shape != projection.shape or spec.hardware_id != projection.hardware_id
                or spec.attributes.get("local_experts", len(owned)) != len(owned)
                or spec.attributes["routed_rows"] != sum(programs.current_counts[stage][j] for j in owned)):
            return ()
        policy = attrs.get("launch_policy")
        role = stage, rank, spec.variant
        if role not in companions:
            slot = ProjectionSlot(spec, policy, owned, {})
            try:
                seed = slot.price(programs, programs.current_counts[stage], remote)
            except (NotImplementedError, ValueError):
                return ()
            companions[role] = slot, seed, []
        slot, seed, indices = companions[role]
        if spec != slot.spec or policy != slot.policy or prices[i] != seed:
            return ()
        indices.append(i)
    for (stage, _, _), (slot, _, indices) in companions.items():
        kernels.append((stage, slot, tuple(indices)))
    return tuple(kernels)


def _shard_kernels(programs, calls, experts, prices, remote, *, decode=False,
                   fixed_partitions=False):
    """Validate independent expert repricing for fixed-size collectives."""
    for call in calls:
        op = call.kernel_spec.transfer
        if (op is not None and fixed_partitions and op.operation in ("all_gatherv", "reduce_scatterv")
                and op.partition_bytes and not op.traffic_matrix_bytes):
            # Only the coordinated decoder certifies the per-rank row
            # counts AND the complete partition descriptors across traces.
            continue
        if op is not None and (op.operation not in ("send_recv", "all_gather", "all_reduce", "reduce_scatter")
                              or op.partition_bytes or op.traffic_matrix_bytes):
            return ()
    if decode and any(calls[p[0]].kernel_spec.launch is not None for p in experts.values()):
        return _projection_kernels(programs, calls, experts, prices, remote)
    kernels = []
    for (stage, shard, _, _), positions in experts.items():
        spec = calls[positions[0]].kernel_spec
        attrs = spec.attributes
        if (spec.variant != "routed_experts" or spec.launch is not None
                or attrs.get("expert_rank") != shard or not attrs.get("owned_experts")
                or stage >= len(programs.current_counts)
                or not attrs.get("tokens_per_expert") or not attrs.get("local_tokens_per_expert")
                or spec.anonymous_l2_dirty_bytes
                or any(calls[i].kernel_spec != spec or calls[i].memory_bindings is not None
                       or calls[i].source_launches is not None for i in positions)):
            return ()
        # Lowering may canonicalize non-local experts. Compare multiplicities
        # inside this rank only, then verify the service on the full raw draw.
        owned = attrs["owned_experts"]
        counts = programs.current_counts[stage]
        if (len(attrs["local_tokens_per_expert"]) != len(counts)
                or sorted(attrs["local_tokens_per_expert"][j] for j in owned)
                != sorted(counts[j] for j in owned)):
            return ()
        try:
            seed = programs.experts._price(spec, counts, programs.execution, remote)
        except (ValueError, NotImplementedError):
            return ()
        if any(prices[i] != seed for i in positions):
            return ()
        kernels.append((stage, spec, positions))
    return tuple(kernels)


@dataclass(slots=True)
class Anchor:
    inputs: tuple
    work: dict
    graph: object
    vector: tuple
    terms: tuple
    experts: tuple
    local: tuple
    wire: tuple
    resizable: bool
    loads: tuple
    packed: tuple
    sparse: tuple
    contracts: bytes
    axes: tuple
    shards: tuple
    split: tuple

    def bind(self, programs, inputs, loads, *, fitted=None, sparse=False, resize_shards=False,
             active_experts=None):
        execution = programs.execution
        work = _work(inputs, execution.model)
        graph = self.graph
        resized = self.work["total"] != work["total"] or len(inputs) != len(self.inputs)
        if resized and not self.resizable:
            return None
        updates = []
        clock = ticks if graph.remote else float
        terms = () if fitted is not None or (sparse and not resized) else self.terms
        for (axis, fixed, dynamic, response), positions in terms:
            # Packed GQA reads the prefix in the attention slot itself.
            # A token-wise vector with as many rows as the original prefix
            # must not grow with KV when the query is unchanged.
            if (self.packed or self.split) and axis == "context":
                continue
            if self.split and axis in ("pairs", "prompt_pairs"):
                continue
            if sparse and (axis in ("context", "pairs") or isinstance(axis, tuple)
                           or axis.startswith("sparse_")):
                continue
            if work[axis] != self.work[axis]:
                old, new = self.work[axis], work[axis]
                if response:
                    compute, weights, activation = response
                    old = max(compute*old, weights+activation*old)
                    new = max(compute*new, weights+activation*new)
                cost = clock(fixed + dynamic * new / old)
                updates.append((positions, cost))
        if self.shards:
            if ((not resize_shards and (resized or not same_queries(self.inputs, inputs)))
                    or len(programs.current_counts) != len(loads)):
                return None
            # The new draw can move tokens between ranks even at constant
            # query size. Recompute each shard's load from its actual IDs.
            for stage, spec, positions in self.shards:
                try:
                    counts = programs.current_counts[stage]
                    if isinstance(spec, ProjectionSlot):
                        if work["prompt"] or resize_shards or resized:
                            return None
                        cost = spec.price(programs, counts, graph.remote,
                                          approximate=programs.approximate_decode)
                        updates.append((positions, cost))
                        continue
                    if resize_shards and work["total"] != self.work["total"]:
                        if (spec.shape.get("tokens") != self.work["total"]
                                or sum(counts) != work["total"] * spec.shape["topk"]):
                            return None
                    if work["prompt"] or resize_shards:
                        cost = programs.experts._price(spec, counts, execution, graph.remote,
                                                       tokens=work["total"] if resize_shards else None)
                    else:
                        cost = programs.experts.price_shard(spec, counts, execution, graph.remote)
                except (ValueError, NotImplementedError):
                    return None
                updates.append((positions, cost))
        elif active_experts is not None:
            # Occupancy is computed from the current width, never inferred
            # from a measured end-to-end time or a previous random draw.
            if resized or work["prompt"] or not self.experts:
                return None
            for (stage, shard, fixed, dynamic), indices in self.experts:
                old = self.loads[stage][shard]
                count = len(old) - old.count(0)
                if not count or abs(active_experts-count) > .25*count:
                    return None
                if count != active_experts:
                    updates.append((indices, clock(fixed + dynamic * active_experts/count)))
        elif self.loads != loads:
            # Do not fold a new routing decision into the previous step.
            # Keep the same shard placement and use the actual active count.
            if not self.experts or execution.runtime_inputs.expert_routing.distribution != "maximum_entropy_uniform_topk_v1":
                return None
            for (stage, shard, fixed, dynamic), indices in self.experts:
                old, new = self.loads[stage][shard], loads[stage][shard]
                if len(loads[stage]) != 1 and old != new:
                    return None
                a, b = len(old)-old.count(0), len(new)-new.count(0)
                if not a or abs(a-b) > .25*a:
                    return None
                cost = clock(fixed + dynamic * b/a)
                updates.append((indices, cost))
        for service in self.split:
            costs = service.evaluate(inputs, execution)
            if costs is None:
                return None
            for cost, indices in zip(costs, service.groups.values(), strict=True):
                updates.append((indices, clock(cost)))
        if sparse:
            for slot in self.sparse:
                try:
                    duration = slot.price(execution, inputs, refresh=active_experts is not None)
                except (ValueError, NotImplementedError):
                    return None
                if duration is None:
                    return None
                updates.append((slot.indices, clock(duration)))
        for template, indices in self.packed:
            duration = template.seconds(inputs, execution.hardware_by_id[template.spec.hardware_id])
            if duration is None:
                return None
            updates.append((indices, clock(duration)))
        if resized:
            for (device, unit, axis), indices in self.local:
                value = _local_price(execution, device, unit, work[axis], graph.remote)
                if value is None:
                    return None
                updates.append((indices, value))
            if graph.remote:
                wire = tuple((*fields, replace(unit, bytes=unit.bytes*work["total" if variable else "outputs"]))
                             for (*fields, op), (variable, unit) in zip(graph.wire, self.wire, strict=True))
                graph = replace(graph, wire=wire, wire_template=graph)
        if graph.remote and fitted is None and not resized and not work["prompt"]:
            return graph, TickServices(self.vector, updates)
        values = list(self.vector) if fitted is None else fitted
        for indices, value in updates:
            for i in indices:
                values[i] = value
        return graph, tuple(values)


class AttentionPrograms:
    """Bounded across widths and phases, private to a single executor."""
    def __init__(self):
        self.samples = OrderedDict()
        self.routed_decode = OrderedDict()
        self.dynamic = OrderedDict()
        self.mixed_widths = OrderedDict()
        self.decode_widths = OrderedDict()
        self.bound_decode = OrderedDict()
        self.queries = QueryPrograms()
        self.current = None
        self.source = None
        self.decode_windows = OrderedDict()

    def uniform_decode(self, programs, step, rows, parallel):
        """Bind a fixed-width expert DAG before drawing per-stage histograms.

        Only length-only Decode with a uniform, unpartitioned top-k and
        known KV pricing is eligible. Ordered attention rows and each
        selection boundary remain part of the contract. Transfer prices,
        scheduler state and the batch finish time are never stored here.
        """
        if (not programs.approximate_decode or not self.samples or self.source is not None
                or not rows or parallel.enable_expert_parallel or parallel.expert_parallel_size != 1
                or step.schedule.token_count != len(rows)
                or any(row[0] != "decode" or row[2] != 1 for row in rows)):
            return None
        execution = programs.execution
        routing = execution.runtime_inputs.expert_routing
        if routing.distribution != "maximum_entropy_uniform_topk_v1":
            return None
        shape = _shape(step, programs, None)
        if shape is None:
            return None
        family, inputs = shape
        if family[1] != "decode":
            return None
        lengths = tuple(k+1 for _, k, _ in inputs)
        recent = self.decode_windows.get(family)
        if recent is not None:
            origin, span, entry = recent
            delta = lengths[0] - origin[0]
            if (0 <= delta <= span and
                    all(n-old == delta for n, old in zip(lengths, origin, strict=True))):
                programs.reuse.span = span-delta
                programs.stats["decode_vector_hits"] += 1
                return entry
        # A model may have several sparse selection graphs at the same
        # width. Do not mix the short and scored selection regimes.
        exact = self.samples.get(family, ())
        dynamic = self.dynamic.get(self._layout(family), ())
        if not exact and not dynamic:
            return None
        from .decode_costs import mean_active_experts
        model = execution.model
        active = mean_active_experts(len(rows), model.num_experts, model.num_experts_per_tok)
        if active is None:
            return None
        for index, sample in enumerate((*exact, *dynamic)):
            if (not sample.experts or sample.shards or not (sample.sparse or sample.split or sample.packed or sample.axes)
                    or any(len(stage) != 1 for stage in sample.loads)
                    or any(t.partition_bytes or t.traffic_matrix_bytes for *_, t in sample.graph.wire)):
                continue
            fitted = None
            logical = not (sample.sparse or sample.split or sample.packed)
            if logical:
                # Preserve the scalar path's query, row-region and DAG
                # checks. A generic mathematical KV program may have no
                # dedicated packed attention launch to reselect.
                if index >= len(exact) or not same_queries(inputs, sample.inputs):
                    continue
                if any(max(k, old) > 2*min(k, old)
                       for (_, k, _), (_, old, _) in zip(inputs, sample.inputs, strict=True)):
                    for other in exact[index+1:]:
                        if other.axes:
                            fitted = fit_context(sample, other, inputs)
                            if fitted is not None:
                                break
                    if fitted is None:
                        continue
            entry = sample.bind(programs, inputs, sample.loads, sparse=bool(sample.sparse),
                                active_experts=active, fitted=fitted)
            if entry is None:
                continue
            if sample.sparse or logical:
                # Always reprice the original slots at the beginning of
                # a new window. A hit cannot move that window forward.
                span = min(512, max(4, min(lengths)//6))
                if logical:
                    span = min(span, max(1, min(lengths)//16))
                    if fitted is None:
                        span = min(span, min(2*old-k for (_, k, _), (_, old, _) in
                                             zip(inputs, sample.inputs, strict=True)))
                limits = _limits(model)
                for length in lengths:
                    for boundary in limits:
                        if length <= boundary:
                            span = min(span, boundary-length)
                            break
                if logical:
                    programs.stats["logical_context_rebinds"] += 1
                    if fitted is not None:
                        programs.stats["fitted_context_rebinds"] += 1
                else:
                    programs.stats["sparse_context_rebinds"] += 1
            else:
                # Keep the split/paged service's own launch and tile caps.
                self._repeat(programs, inputs, sample, (family[0], rows, (), None), entry)
                span = programs.reuse.span or 0
                if sample.packed:
                    programs.stats["gqa_packed_rebinds"] += 1
                if sample.split:
                    programs.stats["split_service_rebinds"] += 1
            programs.reuse.span = span
            if span:
                self.decode_windows[family] = lengths, span, entry
                self.decode_windows.move_to_end(family)
                if len(self.decode_windows) > 24:
                    self.decode_windows.popitem(last=False)
            programs.stats["attention_decode_hits"] += 1
            programs.stats["decode_occupancy_binds"] += 1
            return entry
        return None

    @staticmethod
    def _layout(family):
        pool, phase, rows, _, source, region = family
        return pool, phase, tuple(row[:4] for row in rows), source, region

    @staticmethod
    def _mixed_key(family):
        pool, phase, rows, _, source, region = family
        if (phase != "mixed" or source is not None or not rows[-1][1] or
                not rows[-1][3] or any(row[1] or row[0] != rows[-1][0] for row in rows[:-1])):
            return None
        # A decode flank followed by one finishing prompt. With all rows
        # emitting, the LM head and its gather use the new output count.
        return pool, rows[-1][:4], region

    @staticmethod
    def _decode_key(family):
        pool, phase, rows, _, source, region = family
        if (phase != "decode" or source is not None or len(rows) < 2
                or any(row[0] != rows[0][0] for row in rows[1:])):
            return None
        return pool, rows[0][0], region

    def _decode(self, programs, family, inputs, key):
        """Use the native attention selector at each new Decode width.

        A resized graph has its own relay identity. Keep that identity only
        for this width. The projected vector is never a calibration point
        and is never extrapolated to a third width.
        """
        token = self._decode_key(family)
        if token is None:
            return None
        width = len(inputs)
        name = token, width
        fixed = self.bound_decode.get(name)
        if fixed is not None:
            result = fixed.bind(programs, inputs, key[2])
            if result is not None:
                self.bound_decode.move_to_end(name)
                self._repeat(programs, inputs, fixed, key, result)
                programs.stats["decode_width_rebinds"] += 1
                return result
        candidates = self.decode_widths.get(token, ())
        for seed in sorted(candidates, key=lambda s: abs(len(s.inputs)-width)):
            old = len(seed.inputs)
            if old == width or abs(old-width) > 6 or max(width, old) > 1.5*min(width, old):
                continue
            # If one width has already needed several native launch graphs,
            # do not use it to infer which graph an unseen width should use.
            if (programs.phase_plans.context_variants.get("decode") and
                    not any(len(other.inputs) != old and other.graph.edges == seed.graph.edges
                            and tuple(tuple(s.groups) for s in other.split)
                            == tuple(tuple(s.groups) for s in seed.split)
                            for other in candidates)):
                continue
            # Native split selection must reproduce the full sequence of
            # kernels. Keep a separate KV window for every selected width.
            split = tuple(replace(s, last=(), prices=(), kv_tile=0) for s in seed.split)
            base = replace(seed, split=split)
            static = base.bind(programs, inputs, seed.loads)
            if static is None:
                continue
            graph, values = static
            fixed = replace(base, inputs=inputs, work=_work(inputs, programs.execution.model),
                            graph=graph, vector=values, terms=(), resizable=False)
            result = static if seed.loads == key[2] else fixed.bind(programs, inputs, key[2])
            if result is None:
                continue
            self.bound_decode[name] = fixed
            if len(self.bound_decode) > 24:
                self.bound_decode.popitem(last=False)
            self._repeat(programs, inputs, fixed, key, result)
            programs.stats["decode_width_rebinds"] += 1
            programs.stats["decode_width_builds"] += 1
            return result
        return None

    def query_from_schedule(self, programs, step, requests):
        from .phase_plans import _prefill_variant
        if programs.reuse.current is None:
            lengths = tuple(requests[r.request_id].input_tokens for r in step.schedule.requests)
            if _prefill_variant(programs, step, lengths) is None:
                return None
        current = _shape(step, programs, None)
        if current is None:
            return None
        family, inputs = current
        return self.queries.lookup(programs, family, inputs, step.schedule.token_count,
                                   schedule=step.schedule)

    def prepare(self, programs, step):
        # Direct full lowering and phase-plan lowering share one observation.
        # A miss may go straight to predict_device_plan without phase lookup.
        self.current = _shape(step, programs, self.source)

    def lookup(self, programs, step, key):
        if self.current is None:
            self.prepare(programs, step)
        if self.current is None:
            return None
        family, inputs = self.current
        if self.routed_decode and family[1] == "decode" and self.source is None:
            identity = self._layout(family), key[3]
            prior = self.routed_decode.get(identity)
            if prior is not None:
                anchor, profile = prior
                vector = programs.contexts.refresh(profile, step.schedule, programs.execution)
                if vector is not None:
                    result = anchor.bind(programs, inputs, key[2], fitted=list(vector))
                    if result is not None:
                        self.routed_decode.move_to_end(identity)
                        programs.stats["routed_context_hits"] += 1
                        programs.stats["attention_shard_rebinds"] += 1
                        return result
        records = self.samples.get(family, ())
        for index, sample in enumerate(records):
            # A confirmed packed launch reprices all KV rows, including
            # Decode, without extrapolating a duration from the old prefix.
            fixed = same_queries(inputs, sample.inputs)
            sparse = fixed and bool(sample.sparse)
            fitted = None
            if not (sparse or sample.packed or sample.split) and any(
                    abs(k-v)*(2 if prompt else 1) > min(k,v)
                    for (_,k,prompt),(_,v,_) in zip(inputs, sample.inputs, strict=True)):
                if not fixed or not sample.axes:
                    continue
                for other in records[index+1:]:
                    if other.axes:
                        fitted = fit_context(sample, other, inputs)
                        if fitted is not None:
                            break
                if fitted is None:
                    continue
            if not fixed and any(abs(q-u)*12 > min(q,u)
                                 for (q,_,_),(u,_,_) in zip(inputs, sample.inputs, strict=True)):
                continue
            result = sample.bind(programs, inputs, key[2], fitted=fitted, sparse=sparse)
            if result is not None:
                self.samples.move_to_end(family)
                programs.stats["attention_" + family[1] + "_hits"] += 1
                if sample.packed:
                    programs.stats["gqa_packed_rebinds"] += 1
                if sparse:
                    programs.stats["sparse_context_rebinds"] += 1
                if fitted is not None:
                    programs.stats["fitted_context_rebinds"] += 1
                if sample.shards:
                    programs.stats["attention_shard_rebinds"] += 1
                if sample.split:
                    programs.stats["split_service_rebinds"] += 1
                if family[1] == "decode" and self.source is None:
                    self._repeat(programs, inputs, sample, key, result)
                return result
        # Changing Q can cross a GEMM or vector launch boundary even when
        # the attention selector is unchanged. Try the row-aware program
        # before the context-only service, which can only change KV.
        if family[1] != "decode" and self.queries.samples:
            entry = self.queries.lookup(programs, family, inputs, step.schedule.token_count)
            if entry is not None:
                return entry
        if self.dynamic and self.source is None:
            layout = self._layout(family)
            candidates = self.dynamic.get(layout, ())
            for sample in sorted(candidates, key=lambda s: abs(s.work["total"]-step.schedule.token_count)):
                if any(s is sample for s in records) and same_queries(inputs, sample.inputs):
                    continue
                if not same_queries(inputs, sample.inputs):
                    continue
                if not (sample.packed or sample.split or sample.sparse):
                    if family[1] == "decode" or any(
                            max(k, v) > 2*min(k, v)
                            for (q,k,_),(u,v,_) in zip(inputs,sample.inputs,strict=True)):
                        continue
                result = sample.bind(programs, inputs, key[2], sparse=bool(sample.sparse))
                if result is None:
                    continue
                self.dynamic.move_to_end(layout)
                programs.stats["adaptive_" + family[1] + "_hits"] += 1
                if family[1] == "decode":
                    self._repeat(programs, inputs, sample, key, result)
                return result
        if family[1] == "decode" and self.decode_widths:
            return self._decode(programs, family, inputs, key)
        width_key = self._mixed_key(family)
        if width_key is not None:
            candidates = self.mixed_widths.get(width_key, ())
            total = step.schedule.token_count
            for sample in sorted(candidates, key=lambda s: abs(s.work["total"]-total)):
                width = len(inputs)
                old = len(sample.inputs)
                q, prev = inputs[-1][0], sample.inputs[-1][0]
                if (old == width or min(q, prev) < 32 or abs(width-old) > 4
                        or max(width,old) > 2*min(width,old) or max(q,prev) > 1.5*min(q,prev)):
                    continue
                result = sample.bind(programs, inputs, key[2])
                if result is not None:
                    programs.stats["mixed_width_rebinds"] += 1
                    self.mixed_widths.move_to_end(width_key)
                    return result
        return None

    @staticmethod
    def _repeat(programs, inputs, sample, key, entry):
        # Only dense rows or a single uniform, unsharded draw have stable
        # expert occupancy. The worker still applies its scheduling/ISL caps.
        execution = programs.execution
        if key[2]:
            config = execution.deployment.worker_pools[key[0]].parallel_plan.config
            if (len(inputs) != 1 or config.enable_expert_parallel or config.expert_parallel_size != 1
                    or execution.runtime_inputs.expert_routing.distribution != "maximum_entropy_uniform_topk_v1"):
                return
        limits = _limits(execution.model)
        # A split Decode has a measured attention service per KV row.
        # It can use the rest of the current context tile. Stop at the
        # measured row's envelope too, even on a second lookup in that tile.
        split_decode = bool(sample.split and not sample.sparse and not sample.packed)
        span = 1023 if split_decode else 64
        for (_, k, _), (_, observed, _), row in zip(inputs, sample.inputs, key[1], strict=True):
            length = k + 1
            span = min(span, row[3]-length)
            if not split_decode:
                span = min(span, length//32)
            if not sample.split:
                span = min(span, 2*observed-k)
            for boundary in limits:
                if length <= boundary:
                    span = min(span, boundary-length)
                    break
        for service in sample.split:
            span = min(span, service.remaining(inputs))
        for slot in sample.sparse:
            if len(slot.rows) != len(slot.last):
                return
            for i, observed in zip(slot.rows, slot.last, strict=True):
                length = inputs[i][1] + 1
                end = min(observed + min(16, observed//64), ((observed+63)//64)*64)
                span = min(span, end-length)
        if span > 0:
            programs.repeat_entry = entry
            programs.reuse.span = span

    def observe(self, programs, sample, calls, graph, prices, predictions):
        if self.current is None or len(prices) != len(calls):
            return
        family, inputs = self.current
        schedule, key, _, _ = sample
        execution = programs.execution
        pool = execution.deployment.worker_pools[schedule.pool_name]
        parallel = pool.parallel_plan.config
        stages = {r: s for s in range(parallel.pipeline_parallel_size)
                  for r in pool.physical_ranks_for_pipeline_stage(s)}
        work = _work(inputs, execution.model)
        terms, experts, local, transfers = {}, {}, {}, {}
        packed = {}
        other_attention = False
        attention = False
        decode_key = self._decode_key(family)
        resizable = bool(work["prompt"]) or decode_key is not None
        for i, c in enumerate(calls):
            spec = c.kernel_spec
            if spec.kind is KernelKind.COMMUNICATION:
                if not resizable:
                    continue
                op = spec.transfer
                if op.partition_bytes or op.traffic_matrix_bytes:
                    if decode_key is None:
                        return
                    resizable = False
                    continue
                payload = _payload(op, c.call_id, work["total"], len(inputs))
                if payload is None:
                    resizable = False
                elif i in graph.remote:
                    transfers[i] = payload
                else:
                    axis = "total" if payload[0] else "outputs"
                    local.setdefault((spec.hardware_id, payload[1], axis), []).append(i)
                continue
            if spec.kind in (KernelKind.MEMCPY, KernelKind.KV_OFFLOAD, KernelKind.UNFUSED_MOE):
                return
            pred = predictions[c.call_id]
            if spec.kind in _ATTN:
                if "fast_gqa_calibrated_cta_panel_service" in getattr(pred.diagnostics, "limitations", ()):
                    if (tuple(spec.attributes["q_lens"]) != tuple(q for q, _, _ in inputs)
                            or tuple(spec.attributes["kv_lens"]) != tuple(q+k for q, k, _ in inputs)):
                        return
                    attrs = c.memory_source.attributes
                    if "fa3_gqa_page_size" not in attrs or "fa3_gqa_num_splits" not in attrs:
                        # A valid unpaged source can be priced, but it has
                        # not certified the paged re-selection interface.
                        return
                    key_slot = (spec.hardware_id, execution.fast_plans.calibration.contract_key(spec),
                                attrs["fa3_gqa_page_size"], attrs["fa3_gqa_num_splits"])
                    if key_slot not in packed:
                        device = execution.hardware_by_id[spec.hardware_id]
                        service = panel_service(execution.fast_plans.gqa_services, programs.stats,
                                                spec, device, c.memory_source)
                        if service is None:
                            return
                        packed[key_slot] = PackedAttention(service, spec, *key_slot[-2:]), []
                    packed[key_slot][1].append(i)
                    attention = True
                    continue
                other_attention = True
            launch = min(pred.t_launch_s, pred.t_total_s)
            duration = pred.t_total_s - launch
            if spec.kind is KernelKind.FUSED_MOE:
                attrs = spec.attributes
                stage = stages[c.rank]
                shard = attrs.get("expert_rank", 0)
                if (not key[2] or shard >= len(key[2][stage]) or
                        len(key[2][stage]) > 1 and "expert_rank" not in attrs):
                    return
                experts.setdefault((stage, shard, launch, duration), []).append(i)
                continue
            axis = _axis(spec, work)
            response = None
            if spec.kind is KernelKind.GEMM and decode_key is not None:
                if spec.shape.get("m") == work["total"]:
                    response = _response(spec, execution.hardware_by_id[spec.hardware_id], work["total"])
                    if response:
                        axis = "total"
            elif spec.kind is KernelKind.GEMM and work["prompt"]:
                for name in ("total", "prompt", "context", "outputs"):
                    if ((work[name] > len(inputs) or name == "outputs" and ":lm-head:" in c.call_id)
                            and spec.shape.get("m") == work[name]):
                        response = _response(spec, execution.hardware_by_id[spec.hardware_id], work[name])
                        if response:
                            axis = name
                        break
            if axis is not None and work[axis]:
                attention |= spec.kind in _ATTN
                terms.setdefault((axis, launch, duration, response), []).append(i)
        if not attention or (packed and other_attention):
            return
        if resizable:
            for (device, unit, axis), indices in local.items():
                service = _local_price(execution, device, unit, work[axis], graph.remote)
                if service is None or any(prices[i] != service for i in indices):
                    resizable = False
                    break
        wire = tuple(transfers[w[0]] for w in graph.wire) if resizable else ()
        sparse = ()
        contracts, axes = b"", ()
        if not packed:
            if any(c.kernel_spec.kind is KernelKind.SPARSE_ATTN for c in calls):
                sparse = sparse_slots(execution, inputs, calls, predictions)
            elif any(c.kernel_spec.variant in ("mla_prefill", "mla_decode") or
                     c.kernel_spec.attributes.get("mathematical_program") == "gqa_softmax_v1"
                     for c in calls if c.kernel_spec.kind is KernelKind.FLASH_ATTN):
                contracts, axes = context_contracts(calls, schedule.step_id)
        split = ()
        if not (packed or sparse or axes) and other_attention:
            split = split_services(execution, calls, predictions, inputs)
        shards = ()
        # Without a packed, sparse or fitted service, the original
        # histogram guard still applies to split and short-query kernels.
        if (experts and parallel.enable_expert_parallel and parallel.expert_parallel_size > 1
                and (packed or sparse or axes or split)):
            shards = _shard_kernels(programs, calls, experts, prices, graph.remote,
                                     decode=not work["prompt"])
        entry = Anchor(inputs, work, graph, prices, tuple(terms.items()), tuple(experts.items()),
                       tuple(local.items()), wire, resizable, key[2], tuple(packed.values()),
                       sparse, contracts, axes, shards, split)
        # A mathematical fixed-width Decode can change both context lengths
        # and expert draws. Retain only certified KV formulas and the
        # independently repriceable rank-local slots. No prices are folded
        # across draws and the communication graph is still executed.
        if shards and family[1] == "decode" and self.source is None and axes:
            profile = programs.contexts.compile(key, schedule, calls, graph, prices, execution,
                                                reprice_experts=True)
            if profile is not None and all(g.formula is not None for g in profile[2]):
                identity = self._layout(family), key[3]
                self.routed_decode[identity] = entry, profile
                self.routed_decode.move_to_end(identity)
                if len(self.routed_decode) > 24:
                    self.routed_decode.popitem(last=False)
        if work["prompt"] and (parallel.expert_parallel_size == 1 or shards):
            self.queries.observe(programs, family, entry, calls, predictions, stages)
        records = self.samples.setdefault(family, [])
        records.insert(0, entry)
        del records[4:]
        if (decode_key is not None and resizable and split and not shards
                and parallel.expert_parallel_size == 1 and all(s.spec.variant == "decode" for s in split)):
            pool = self.decode_widths.setdefault(decode_key, [])
            pool.insert(0, entry)
            del pool[12:]
            self.bound_decode.pop((decode_key, len(inputs)), None)
            self.decode_widths.move_to_end(decode_key)
            if len(self.decode_widths) > 8:
                self.decode_widths.popitem(last=False)
        width_key = self._mixed_key(family)
        if (width_key is not None and resizable and (packed or split)
                and not shards and parallel.expert_parallel_size == 1):
            pool = self.mixed_widths.setdefault(width_key, [])
            pool.insert(0, entry)
            del pool[16:]
            self.mixed_widths.move_to_end(width_key)
            if len(self.mixed_widths) > 8:
                self.mixed_widths.popitem(last=False)
        if (not self.source and not shards and (packed or split or axes or sparse)
                and (resizable or family[1] == "decode")):
            layout = self._layout(family)
            candidates = self.dynamic.setdefault(layout, [])
            candidates.insert(0, entry)
            del candidates[12:]
            self.dynamic.move_to_end(layout)
            if len(self.dynamic) > 24:
                self.dynamic.popitem(last=False)
        self.samples.move_to_end(family)
        if len(self.samples) > 48:
            self.samples.popitem(last=False)
        programs.stats["attention_samples"] += 1
