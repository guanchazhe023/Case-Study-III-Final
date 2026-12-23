"""Bind new query lengths to a measured local program in Fast.

Only unbound matrix programs with a checked row response may span tiles.
The anchor owns the original DAG and transfer contracts. An application
supplies fresh query lengths, prefixes, output rows and routing counts.
"""
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from itertools import accumulate
from math import isclose

from astermind.engine.clock import ticks
from src.kernel.kernel_spec import KernelKind
from src.kernel.kernel_spec import canonical_physical_algorithm
from src.kernel.launch_config.select_launch_config import select_launch_config
from src.kernel.memory_access_builder import memory_prediction_source_scope
from src.serving.kernel_lowering.kernel_predict import _predict_with_memory
from .decode_costs import ExpertFP8, mean_active_experts
from .decode_widths import _resize
from .geometry import _response
from .row_curve import row_family, select_curve, tile_response, vector_response
from .gqa import split_services


def _matrix(spec, device, service):
    """Compute, fixed weights and activation bytes expressed in seconds."""
    if spec.launch is not None or spec.anonymous_l2_dirty_bytes:
        return None
    m = spec.shape["m"]
    program = spec.attributes.get("mathematical_program")
    if program == "block_fp8_fp32_scales_v1":
        from src.kernel.predictors.gemm_block_fp8 import block_fp8_linear_logical_work
        first = block_fp8_linear_logical_work(spec)
        second = block_fp8_linear_logical_work(replace(spec, shape=dict(spec.shape, m=2*m)))
        delta = second["logical_bytes"] - first["logical_bytes"]
        peak = device.resource_by_role("compute_tensor_fp8").capacity
        bandwidth = device.resource_by_role("dram").capacity
        response = (first["mathematical_flops"]/m/peak,
                    (first["logical_bytes"]-delta)/bandwidth, delta/m/bandwidth)
    elif program in ("unquantized_bf16_flops_bytes_v1", "unquantized_fp16_flops_bytes_v1"):
        response = _response(spec, device, m)
    elif spec.variant == "batched_gemm" and spec.dtype == "bf16":
        b, k, n = (spec.shape[s] for s in ("b", "k", "n"))
        peak = device.resource_by_role("compute_tensor").capacity
        bw = device.resource_by_role("dram").capacity
        response = (2*b*k*n/peak, 2*b*k*n/bw, 2*b*(k+n)/bw)
    else:
        return None
    if response:
        compute, fixed, row = response
        if isclose(max(compute*m, fixed+row*m), service, rel_tol=1e-6):
            return response
    return None


def _routed(spec, device, duration):
    """Factor unsharded SwiGLU work. The draw determines active weights."""
    if (spec.launch is not None or spec.variant != "routed_experts"
            or spec.attributes.get("expert_parallel_size") != 1
            or spec.anonymous_l2_dirty_bytes):
        return None
    if spec.attributes.get("mathematical_program") == "block_fp8_swiglu_v1":
        return ExpertFP8.build(spec, device, duration)
    if spec.attributes.get("mathematical_program") not in (
            "unquantized_bf16_swiglu_v1", "unquantized_bf16_grouped_swiglu_v1"):
        return None
    from src.kernel.predictors.fused_moe import unquantized_bf16_experts_logical_work
    work = unquantized_bf16_experts_logical_work(spec)
    rows = work["routed_rows"]
    n = work["active_experts"]
    bw = device.resource_by_role("dram").capacity
    peak = device.resource_by_role("compute_tensor").capacity
    matrices = []
    residual = duration
    for part in work["matrix_stages"]:
        flops = part["mathematical_tensor_flops"]
        weight, extra = divmod(flops, rows)
        if extra:
            return None
        # Two-byte weights and two FLOPs per inner product element.
        dynamic = part["logical_bytes"] - weight*n
        matrices.append((flops/peak, dynamic, weight))
        residual -= max(flops/peak, part["logical_bytes"]/bw)
    if residual < 0:
        return None
    # Output initialization, activation and weighted reduction are linear
    # in the routed rows at fixed top-k on a single expert shard.
    return ExpertFP8(rows, 0., bw, tuple(matrices), residual, 0.)


def _axis(shape, work):
    for name in ("m", "rows", "tok", "tokens", "seq_len"):
        extent = shape.get(name)
        if extent:
            for axis in ("total", "prompt", "context", "outputs", "decode_rows"):
                if extent == work[axis]:
                    return axis
    return None


def _prefix_rows(calls, length):
    """Identify the historical KV projection by dataflow when Q and K tie.

    The context gather starts a separate branch that ends at attention.
    A packed attention reads the cache itself, so it has no such rows.
    Do not infer a row count across an unknown join or a partial gather.
    """
    prefix = set()
    for call in calls:
        spec = call.kernel_spec
        if (spec.kind is KernelKind.FLASH_ATTN
                or spec.variant == "fa3_prepare_varlen"):
            continue
        if ":context-cache-gather" in call.call_id:
            if spec.kind is not KernelKind.VECTOR or spec.variant != "gather":
                return None
        elif any(d in prefix for d in call.dependencies):
            if (spec.kind not in (KernelKind.VECTOR, KernelKind.GEMM)
                    or not all(d in prefix for d in call.dependencies)):
                return None
        else:
            continue
        field = "m" if spec.kind is KernelKind.GEMM else "rows"
        if spec.shape.get(field) != length:
            return None
        prefix.add(call.call_id)
    return prefix


def _key(family):
    pool, phase, rows, _, source, region = family
    if phase == "decode":
        return None
    rank = rows[0][0]
    first = next(i for i, row in enumerate(rows) if row[1])
    if any(r[0] != rank for r in rows) or any(not r[1] for r in rows[first:]):
        return None
    # In the length-only forward pass one logits row is priced per
    # scheduled request, even on a chunk with no token to deliver. The
    # emission flag belongs to scheduler feedback. Keep it for explicit
    # source layouts with state writes and source-dependent projections.
    key = (pool, rank, min(2, first),
           tuple((r[2], r[3] if source is not None else None, r[6]) for r in rows[first:]),
           region)
    if source is not None:
        # Keep the same state owners, write bases, masked-tail policy,
        # projection boundary and fused-output tier. Only Q/KV may change.
        qblocks, aligned, split = rows[-1][4][-3:]
        return key + (source, aligned, split, qblocks <= 4)
    return key


@dataclass(slots=True)
class RoutedKernel:
    """Reprice one native expert kernel from the complete current draw."""
    spec: object
    source: object

    def seconds(self, execution, total, counts):
        spec = self.spec
        if (spec.attributes.get("expert_parallel_size") != 1
                or len(counts) != spec.shape["experts"]
                or sum(counts) != total * spec.shape["topk"]):
            return None
        shape = dict(spec.shape, tokens=total)
        values = dict(tokens_per_expert=counts, local_tokens_per_expert=counts)
        attrs = dict(spec.attributes, **values)
        device = execution.hardware_by_id[spec.hardware_id]
        launch = spec.launch
        try:
            if launch is not None:
                launch = select_launch_config(spec.hardware_id, spec.kind, shape, spec.dtype,
                    spec.variant, dict(self.source, **values), hardware=device)
                if canonical_physical_algorithm(spec.hardware_id, spec.kind, spec.variant,
                                                launch.algorithm) != spec.launch.algorithm:
                    return None
            current = replace(spec, shape=shape, attributes=attrs, launch=launch)
            routed = execution.fast_plans.routed_services
            if routed is not None and execution.prediction_method == "midlayer":
                price = routed.price(current, device)
                if price is not None:
                    return price.t_total_s
            return _predict_with_memory(current, device, execution.prediction_method, None).t_total_s
        except (KeyError, NotImplementedError, ValueError):
            return None


def _attention_rows(spec, inputs):
    """Preserve the source's query partition, including a separate MLA prefix."""
    program = spec.attributes.get("mathematical_program")
    if spec.variant == "mla_prefill" and spec.launch is not None:
        # The suffix is causal. A historical chunk is a separate noncausal
        # launch with the same Q and only the pre-existing KV as keys.
        prompt = tuple((q, k) for q, k, is_prompt in inputs if is_prompt)
        qs = tuple(q for q, k in prompt)
        ks = qs if spec.attributes.get("causal") else tuple(k for q, k in prompt)
    elif spec.variant == "mla_decode" and program == "bf16_mla_decode_softmax_v1":
        ks = tuple(q+k for q, k, prompt in inputs if not prompt)
        qs = (1,)*len(ks)
    elif (spec.variant == "prefill" and spec.attributes.get("kv_layout") == "contiguous"
            and spec.attributes.get("causal") and spec.launch is not None):
        qs = tuple(q for q, k, prompt in inputs if prompt)
        ks = tuple(q+k for q, k, prompt in inputs if prompt)
    elif program == "gqa_softmax_v1" and spec.launch is None:
        qs = tuple(q for q, k, prompt in inputs)
        ks = tuple(q+k for q, k, prompt in inputs)
    else:
        return None
    return (qs, ks) if qs and min(ks) > 0 else None


def _state_coordinates(attrs, inputs, bases, axis):
    """Rebuild variable-length offsets and the owned write slice, if any."""
    if "query_start_loc" in attrs:
        if axis != "total" or "slot_mapping" in attrs:
            return None
        return dict(query_start_loc=tuple(accumulate((q for q, _, _ in inputs), initial=0)))
    if "slot_mapping" not in attrs or axis not in ("total", "prompt", "decode_rows"):
        return None
    return dict(slot_mapping=tuple(
        slot for (q, k, prompt), base in zip(inputs, bases, strict=True)
        if axis == "total" or prompt == (axis == "prompt")
        for slot in range(base+k, base+k+q)))


@dataclass(slots=True)
class RowService:
    """A launch with a variable row count, validated against its native seed."""
    spec: object
    source: object
    axis: str
    fields: tuple
    slots: list
    original: float
    bases: tuple = ()
    curves: dict | None = None
    measured: dict | None = None

    def seconds(self, execution, work, inputs):
        spec = self.spec
        # The seed fixes every non-row operand. Store only the most
        # recent native row observations for this service. This includes
        # identical complete chunks, with Q and KV as separate coordinates.
        # Never reuse stateful writes, routing decisions or wire services.
        if self.slots and not self.bases:
            if self.axis:
                key = work[self.axis]
            else:
                key = _attention_rows(spec, inputs)
                if key is None:
                    return None
            if self.measured is not None and key in self.measured:
                execution.fast_plans.stats["row_exact_hits"] += 1
                return self.measured[key]
        else:
            key = None
        device = execution.hardware_by_id[spec.hardware_id]
        shape = dict(spec.shape)
        attrs = spec.attributes
        launch = spec.launch
        if spec.kind is KernelKind.FLASH_ATTN:
            lengths = _attention_rows(spec, inputs)
            if lengths is None:
                return None
            q, kv = lengths
            if self.slots and q == tuple(attrs["q_lens"]) and kv == tuple(attrs["kv_lens"]):
                return self.original
            shape.update(batch=len(q), q_len=max(q), kv_len=max(kv))
            attrs = dict(attrs, q_lens=q, kv_lens=kv)
        else:
            n = work[self.axis]
            if not n:
                return None
            for field, stride in self.fields:
                shape[field] = stride*n
        source = attrs if spec.kind is KernelKind.FLASH_ATTN else self.source
        if self.axis and "iteration_tokens" in source:
            if self.axis != "total":
                return None
            source = dict(source, iteration_tokens=n)
            if "iteration_tokens" in attrs:
                attrs = dict(attrs, iteration_tokens=n)
        if self.bases:
            updates = _state_coordinates(attrs, inputs, self.bases, self.axis)
            if not updates:
                return None
            attrs = dict(attrs, **updates)
            source = dict(source, **updates)
        if spec.kind is KernelKind.VECTOR and spec.variant == "gather":
            # A contiguous slice has no index tensor. A scattered read
            # issued with one index per row needs a resized tensor too.
            count = attrs.get("index_count")
            if count is None or source.get("index_count", count) != count:
                return None
            if count and count == spec.shape.get("rows"):
                attrs = dict(attrs, index_count=shape["rows"])
                source = dict(source, index_count=shape["rows"])
            elif count or attrs.get("scattered"):
                return None
        if spec.kind is KernelKind.GEMM and spec.variant == "batched_gemm":
            layout = attrs.get("batch_layout")
            if layout not in ("strided", "einsum_bhr_hdr_bhd"):
                return None
            strides = dict(a_batch_stride_elements=shape["m"]*shape["k"],
                           c_batch_stride_elements=shape["n"]*(shape["m"] if layout == "strided" else 1))
            source = dict(self.source, **strides)
            attrs = dict(attrs, **strides)
        try:
            if (spec.kind is KernelKind.FLASH_ATTN
                    and self.source.get("source_component") == "fa3_expanded_mla_prefill_call"):
                if q != kv or self.source.get("scheduler_metadata_precomputed") is not False:
                    return None
                projected = dict(causal=attrs["causal"], kv_dist=attrs["kv_dist"], q_lens=q,
                                 kv_lens=kv, kv_layout="contiguous",
                                 return_softmax_lse=self.source["return_softmax_lse"])
                stages = device.fa3_gqa_forward_specs(shape, spec.dtype, projected,
                    page_size=None, num_splits=0, scheduler_metadata_precomputed=False)
                if (len(stages) < 2 or stages[0].variant != "fa3_prepare_varlen"
                        or stages[1].variant != spec.variant
                        or stages[1].launch.algorithm != spec.launch.algorithm
                        or any(s.kind is KernelKind.FLASH_ATTN for s in stages[2:])):
                    return None
                current = stages[1]
            elif launch is not None:
                launch = select_launch_config(spec.hardware_id, spec.kind, shape, spec.dtype,
                                              spec.variant, source, hardware=device)
                if canonical_physical_algorithm(spec.hardware_id, spec.kind, spec.variant,
                                                launch.algorithm) != spec.launch.algorithm:
                    return None
                current = replace(spec, shape=shape, attributes=attrs, launch=launch)
            else:
                current = replace(spec, shape=shape, attributes=attrs)
            curve = select_curve(self.curves, current.launch,
                                 proportional=spec.kind in (KernelKind.VECTOR, KernelKind.KV_CACHE))
            if curve is not None:
                cached = curve.estimate(n)
                if cached is not None:
                    execution.fast_plans.stats["row_curve_hits"] += 1
                    return cached
            tiled = None
            if (self.curves is not None and spec.kind is KernelKind.GEMM
                    and execution.fast_plans.programs.approximate_prefill
                    and execution.prediction_method == "midlayer"):
                tiled = tile_response(self.curves, current)
                if tiled is not None:
                    cached = tiled.estimate(shape["m"])
                    if cached is not None:
                        execution.fast_plans.stats["row_tile_hits"] += 1
                        return cached
            response = None
            if (self.curves is not None and spec.kind is KernelKind.VECTOR
                    and execution.fast_plans.programs.approximate_prefill
                    and execution.prediction_method == "midlayer"):
                response, params = vector_response(self.curves, current.launch)
                if response is not None:
                    cached = response.estimate(n, params)
                    if cached is not None:
                        execution.fast_plans.stats["row_vector_hits"] += 1
                        return cached
            prediction = None
            if (self.slots and spec.kind is KernelKind.FLASH_ATTN
                    and spec.variant == "mla_prefill" and execution.prediction_method == "midlayer"):
                from .fa3_stages import stages_for
                prediction = stages_for(execution).context(current, device)
            price = (prediction or _predict_with_memory(
                current, device, execution.prediction_method, None)).t_total_s
            if curve is not None:
                curve.observe(n, price)
                execution.fast_plans.stats["row_curve_samples"] += 1
            if response is not None:
                response.observe(n, params, price)
                execution.fast_plans.stats["row_vector_samples"] += 1
            if tiled is not None:
                tiled.observe(shape["m"], price)
                execution.fast_plans.stats["row_tile_samples"] += 1
            if key is not None:
                if self.measured is None:
                    self.measured = {}
                elif len(self.measured) >= 64:
                    self.measured.pop(next(iter(self.measured)))
                self.measured[key] = price
            return price
        except (KeyError, NotImplementedError, ValueError):
            return None


def _capture(groups, execution, call, slot, axis, work, inputs, duration, *, bases=()):
    spec = call.kernel_spec
    if spec.anonymous_l2_dirty_bytes or spec.l2_execution_context.same_program_operand_replays:
        return False
    shape = spec.shape
    if spec.kind is KernelKind.FLASH_ATTN:
        # A partial context slice or an absorbed multi-token prompt has
        # a different operand contract. Do not extrapolate through it.
        if (_attention_rows(spec, inputs) != (tuple(spec.attributes.get("q_lens", ())),
                                              tuple(spec.attributes.get("kv_lens", ())))
                or spec.attributes.get("full_cuda_graphs")
                or "graph_logical_tokens" in spec.attributes):
            return False
        fields = ()
    else:
        if not axis or not work[axis]:
            return False
        if spec.kind is KernelKind.GEMM:
            names = ("m",)
        elif bases and spec.attributes.get("stage") in ("initial_state", "final_state_scatter"):
            # State is sized per sequence, not per scheduled token. The
            # ownership key fixes sequence count and state-pool indices.
            names = ("rows",)
        else:
            names = ("tok", "tokens", "seq_len", "rows", "element_count", "elements")
        fields = tuple((name, shape[name]//work[axis]) for name in names if name in shape)
        if not fields or any(not stride or stride*work[axis] != shape[name] for name, stride in fields):
            return False
    if bases:
        coords = _state_coordinates(spec.attributes, inputs, bases, axis)
        if (not coords or any(spec.attributes.get(k) != v for k, v in coords.items())
                or spec.launch is not None):
            return False
    key = (execution.fast_plans.calibration.contract_key(spec), duration, axis, fields, bases)
    if key not in groups:
        source = call.memory_source.attributes if call.memory_source is not None else spec.attributes
        service = RowService(spec, source, axis, fields, [], duration, bases)
        witness = service.seconds(execution, work, inputs)
        if witness is None or not isclose(witness, duration, rel_tol=1e-7):
            return False
        # This is the same scalar price used by seconds() for a resized
        # row. A bound or multi-launch seed is admitted only after the
        # independent, unbound witness above matches its full service.
        if not bases and axis:
            service.curves = row_family(execution.fast_plans, spec, source, fields)
            curve = select_curve(service.curves, spec.launch,
                                 proportional=spec.kind in (KernelKind.VECTOR, KernelKind.KV_CACHE))
            if curve is not None:
                curve.observe(work[axis], duration)
            if spec.kind is KernelKind.VECTOR:
                response, params = vector_response(service.curves, spec.launch)
                if response is not None:
                    response.observe(work[axis], params, duration)
            elif spec.kind is KernelKind.GEMM:
                tiled = tile_response(service.curves, spec)
                if tiled is not None:
                    tiled.observe(shape["m"], duration)
        groups[key] = service
    groups[key].slots.append(slot)
    return True


@dataclass(slots=True)
class QueryService:
    sample: object
    routed: tuple
    native_attention: bool
    rows: tuple = ()
    kernels: tuple = ()
    prefix_attention: tuple = ()
    uniform_costs: OrderedDict = field(default_factory=OrderedDict)

    def _uniform(self, programs, total):
        """Unsharded physical experts need a histogram for the first price.

        A second fixed-size draw can use that stage's services only under
        the same stable, uniform top-k policy as approximate Decode.
        No routed payloads, shard loads or native provenance are reused.
        """
        if (not self.kernels or not programs.approximate_prefill or programs.attention.source is not None
                or self.sample.shards or total < 64):
            return False
        execution = programs.execution
        route = execution.runtime_inputs.expert_routing
        model = execution.model
        return (route.source_kind == "explicit_assumption"
                and route.distribution == "maximum_entropy_uniform_topk_v1"
                and all(kernel.spec.attributes.get("expert_parallel_size") == 1
                        for _, kernel, _ in self.kernels)
                and mean_active_experts(total, model.num_experts, model.num_experts_per_tok) is not None)

    def bind(self, programs, inputs, counts, total, schedule):
        prev = self.sample.work
        width = len(inputs)
        if abs(width-prev["outputs"]) > (24 if self.native_attention else 12):
            return None
        q = total - sum(not prompt for _, _, prompt in inputs)
        old = prev["prompt"]
        # A single prompt with a re-priced attention launch does not
        # inherit the witness's Q/KV cost. Its row services, transfer
        # sizes and expert work are evaluated at the new length as well.
        # Keep the narrow envelope for partial or composite projections.
        single = (self.native_attention
                  and sum(prompt for _, _, prompt in inputs) == 1)
        span = 128 if single else 6 if self.native_attention else 2
        if min(q, old) < (2 if single else 8) or max(q, old) > span * min(q, old):
            return None
        if not self.native_attention:
            k = sum(k for _, k, prompt in inputs if prompt)
            prior = prev["context"]
            if (max(k, prior) > 2*min(k, prior)
                    or max(q, old) > 512 and max(q, old) > 1.25*min(q, old)):
                return None
        shared = self._uniform(programs, total)
        cached = self.uniform_costs.get(total) if shared else None
        if schedule is not None and cached is None and (not self.routed or self.kernels):
            return None
        if self.sample.sparse and len(inputs) != len(self.sample.inputs):
            return None
        if self.prefix_attention and not prev["decode_rows"]:
            # Uniform-query attention can absorb a leading prompt of up
            # to 128 rows even when the scheduler calls it Prefill. Keep
            # both the uniform prefix and its threshold on the same side
            # of that source transition. A leading Decode fixes the split.
            def leading(rows):
                first = rows[0][0]
                if first > 128:
                    return 0
                return next((i for i, (n, _, _) in enumerate(rows) if n != first), len(rows))
            if leading(inputs) != leading(self.sample.inputs):
                return None
        prefix_prices = []
        for service in self.prefix_attention:
            prices = service.prices(programs.execution, inputs)
            if prices is None:
                return None
            prefix_prices.extend(zip(service.slots, prices, strict=True))
        entry = self.sample.bind(programs, inputs, self.sample.loads,
                                 sparse=bool(self.sample.sparse),
                                 resize_shards=bool(self.sample.shards))
        if entry is not None and self.sample.shards:
            programs.stats["query_shard_hits"] += 1
        if entry is None or not (self.routed or self.rows or self.kernels or prefix_prices):
            return entry
        graph, values = entry
        values = list(values)
        clock = ticks if graph.remote else float
        for indices, seconds in prefix_prices:
            price = clock(seconds)
            for i in indices:
                values[i] = price
        if self.rows:
            from .attention import _work
            work = _work(inputs, programs.execution.model)
            for service in self.rows:
                if not service.bases and service.axis and work[service.axis] == prev[service.axis]:
                    continue
                cost = service.seconds(programs.execution, work, inputs)
                if cost is None:
                    return None
                price = clock(cost)
                for i in service.slots:
                    values[i] = price
        active = programs.active_experts(schedule) if self.routed and schedule is not None else None
        fresh = []
        for j, (stage, kernel, slots) in enumerate(self.kernels):
            if cached is not None:
                price = cached[j]
            else:
                if stage >= len(counts):
                    return None
                seconds = kernel.seconds(programs.execution, total, counts[stage])
                if seconds is None:
                    return None
                price = clock(seconds)
                fresh.append(price)
            for i in slots:
                values[i] = price
        for stage, formula, slots in self.routed:
            current = _resize(formula, total, prev["total"])
            if active is None:
                if stage >= len(counts) or sum(counts[stage]) != current.rows:
                    return None
                price = clock(current.seconds(counts[stage]))
            else:
                price = clock(current.for_active(active[stage]))
            for i in slots:
                values[i] = price
        if prefix_prices:
            programs.stats["prefix_attention_rebinds"] += 1
        if cached is not None:
            programs.stats["uniform_query_kernel_hits"] += 1
            self.uniform_costs.move_to_end(total)
        elif shared and fresh:
            self.uniform_costs[total] = tuple(fresh)
            if len(self.uniform_costs) > 24:
                self.uniform_costs.popitem(last=False)
        return graph, tuple(values)


class QueryPrograms:
    """Only real priced calls can train a template. No cross-Cell sharing."""
    def __init__(self):
        self.samples = OrderedDict()

    def lookup(self, programs, family, inputs, total, *, schedule=None):
        key = _key(family)
        records = self.samples.get(key, ())
        if not records:
            return None
        # Lookup has no bound memory records or shared prediction memo.
        # Leave any native invocation's own source checks in place. The
        # full source scope is still required when observing a new plan.
        for entry in sorted(records, key=lambda e: abs(e.sample.work["total"] - total)):
            result = entry.bind(programs, inputs, programs.current_counts, total, schedule)
            if result is not None:
                self.samples.move_to_end(key)
                programs.stats["query_service_hits"] += 1
                programs.stats["query_" + family[1] + "_hits"] += 1
                return result
        return None

    @memory_prediction_source_scope()
    def observe(self, programs, family, sample, calls, predictions, stages):
        key = _key(family)
        if key is None or not sample.resizable:
            return
        # Shard witnesses cover every expert slot, the physical owners
        # and the fixed-size collective contract. Retain the complete
        # per-stage draw instead of substituting a total active count.
        shard_slots = {i for _, _, slots in sample.shards for i in slots}
        if (not sample.sparse and any(c.kernel_spec.kind in (
                KernelKind.SPARSE_ATTN, KernelKind.SPARSE_ATTN_INDEXER) for c in calls)):
            # Hybrid kernels may run a dense prompt alongside a sparse
            # Decode. They need separate row masks and launch validation.
            from .kv_services import sparse_slots
            sparse = sparse_slots(programs.execution, sample.inputs, calls, predictions,
                                  separate_dense=True)
            if not sparse:
                return
            sample = replace(sample, sparse=sparse)
        if (not sample.packed and not sample.split and not sample.axes
                and not sample.sparse):
            split = split_services(programs.execution, calls, predictions, sample.inputs,
                                   retain_fill=True)
            if split:
                sample = replace(sample, split=split)
        native_attention = bool(sample.packed or sample.split)
        work = sample.work
        prefix = ()
        context = work["context"]
        if context:
            if context in (work["outputs"], work["decode_rows"]):
                return
            if context in (work["total"], work["prompt"]):
                if (sample.sparse or family[4] is not None
                        or sum(prompt for _, _, prompt in sample.inputs) != 1):
                    return
                prefix = _prefix_rows(calls, context)
                if prefix is None or not (prefix or native_attention):
                    return
        terms, routed, formulas, responses = {}, {}, {}, {}
        kernel_groups = {}
        row_services = {}
        prefix_attention, prefix_slots = (), ()
        if context and not native_attention and not sample.sparse:
            from .prefix_attention import prefix_stages
            bound = prefix_stages(programs.execution, calls, predictions, sample.inputs)
            if bound is None:
                return
            prefix_attention, prefix_slots = bound
        rebound_attention = bool(prefix_attention)
        projected_attention = False
        hardware = programs.execution.hardware_by_id
        producers = None
        for i, call in enumerate(calls):
            spec = call.kernel_spec
            if i in prefix_slots or spec.kind is KernelKind.COMMUNICATION:
                continue
            pred = predictions[call.call_id]
            fixed = min(pred.t_launch_s, pred.t_total_s)
            dynamic = pred.t_total_s-fixed
            device = hardware[spec.hardware_id]
            shape = spec.shape
            axis = "context" if call.call_id in prefix else _axis(shape, work)
            response = None
            if spec.kind in (KernelKind.VECTOR, KernelKind.KV_CACHE):
                # A flattened attention output has no explicit row field.
                # Trace the producer and verify the complete query domain
                # before treating the copy as one row per scheduled token.
                # In particular a large prefill chunk must not fix the
                # copy cost of every later mixed batch in this template.
                if (spec.variant == "elementwise" and spec.attributes.get("operation") == "copy"
                        and "element_count" in shape):
                    if producers is None:
                        producers = {c.call_id: c.kernel_spec for c in calls}
                    parents = [producers[d] for d in call.dependencies if d in producers
                               and producers[d].kind is KernelKind.FLASH_ATTN]
                    if parents:
                        if len(parents) != 1:
                            return
                        attention = parents[0]
                        dims = attention.shape
                        width = dims.get("v_head_dim", dims.get("head_dim", 0))
                        if (tuple(attention.attributes.get("q_lens", ())) != tuple(
                                q for q, _, _ in sample.inputs)
                                or shape["element_count"] != work["total"] * dims.get("num_query_heads", 0) * width
                                or not _capture(row_services, programs.execution, call, i, "total",
                                                work, sample.inputs, pred.t_total_s)):
                            return
                        continue
                # A decomposed RoPE applies elementwise products and
                # concatenations to [tokens, heads, width]. The flattened
                # extent (or rows=tokens*heads) is not a constant. Resolve
                # the token axis from the symbolic operator, even if its
                # row count happens to equal the current KV length.
                if (spec.variant in ("elementwise", "gather")
                        and (":rotary:" in call.call_id or ":rope:" in call.call_id)):
                    if not _capture(row_services, programs.execution, call, i, "total",
                                    work, sample.inputs, pred.t_total_s):
                        return
                    continue
                if family[4] is not None and ("slot_mapping" in spec.attributes
                                               or "query_start_loc" in spec.attributes):
                    if not _capture(row_services, programs.execution, call, i, axis,
                                    work, sample.inputs, pred.t_total_s, bases=family[4][-1]):
                        return
                    continue
                # Norms over individual heads use tokens*heads rows. A
                # mathematical elementwise source may expose only the flat
                # tensor extent. Never scale the scalar metadata fill.
                if (not axis and spec.variant in ("rmsnorm", "add_rmsnorm")
                        and shape.get("rows") and not shape["rows"] % work["total"]):
                    axis = "total"
                if (not axis and spec.variant == "elementwise"
                        and spec.attributes.get("mathematical_program") == "dense_bf16_source_flops_bytes_v1"
                        and shape.get("element_count") and not shape["element_count"] % work["total"]):
                    axis = "total"
                # Flattened multi-stream residuals expose only their extent.
                # A changing sequence scales all streams, never the split count.
                streams = shape.get("hc_mult", 0) * shape.get("hidden", 0)
                if not axis and streams and shape.get("element_count") == streams * work["total"]:
                    axis = "total"
                row_contract = (streams or "cache_token_bytes" in shape
                                or "q_hidden" in shape or "topk_capacity" in shape
                                or "expert_id_selection" in spec.attributes
                                or ("num_query_heads" in shape and "rope_dim" in shape)
                                or ("state_bytes" in shape and "compress_ratio" not in shape))
                if (spec.launch is not None and axis
                        and (row_contract or spec.variant in (
                            "rotary", "rope", "silu", "activation", "gather",
                            "paged_kv_cache", "mla_kv_cache", "rmsnorm", "add_rmsnorm"))):
                    if not _capture(row_services, programs.execution, call, i, axis,
                                    work, sample.inputs, pred.t_total_s):
                        return
                    continue
            if spec.kind is KernelKind.GEMM:
                if axis is None or not shape.get("m"):
                    return
                if spec.launch is not None:
                    if (spec.variant not in ("gemm", "gemv", "batched_gemm")
                            or not _capture(row_services, programs.execution, call, i, axis,
                                            work, sample.inputs, pred.t_total_s)):
                        return
                    continue
                if fixed:
                    return
                token = (spec.hardware_id, spec.variant, spec.dtype, shape.get("b"), shape["m"],
                         shape.get("k"), shape.get("n"), spec.attributes.get("mathematical_program"), dynamic)
                if token not in responses:
                    responses[token] = _matrix(spec, device, dynamic)
                response = responses[token]
                if response is None:
                    if not _capture(row_services, programs.execution, call, i, axis,
                                    work, sample.inputs, pred.t_total_s):
                        return
                    continue
            elif spec.kind is KernelKind.FUSED_MOE:
                if sample.shards:
                    if i not in shard_slots or shape.get("tokens") != work["total"]:
                        return
                    continue
                if (call.memory_bindings is not None or call.source_launches is not None
                        or shape.get("tokens") != work["total"]):
                    return
                stage = stages[call.rank]
                index = (stage, spec.hardware_id, pred.t_total_s, shape.get("hidden"),
                         shape.get("intermediate"), shape.get("topk"), spec.attributes.get("mathematical_program"))
                if index not in formulas and index not in kernel_groups:
                    value = _routed(spec, device, pred.t_total_s)
                    if stage >= len(programs.current_counts):
                        return
                    counts = programs.current_counts[stage]
                    if value is not None and isclose(value.seconds(counts), pred.t_total_s, rel_tol=1e-8):
                        formulas[index] = value
                    else:
                        if (spec.anonymous_l2_dirty_bytes
                                or (spec.variant != "routed_experts" and
                                    (spec.launch is not None or family[4] is None))
                                or spec.attributes.get("tokens_per_expert") != counts
                                or spec.attributes.get("local_tokens_per_expert") != counts):
                            return
                        source = call.memory_source.attributes if call.memory_source else spec.attributes
                        kernel = RoutedKernel(spec, source)
                        cost = kernel.seconds(programs.execution, work["total"], counts)
                        if cost is None or not isclose(cost, pred.t_total_s, rel_tol=1e-8):
                            return
                        kernel_groups[index] = kernel
                routed.setdefault(index, []).append(i)
                continue
            elif spec.kind in (KernelKind.SPARSE_ATTN, KernelKind.SPARSE_ATTN_INDEXER):
                if not sample.sparse:
                    return
                continue
            elif spec.kind is KernelKind.FLASH_ATTN:
                if native_attention:
                    continue
                if _capture(row_services, programs.execution, call, i, None,
                            work, sample.inputs, pred.t_total_s):
                    rebound_attention = True
                    continue
                projected_attention = True
                if spec.variant == "mla_prefill":
                    axis = "suffix" if spec.attributes.get("causal", True) else "prefix"
                elif spec.variant == "mla_decode" and work["decode_rows"]:
                    axis = "decode"
                elif spec.variant in ("combine", "split_combine"):
                    axis = "prompt"
                else:
                    return
            elif spec.kind not in (KernelKind.VECTOR, KernelKind.KV_CACHE):
                return
            if axis and work[axis]:
                terms.setdefault((axis, fixed, dynamic, response), []).append(i)
        if bool(routed or sample.shards) != bool(sample.loads):
            return
        base = replace(sample, terms=tuple(terms.items()),
                       loads=sample.loads if sample.shards else (), experts=())
        services = tuple((index[0], fn, routed[index]) for index, fn in formulas.items())
        kernels = tuple((index[0], fn, routed[index]) for index, fn in kernel_groups.items())
        records = self.samples.setdefault(key, [])
        complete = native_attention or (bool(sample.sparse or rebound_attention) and not projected_attention)
        records.insert(0, QueryService(base, services, complete,
                                       tuple(row_services.values()), kernels, prefix_attention))
        del records[16:]
        self.samples.move_to_end(key)
        if len(self.samples) > 32:
            self.samples.popitem(last=False)
        programs.stats["query_service_samples"] += 1
