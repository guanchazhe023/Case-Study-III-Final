"""Compile operator service samples from the actual deployment in this Cell.

Each sample owns a per-kernel cost vector, never an end time. On every step
the device dependency graph is evaluated again. Transfers crossing satellites
are emitted to the normal runtime, and never acquire a sampled duration.
"""
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field, replace

from .live import LiveGraph, LiveSchedule, clock_services
from .context_programs import ContextPrograms
from .decode_widths import DecodeWidths, dense_key
from .prefill import PromptPrograms, prompt_shape
from .phase_plans import PhasePlans
from .service_reuse import ServiceReuse
from .attention import AttentionPrograms, hybrid_state
from .geometry import DecodeProfile, RowProfiles, decode_key, projection_key
from .native import NativeDAG, compile_local, pack, uniform_active, uniform_counts
from src.kernel.kernel_spec import KernelKind
from src.serving.workload.runtime_inputs import (
    _shared_routing_group_id, seeded_expert_token_counts,
)


def _context_tile(tokens):
    # Preserve short-context tile boundaries, then limit relative width.
    width = max(128, 1 << max(0, (tokens - 1).bit_length() - 4))
    return (tokens + width - 1) // width * width


def _expert_load(execution, schedule, identity, raw, *, active_only=False):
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
        length = schedule.token_count
        if active_only and len(ranks) == 1 and topk:
            occupancy = uniform_active(length, experts, topk, routing, group)
            if occupancy is not None:
                active, used = occupancy
                execution.fast_plans.stats["native_uniform_occupancies"] += 1
                if used < length:
                    execution.fast_plans.stats["saturated_expert_draws"] += 1
                    execution.fast_plans.stats["saturated_expert_tokens"] += length-used
                loads.append(active)
                continue
            # The invocation ID still contains the full token count. A
            # prefix uses the exact same draws as the unabridged invocation.
            # Stop only after every expert has actually appeared.
            length = min(length, (experts*experts.bit_length() + topk-1)//topk)
        counts = uniform_counts(length, experts, topk, routing, group)
        while counts is not None and length < schedule.token_count:
            if 0 not in counts:
                execution.fast_plans.stats["saturated_expert_draws"] += 1
                execution.fast_plans.stats["saturated_expert_tokens"] += schedule.token_count-length
                break
            length = min(schedule.token_count, 2*length)
            counts = uniform_counts(length, experts, topk, routing, group)
        if counts is not None:
            execution.fast_plans.stats["native_uniform_histograms"] += 1
        if counts is None:
            counts = seeded_expert_token_counts(
                schedule.token_count, experts, topk, source_id=routing.source_id,
                root_seed=routing.root_seed, moe_invocation_id=group,
                distribution=routing.distribution, hot_expert_count=routing.hot_expert_count,
                hot_expert_weight=routing.hot_expert_weight)
        if active_only:
            if len(ranks) != 1:
                raise ValueError("active expert counts require an unsharded routing group")
            loads.append(experts - counts.count(0))
            continue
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
    wire_template: InitVar["OperatorGraph | None"] = None

    def __post_init__(self, wire_template):
        if wire_template is not None:
            if (self.edges is not wire_template.edges or self.remote is not wire_template.remote
                    or not self.remote or tuple(t[:-1] for t in self.wire)
                    != tuple(t[:-1] for t in wire_template.wire)):
                raise ValueError("a payload update requires identical transfer slots and dependencies")
            # Keep an independent relay identity but share the large,
            # immutable successor and dependency arrays across widths.
            object.__setattr__(self, "live", replace(wire_template.live))
            object.__setattr__(self, "native", None)
            object.__setattr__(self, "instructions", ())
            return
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


@dataclass(slots=True)
class ProjectionClass:
    """Cell-local evidence from distinct native W1 or W2 projections."""

    spec: object
    device: object
    axis: tuple
    seconds: float
    checked: bool = False
    rejected: bool = False
    reused: int = 0

    def observe(self, axis, seconds, stats):
        # Verify new native evidence against the original reference. Never
        # train on an estimate or allow the acceptance window to drift.
        if self.rejected or self.axis == axis:
            return
        self.reused = 0
        if abs(seconds - self.seconds) > self.seconds * 0.0002:
            self.rejected = True
            stats["projection_classes_rejected"] += 1
        elif not self.checked:
            self.checked = True
            stats["projection_classes_checked"] += 1


class ExpertServices:
    """Factor the current routed expert services out of the attention graph.

    For identical homogeneous weights on a linear shard, only the sorted
    local histogram is reused. Each sample is an individual native operator
    service. Unknown loads go through native lowering to obtain a new sample.
    """
    def __init__(self):
        self.services = OrderedDict()
        self.programs = OrderedDict()
        self.fp8_decode = OrderedDict()
        self.shard_samples = OrderedDict()
        self.projection_samples = OrderedDict()
        self.projection_classes = OrderedDict()
        self.draw = None
        self.placement = {}

    def _valid_draw(self, counts, n, k, width):
        """Ranks in one stage consume the very same immutable histogram."""
        if type(counts) is not tuple:
            return False
        domain = n, k, width
        if self.draw is None or counts is not self.draw[0] or domain != self.draw[1]:
            if (len(counts) != width or sum(counts) != n*k
                    or any(type(c) is not int or not 0 <= c <= n for c in counts)):
                return False
            self.draw = counts, domain
            self.placement.clear()
        return True

    def _placement(self, spec, counts):
        """Share the canonical expert axis between W1 and W2."""
        width = spec.shape["experts"]
        if not self._valid_draw(counts, spec.shape["tokens"], spec.shape["topk"], width):
            raise ValueError("projection changed its routing domain")
        owned = tuple(spec.attributes["owned_experts"])
        parts = self.placement.get(owned)
        if parts is None:
            if not owned or not 0 <= owned[0] <= owned[-1] < width or owned != tuple(range(owned[0], owned[-1]+1)):
                raise ValueError("projection requires a contiguous expert shard")
            a, b = owned[0], owned[-1] + 1
            # The same class as canonical_expert_axis, without materializing
            # two zero-filled vectors on every exact service hit.
            local = tuple(filter(None, counts[a:b]))
            outside = tuple(sorted(filter(None, counts[:a]+counts[b:]), reverse=True))
            parts = self.placement[owned] = local, outside
        return parts

    @staticmethod
    def _decode_shape(shape):
        pool, rows, ids = shape
        if any(phase != "decode" or q != 1 for phase, _, q, _ in rows):
            return None
        return pool, tuple(row[1] for row in rows), ids

    def refresh_fp8(self, shape, raw, execution, contexts, schedule):
        # The context profile validates all non-expert operators and owns
        # the source KV binding. Never reuse an old draw or its duration.
        key = self._decode_shape(shape)
        program = self.fp8_decode.get(key)
        if program is None:
            return None
        profile, groups = program
        current = contexts.refresh(profile, schedule, execution)
        if current is None:
            return None
        graph = profile[0]
        prices = list(current)
        for stage, spec, positions, formula in groups:
            try:
                if formula is None:
                    value = self._price(spec, raw[stage], execution, graph.remote)
                else:
                    from astermind.engine.clock import ticks
                    seconds = formula.seconds(raw[stage])
                    value = ticks(seconds) if graph.remote else seconds
                    execution.fast_plans.stats["expert_formula_calls"] += 1
            except (ValueError, NotImplementedError):
                return None
            for i in positions:
                prices[i] = value
            execution.fast_plans.stats["expert_kernel_predictions"] += 1
        self.fp8_decode.move_to_end(key)
        return graph, tuple(prices)

    @staticmethod
    def _price(spec, counts, execution, remote, *, tokens=None):
        # Rebuild just this routed kernel. Keep original expert IDs, the
        # placement and the full per-expert draw, including inactive experts.
        from astermind.engine.clock import ticks
        from src.serving.kernel_lowering.kernel_predict import _predict_with_memory
        owned = spec.attributes["owned_experts"]
        local = [0] * len(counts)
        for j in owned:
            local[j] = counts[j]
        shape = spec.shape if tokens is None else dict(spec.shape, tokens=tokens)
        updated = replace(spec, shape=shape, attributes=dict(
            spec.attributes, tokens_per_expert=counts, local_tokens_per_expert=tuple(local)))
        service = _predict_with_memory(updated, execution.hardware_by_id[spec.hardware_id],
                                       execution.prediction_method, None).t_total_s
        return ticks(service) if remote else service

    def price_projection(self, spec, counts, execution, remote, *, approximate=False, policy=None):
        """Rebind an unbound physical expert projection at a fixed Decode width.

        Preserve the native grouped-projection equivalence class. In particular
        two draws with the same number of active experts can issue different
        M tiles. Cache only after the native selector confirms the launch.
        """
        from astermind.engine.clock import ticks
        from src.kernel.launch_config.select_launch_config import select_launch_config
        from src.kernel.predictors.fused_moe import canonical_expert_axis
        from src.serving.kernel_lowering.kernel_predict import _predict_with_memory

        device = execution.hardware_by_id[spec.hardware_id]
        attrs = spec.attributes
        parts = self._placement(spec, counts)
        identity = id(spec), id(device), execution.prediction_method, bool(remote), policy
        key = identity, parts
        cache = self.projection_samples
        found = cache.get(key)
        if found is not None:
            cache.move_to_end(key)
            execution.fast_plans.stats["projection_service_hits"] += 1
            return found[2]
        axis, local = canonical_expert_axis(counts, attrs["owned_experts"])
        updated = dict(attrs, tokens_per_expert=axis, local_tokens_per_expert=local)
        selection = updated if policy is None else dict(updated, launch_policy=policy)
        try:
            launch = select_launch_config(spec.hardware_id, spec.kind, spec.shape, spec.dtype,
                                          spec.variant, selection, hardware=device)
        except KeyError as exc:
            raise ValueError("projection requires additional source inputs") from exc
        if launch != spec.launch:
            raise ValueError("routing changed the selected projection")
        # Only an opt-in Decode projection can combine distinct canonical
        # axes. Re-select the native launch first. Each populated expert
        # must fit one M tile. Preserve the rank, local work and weight
        # count; a different chip, launch, role or shape has its own spec.
        group = evidence = None
        stats = execution.fast_plans.stats
        if approximate and spec.shape["tokens"] > 1:
            tiles = getattr(getattr(launch, "tiling", None), "tile_shape", None)
            tile = tiles.get("m") if isinstance(tiles, Mapping) else None
            active = parts[0]
            if type(tile) is int and spec.shape["tokens"] <= tile and active:
                group = identity, sum(active), len(active)
                evidence = self.projection_classes.get(group)
                if evidence is not None:
                    self.projection_classes.move_to_end(group)
                    if evidence.checked and not evidence.rejected and evidence.reused < 32:
                        evidence.reused += 1
                        stats["projection_class_hits"] += 1
                        return ticks(evidence.seconds) if remote else evidence.seconds
        current = replace(spec, attributes=updated)
        cost = _predict_with_memory(current, device, execution.prediction_method, None).t_total_s
        if group is not None:
            if evidence is not None:
                evidence.observe(parts, cost, stats)
            elif cost > 0:
                self.projection_classes[group] = ProjectionClass(spec, device, parts, cost)
                if len(self.projection_classes) > 2048:
                    self.projection_classes.popitem(last=False)
        result = ticks(cost) if remote else cost
        # Strong references tie both identities to this Cell's service table.
        cache[key] = spec, device, result
        if len(cache) > 2048:
            cache.popitem(last=False)
        execution.fast_plans.stats["projection_service_predictions"] += 1
        return result

    def price_shard(self, spec, counts, execution, remote):
        """Reuse one unbound expert kernel at a fixed shard and query size.

        _shard_kernels already checked the launch, transfer and memory
        contracts against the original native prediction. For unbound
        mathematical kernels, work scales with routed rows and weight
        reads with active experts. Recompute both for each rank. Require
        an independent native witness before merging different draws.
        """
        attrs = spec.attributes
        owned = attrs["owned_experts"]
        n = spec.shape.get("tokens")
        if (spec.launch is not None or attrs.get("expert_weight_tile_rows") is not None
                or not attrs.get("mathematical_program") or not owned
                or spec.anonymous_l2_dirty_bytes or spec.l2_execution_context.same_program_operand_replays
                or type(n) is not int or n <= 0 or type(spec.shape.get("topk")) is not int
                or not self._valid_draw(counts, n, spec.shape["topk"], len(attrs["tokens_per_expert"]))
                or tuple(owned) != tuple(range(owned[0], owned[-1] + 1))):
            return self._price(spec, counts, execution, remote)
        device = execution.hardware_by_id[spec.hardware_id]
        local = counts[owned[0]:owned[-1] + 1]
        axis = sum(local), len(local) - local.count(0)
        # Hold strong references with the key so object IDs cannot be recycled.
        key = id(spec), id(device), execution.prediction_method, bool(remote), n, axis
        cache, stats = self.shard_samples, execution.fast_plans.stats
        old = cache.get(key)
        if old is not None:
            cache.move_to_end(key)
            _, _, prior, witness = old
            if witness is None or witness == counts:
                stats["shard_class_hits"] += 1
                return prior
        cost = self._price(spec, counts, execution, remote)
        stats["shard_class_predictions"] += 1
        if old is None:
            cache[key] = spec, device, cost, counts
            if len(cache) > 1024:
                cache.popitem(last=False)
        elif witness is not False:
            if cost == prior:
                cache[key] = spec, device, cost, None
                stats["shard_classes_checked"] += 1
            else:
                cache[key] = spec, device, None, False
                stats["shard_classes_rejected"] += 1
        return cost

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

    def observe(self, execution, shape, loads, calls, graph, prices, contexts, schedule, prompt_experts=None):
        pool = execution.deployment.worker_pools[shape[0]]
        parallel = pool.parallel_plan.config
        stages = {rank: s for s in range(parallel.pipeline_parallel_size)
                  for rank in pool.physical_ranks_for_pipeline_stage(s)}
        groups, samples, specs = {}, {}, {}
        fixed_load_only = False
        base = list(prices)
        for i, call in enumerate(calls):
            spec = call.kernel_spec
            if spec.kind is KernelKind.COMMUNICATION:
                if spec.transfer.operation not in ("send_recv", "all_reduce", "all_gather"):
                    return
            if spec.kind is not KernelKind.FUSED_MOE:
                continue
            attr = spec.attributes
            if (spec.variant != "routed_experts" or attr.get("routed_weight_dtype") not in ("bf16", "fp16", "fp8")
                    or not all(field in attr for field in ("local_tokens_per_expert", "expert_rank",
                                                           "owned_experts", "expert_parallel_size"))):
                return
            stage = stages[call.rank]
            fixed_load_only |= attr["routed_weight_dtype"] == "fp8"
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
            if attr["routed_weight_dtype"] == "fp8":
                portable = (attr.get("mathematical_program") == "block_fp8_swiglu_v1"
                            and attr["expert_parallel_size"] == 1 and call.source_launches is None)
            else:
                portable = attr.get("mathematical_program") == "unquantized_bf16_grouped_swiglu_v1"
            if (not portable
                    or spec.launch is not None or call.memory_bindings is not None
                    or tuple(attr["owned_experts"]) != tuple(range(rank * width, (rank+1) * width))
                    or "tokens_per_expert" not in attr or spec.anonymous_l2_dirty_bytes
                    or specs.setdefault(group, spec) != spec):
                specs[group] = None
            base[i] = None
        if not groups:
            return
        # A launch, side-stream penalty or memory context can invalidate a
        # stand-alone prediction. Verify the seed before enabling new loads.
        formulas = {}
        for group, spec in specs.items():
            if spec is not None:
                try:
                    from astermind.engine.clock import ticks
                    seconds = self._price(spec, spec.attributes["tokens_per_expert"], execution, False)
                    check = ticks(seconds) if graph.remote else seconds
                except (ValueError, NotImplementedError):
                    check = None
                if check != prices[groups[group][0]]:
                    specs[group] = None
                elif fixed_load_only and execution.prediction_method in ("midlayer", "roofline"):
                    from .decode_costs import ExpertFP8
                    formulas[group] = ExpertFP8.build(spec, execution.hardware_by_id[spec.hardware_id], seconds)
        if fixed_load_only:
            if prompt_experts is not None and all(formulas.get(g) is not None for g in groups):
                prompt_experts.extend((g[0], formulas[g], tuple(indices)) for g, indices in groups.items())
            # Physical recipes, EP layouts and source-bound kernels still
            # require exact routing equivalence. Only a validated unbound
            # mathematical kernel may be repriced for a new routing vector.
            key = self._decode_shape(shape)
            if (key is None or any(s is None or s.attributes["routed_weight_dtype"] != "fp8"
                                   for s in specs.values())):
                return True
            profile = contexts.observe((shape[0], shape[1], loads, shape[2]),
                                       schedule, calls, graph, prices, execution)
            if profile is not None:
                self.fp8_decode[key] = profile, tuple(
                    (g[0], specs[g], tuple(indices), formulas.get(g)) for g, indices in groups.items())
                if len(self.fp8_decode) > 16:
                    self.fp8_decode.popitem(last=False)
            return False  # context profile already attempted above
        self.services.update(samples)
        while len(self.services) > 1024:
            self.services.popitem(last=False)
        self.programs[shape] = (graph, tuple(base), tuple(groups.items()), specs)
        if len(self.programs) > 64:
            self.programs.popitem(last=False)
        return True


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
        self.widths = DecodeWidths(execution)
        self.approximate_decode = False
        self.approximate_prefill = False
        self.prompts = PromptPrograms(execution)
        self.phase_plans = PhasePlans()
        self.reuse = ServiceReuse()
        self.attention = AttentionPrograms()
        self.mean_anchor = None
        self.single_loads = {}
        self.contexts = ContextPrograms()
        self.rows = RowProfiles()
        self.decode = OrderedDict()
        self.routing_identity = ((execution.model.expert_routing_assumption_semantics_sha256
                                  or execution.model.config_sha256) if execution.model.num_experts else None)
        self.enabled = (not execution.host_launch_profiles and not execution.host_runtime_prepare_profiles
                        and execution._prediction_memo is not None and not execution.fresh_kernel_predictions)

    def active_experts(self, schedule):
        self.stats["service_routed_draws"] += 1
        return _expert_load(self.execution, schedule, self.routing_identity, [], active_only=True)

    def prediction_inputs(self, step):
        """Make the existing anonymous MLA embedding fallback visible before template lookup.

        Some grouped schedulers carry lengths only. prepare_scheduled_step
        already lowers their missing IDs as a tuple of vLLM dummy tokens.
        Only the Fast predictor gets this view. The original backend step
        is still passed to the scheduler, storage and continuation checks.
        """
        from src.serving.schedule.schedule_step import BackendStep
        if (not (self.approximate_decode or self.approximate_prefill)
                or type(step) is not BackendStep or step.embedding_token_ids is not None
                or step.embedding_token_source is not None or step.model_source_inputs is not None
                or self.execution.model.attention_layout == "standard_gqa"
                or step.schedule.attention_kv_layout != "mla" or not step.schedule.requests):
            return step
        from src.serving.backend.vllm import VLLMSchedulerConfig
        ids = (VLLMSchedulerConfig.dummy_token_id,) * step.schedule.token_count
        self.stats["length_only_inputs"] += 1
        return replace(step, embedding_token_ids=ids, embedding_token_source="vllm_length_only_simulation")

    def key(self, step, requests=None):
        self.current_counts = []
        schedule = step.schedule
        self.attention.current = None
        self.attention.source = (hybrid_state(step, self.execution.model, self.execution.runtime_inputs)
                                 if step.model_source_inputs is not None and schedule.requests else None)
        if (not self.enabled or (step.model_source_inputs is not None and self.attention.source is None)
                or not schedule.requests or schedule.preempted_request_ids
                or any(e.action.value in ("load", "store", "evict") for e in step.kv_cache_events)):
            return None
        rows = []
        for r in schedule.requests:
            if (r.resumed_from_preemption or r.recomputed_tokens or r.prefix_replay_tokens
                    or r.mtp_proposed_tokens or r.mtp_proposer_tokens or r.mtp_verified_tokens):
                return None
            q = r.scheduled_tokens
            # Prefill with the same query can have a different attention DAG
            # even inside one Decode tile (notably an empty vs cached prefix).
            length = r.computed_tokens + q
            rows.append((r.phase, r.data_parallel_rank, q,
                         length if r.phase == "prefill" else _context_tile(length)))
        execution = self.execution
        pool = execution.deployment.worker_pools[schedule.pool_name]
        parallel = pool.parallel_plan.config
        if parallel.data_parallel_size != 1:
            return None
        # Explicit token content can change the vocabulary-shard work.
        source = getattr(step, "embedding_token_source", None)
        ids = None if source == "vllm_length_only_simulation" else step.embedding_token_ids
        routing = ()
        if execution.model.num_experts:
            if (execution.runtime_inputs.expert_routing.source_kind != "explicit_assumption"
                    or execution.model.num_experts % parallel.expert_parallel_size):
                return None
            if (requests is not None and self.approximate_prefill and self.attention.queries.samples
                    and self.attention.source is None and ids is None and not parallel.enable_expert_parallel
                    and parallel.expert_parallel_size == 1 and schedule.token_count >= 64
                    and any(r[0] == "prefill" for r in rows)):
                # Only templates with checked, unsharded mathematical experts
                # may ask for active counts in place of the full histogram.
                # A miss continues through the ordinary draw and lowering.
                self.query_entry = self.attention.query_from_schedule(self, step, requests)
                if self.query_entry is not None:
                    return None
            # One unsplit top-k draw activates exactly k distinct experts.
            # On a repeat only the histogram enters the existing program
            # key. A miss still builds the real, ordered expert IDs below.
            if (rows[0][0] == "decode" and len(rows) == 1 and rows[0][2] == 1
                    and not parallel.enable_expert_parallel and parallel.expert_parallel_size == 1
                    and execution.runtime_inputs.expert_routing.distribution == "maximum_entropy_uniform_topk_v1"):
                model = execution.model
                k, n = model.num_experts_per_tok, model.num_experts
                slots = parallel.pipeline_parallel_size
                geometry = n, k, slots
                loads = self.single_loads.get(geometry)
                if loads is None and 0 < k <= n:
                    loads = (((0,) * (n-k) + (1,) * k,),) * slots
                    self.single_loads[geometry] = loads
                if loads is not None:
                    exact = (schedule.pool_name, tuple(rows), loads, ids)
                    if exact in self.entries:
                        self.stats["single_expert_histograms"] += 1
                        return exact
            if self.attention.source is None and self.reuse.formula(self, schedule, rows, ids):
                return None
            if ids is None and self.attention.source is None:
                self.decode_entry = self.attention.uniform_decode(self, step, tuple(rows), parallel)
                if self.decode_entry is not None:
                    return None
            routing = _expert_load(execution, schedule, self.routing_identity, self.current_counts)
        return schedule.pool_name, tuple(rows), routing, ids

    def lookup(self, step, requests=None):
        self.pending = None
        self.phase_plans.capture = None
        self.phase_plans.prefix = None
        self.repeat_entry = None
        self.mean_anchor_used = False
        self.query_entry = None
        self.decode_entry = None
        self.reuse.begin(step, self)
        key = self.key(step, requests)
        self.repeat_key = key
        if self.decode_entry is not None:
            if self.reuse.span:
                self.repeat_entry = self.decode_entry
            self.stats["approximate_decode_steps"] += 1
            self.stats["service_mean_load_hits"] += 1
            return self._bind(step, self.decode_entry)
        if self.query_entry is not None:
            return self._bind(step, self.query_entry)
        if self.mean_anchor_used:
            if self.mean_anchor[3] >= 0:
                self.repeat_entry = self.mean_anchor[2]
            return self._bind(step, self.mean_anchor[2])
        if key is None:
            self.stats["program_bypass"] += 1
            return None
        if self.attention.source is not None:
            # Hybrid cache addresses must never enter a length-only lookup.
            entry = self.attention.lookup(self, step, key)
            if self.attention.current is None:
                return None
            if entry is not None:
                return self._bind(step, entry)
            self.pending = (step.schedule, key, None, None)
            self.stats["program_misses"] += 1
            return None
        measured = self.reuse.lookup(self, step, key)
        if measured is not None:
            if self.reuse.span:
                self.repeat_entry = measured
            return self._bind(step, measured)
        entry = self.entries.get(key)
        if entry is not None:
            self.entries.move_to_end(key)
        elif key[2]:
            shape = key[0], key[1], key[3]
            entry = self.experts.bind(shape, key[2], self.current_counts, self.execution)
            if entry is not None:
                self.stats["expert_rebinds"] += 1
                if entry[0].remote:
                    # Reuse the same individual services on an exact repeat
                    # of the routed load. Never specialize a network rate.
                    self.entries[key] = entry
                    if len(self.entries) > self.capacity:
                        self.entries.popitem(last=False)
        if entry is None and self.contexts.profiles:
            entry = self.contexts.lookup(key, step.schedule, self.execution)
            if entry is not None:
                self.stats["kv_context_rebinds"] += 1
                self.entries[key] = entry
                if len(self.entries) > self.capacity:
                    self.entries.popitem(last=False)
        if entry is None and key[2] and self.experts.fp8_decode:
            entry = self.experts.refresh_fp8(shape, self.current_counts, self.execution,
                                            self.contexts, step.schedule)
            if entry is not None:
                self.stats["expert_rebinds"] += 1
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
        if entry is None and self.approximate_decode and not key[2] and self.widths.samples:
            projected = self.widths.lookup(dense_key(key))
            if projected is not None:
                (graph, values, _), _ = projected
                self.stats["decode_width_projections"] += 1
                self.stats["approximate_decode_steps"] += 1
                entry = graph, values
        prompt = None
        if entry is None and self.approximate_prefill:
            prompt = prompt_shape(step, key, self.execution)
            if prompt is not None:
                entry = self.prompts.lookup(prompt, step.schedule, self.current_counts)
                if entry is not None:
                    self.stats["prefill_projections"] += 1
                    if any(r.phase == "decode" for r in step.schedule.requests):
                        self.stats["mixed_projections"] += 1
        row_key = None
        if entry is None and not key[2]:
            row_key = projection_key(step)
            if row_key is not None:
                entry = self.rows.lookup(row_key, step.schedule)
                if entry is not None:
                    self.stats["row_projections"] += 1
        if entry is None and prompt is not None and self.prompts.policy is not None:
            entry = self.prompts.project_isl(prompt, step.schedule, self.current_counts)
            if entry is not None:
                self.stats["local_program_reuses"] += 1
                self.entries[key] = entry
                if len(self.entries) > self.capacity:
                    self.entries.popitem(last=False)
        if entry is None and prompt is not None:
            entry = self.prompts.bind_template(prompt, step.schedule, self.current_counts)
            if entry is not None:
                self.stats["prompt_template_hits"] += 1
                if any(r.phase == "decode" for r in step.schedule.requests):
                    self.stats["mixed_template_hits"] += 1
        if entry is None and prompt is not None and self.prompts.mixed:
            entry = self.prompts.bind_mixed(prompt, step.schedule, self.current_counts)
            if entry is not None:
                self.stats["mixed_input_hits"] += 1
        if entry is None:
            self.attention.prepare(self, step)
            self.pending = (step.schedule, key, row_key, prompt)
            self.stats["program_misses"] += 1
            return None
        if self.approximate_decode and self.entries.get(key) is entry:
            self.repeat_entry = entry
            self.repeat_key = key
        return self._bind(step, entry)

    def repeat_limit(self, step, limit):
        """Number of *additional* one-token steps with unchanged services."""
        if self.repeat_entry is None or not self.approximate_decode:
            return 0
        if self.reuse.span is not None:
            return min(limit, self.reuse.span)
        rows = step.schedule.requests
        lengths = tuple(r.computed_tokens + 1 for r in rows)
        if self.mean_anchor_used:
            from astermind.engine.clock import ticks
            program, prices, (graph, _), budget = self.mean_anchor
            clock = ticks if graph.remote else float
            # Fixed width, uniform top-k. Each MLA service is monotone in
            # total KV length. Check the far endpoint against the *anchor*.
            while limit >= 2:
                future = tuple(x + limit for x in lengths)
                if all(abs(clock(g.formula.seconds(future)) - p) <= budget
                       for g, p in zip(program[0][2], prices)):
                    return limit
                limit //= 2
            return 0
        if self.execution.model.num_experts:
            pool = self.execution.deployment.worker_pools[step.schedule.pool_name]
            cfg = pool.parallel_plan.config
            routing = self.execution.runtime_inputs.expert_routing
            if (len(rows) != 1 or cfg.enable_expert_parallel or cfg.expert_parallel_size != 1
                    or routing.distribution != "maximum_entropy_uniform_topk_v1"):
                return 0
        same_tile = min(_context_tile(x) - x for x in lengths)
        if limit > same_tile and self.contexts.profiles:
            span = self.contexts.stable_span(self.repeat_key, self.repeat_entry, lengths, limit)
            if span > same_tile:
                return span
        return min(limit, same_tile)

    def _bind(self, step, entry):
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
        schedule, key, row_key, prompt = sample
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
        if self.attention.source is not None:
            self.attention.observe(self, sample, calls, graph, prices, predictions)
            self.stats["operator_calls"] += len(graph.edges)
            return graph, prices
        self.phase_plans.observe(self.execution, schedule, graph, calls, layout, predictions, prices)
        return self.remember(sample, calls, graph, prices, predictions)

    def remember(self, sample, calls, graph, prices, predictions, decode_ids=None):
        self.attention.observe(self, sample, calls, graph, prices, predictions)
        self.reuse.observe(self, sample, calls, graph, prices, decode_ids)
        schedule, key, row_key, prompt = sample
        step_id = schedule.step_id
        stable_load = True
        prompt_experts = [] if prompt is not None else None
        if key[2]:
            stable_load = self.experts.observe(
                self.execution, (key[0], key[1], key[3]), key[2], calls, graph, prices,
                self.contexts, schedule, prompt_experts)
            if self.approximate_decode and self.experts.fp8_decode:
                shape = self.experts._decode_shape((key[0], key[1], key[3]))
                program = self.experts.fp8_decode.get(shape)
                if program is not None and program[0][0] is graph:
                    self.widths.observe(shape, calls, step_id, program, predictions, decode_ids)
        elif row_key is not None:
            self.rows.learn(row_key, schedule, graph, calls, predictions, prices,
                            self.execution.hardware_by_id)
        elif self.approximate_decode and not self.execution.model.num_experts:
            shape = dense_key(key)
            if shape is not None:
                self.widths.observe(shape, calls, step_id, ((graph, prices, ()), ()), predictions, decode_ids)
        if prompt is not None:
            self.prompts.observe(prompt, schedule, graph, calls, predictions, prices, prompt_experts)
        # ExpertServices validates per-layer shard histograms and allowed
        # collective types before a routed graph can span context tiles.
        if stable_load:
            self.contexts.observe(key, schedule, calls, graph, prices, self.execution)
        self.stats["operator_calls"] += len(graph.edges)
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
