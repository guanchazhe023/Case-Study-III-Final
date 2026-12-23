"""Group scalar MoE routing queries within one native Fast trace."""
from dataclasses import fields, replace

from src.serving.workload import runtime_inputs as inputs
from src.serving.workload.runtime_inputs import ExpertRoutingInput
from .native import uniform_counts


def _native_source(source):
    """Leave custom or instrumented routing implementations with the source."""
    resolve = source.resolve
    if (getattr(resolve, "__func__", None) is not inputs._EXPERT_ROUTING_RESOLVE_IMPLEMENTATION
            or resolve.__code__ is not inputs._EXPERT_ROUTING_RESOLVE_CODE
            or resolve.__defaults__ != inputs._EXPERT_ROUTING_RESOLVE_DEFAULTS
            or resolve.__kwdefaults__ != inputs._EXPERT_ROUTING_RESOLVE_KWDEFAULTS
            or inputs.ExpertRoutingResolution is not inputs._EXPERT_ROUTING_RESOLUTION_TYPE):
        return False
    for owner, functions in ((inputs, inputs._EXPERT_ROUTING_STEP_SHARED_SOURCE),
                             (inputs.ExpertRoutingResolution, inputs._EXPERT_ROUTING_RESOLUTION_SOURCE)):
        for name, fn, code, defaults, keywords in functions:
            if (getattr(owner, name) is not fn or fn.__code__ is not code
                    or fn.__defaults__ != defaults or fn.__kwdefaults__ != keywords):
                return False
    return True


def _uniform_layers(source, layers, *, step_id, schedule_step_sha256, tokens,
                    num_experts, topk, model_config_sha256, pool_name,
                    tensor_parallel_size, expert_parallel_size, expert_placement_strategy,
                    assumption_model_semantics_sha256=None):
    """Use the exact native token draws on a cold trace, including compact traces.

    Group by physical ranks within this invocation only. Use the source's
    record hash, validation and layer rebinding, including an independent
    record for each layer. No routing state survives a change of step.
    """
    if (source.distribution != "maximum_entropy_uniform_topk_v1"
            or not all(type(x) is int and x > 0 for x in (
                tokens, num_experts, topk, tensor_parallel_size, expert_parallel_size))
            or topk > num_experts or expert_placement_strategy != "linear"
            or type(layers) is not tuple or not layers
            or not all(type(x) is str and x for x in (
                step_id, pool_name, expert_placement_strategy, model_config_sha256, schedule_step_sha256))
            or type(assumption_model_semantics_sha256) not in (str, type(None))
            or not _native_source(source)):
        return None
    for r in layers:
        if (type(r) is not tuple or len(r) != 4 or type(r[0]) is not int
                or type(r[1]) is not str or type(r[2]) not in (int, type(None))
                or type(r[3]) is not tuple or len(r[3]) != expert_parallel_size
                or any(type(i) is not int for i in r[3])):
            return None
    inputs._require_sha256("model_config_sha256", model_config_sha256)
    if assumption_model_semantics_sha256 is not None:
        inputs._require_sha256("assumption_model_semantics_sha256", assumption_model_semantics_sha256)
    dims = dict(tokens=tokens, num_experts=num_experts, topk=topk)
    groups = {}
    results = []
    for layer, invocation, _, ranks in layers:
        if ranks in groups:
            results.append(inputs._rebind_validated_routing_resolution(
                groups[ranks], layer_index=layer, invocation=invocation, **dims))
            continue
        group = inputs._shared_routing_group_id(
            step_id=step_id, layer_index=layer, pool_name=pool_name,
            model_config_sha256=assumption_model_semantics_sha256 or model_config_sha256,
            tensor_parallel_size=tensor_parallel_size, expert_parallel_size=expert_parallel_size,
            expert_rank_group=ranks, expert_placement_strategy=expert_placement_strategy, **dims)
        counts = uniform_counts(tokens, num_experts, topk, source, group)
        if counts is None:
            return None
        record = dict(step_id=step_id, layer_index=layer, moe_invocation_id=invocation,
                      schedule_step_sha256=schedule_step_sha256,
                      policy_descriptor_sha256=source.policy_descriptor_sha256)
        provenance = dict(
            **record, schema_version=2, source_kind=source.source_kind, source_id=source.source_id,
            algorithm=source.algorithm, distribution=source.distribution, root_seed=source.root_seed,
            hot_expert_count=None, hot_expert_weight=None, replay_source_sha256=None,
            replay_canonical_payload_sha256=None, mechanism_source="Modeled", validation_status="Projected",
            record_sha256=inputs._routing_record_sha256(**record, **dims, tokens_per_expert=counts))
        checked = inputs.validate_expert_routing_provenance(
            provenance, tokens_per_expert=counts, moe_invocation_id=invocation, **dims)
        first = inputs.ExpertRoutingResolution(counts, checked)
        groups[ranks] = first
        results.append(first)
    return tuple(results)


class _StageRouting(ExpertRoutingInput):
    """Use the source's own resolve_layers for a known pipeline stage.

    Some forward emitters call resolve for every layer. They ask for the
    same draw repeatedly, even when the rank group and step are identical.
    The grouped API still creates and validates a separate provenance record
    for every invocation. Only exact requests for those records can hit.
    """
    __slots__ = ("original", "stages", "model", "step_id", "records", "stats")

    def __init__(self, source, model, stages, step_id, stats):
        # A previous resolve can already have filled cached properties.
        super().__init__(**{f.name: getattr(source, f.name) for f in fields(source) if f.init})
        self.original = source
        self.model = model
        self.stages = stages
        self.step_id = step_id
        self.records = {}
        self.stats = stats

    def resolve_layers(self, layers, **kwargs):
        if kwargs.get("step_id") == self.step_id:
            result = _uniform_layers(self.original, layers, **kwargs)
            if result is not None:
                self.stats["trace_uniform_layers"] += len(result)
                return result
        return self.original.resolve_layers(layers, **kwargs)

    def resolve(self, **arguments):
        layer = arguments.get("layer_index")
        ranks = arguments.get("expert_rank_group")
        if (type(layer) is not int or not 0 <= layer < len(self.stages)
                or type(ranks) is not tuple or any(type(r) is not int for r in ranks)
                or arguments.get("step_id") != self.step_id
                or arguments.get("moe_invocation_id") != f"{self.step_id}:layer-{layer}:moe"
                or arguments.get("moe_layer_ordinal") != self.model.moe_layer_ordinal(layer)
                or any(type(v) not in (str, int, type(None))
                       for k, v in arguments.items() if k != "expert_rank_group")):
            return self.original.resolve(**arguments)
        common = arguments.copy()
        for name in ("layer_index", "moe_invocation_id", "moe_layer_ordinal", "expert_rank_group"):
            common.pop(name, None)
        stage = self.stages[layer]
        key = stage, ranks, frozenset(common.items())
        group = self.records.get(key)
        if group is None:
            candidates = tuple((i, f"{self.step_id}:layer-{i}:moe",
                                self.model.moe_layer_ordinal(i), ranks)
                               for i, s in enumerate(self.stages)
                               if s == stage and self.model.layer_uses_moe(i))
            if len(candidates) < 2 or not any(i == layer for i, *_ in candidates):
                return self.original.resolve(**arguments)
            resolved = self.resolve_layers(candidates, **common)
            group = {row[0]: result for row, result in zip(candidates, resolved, strict=True)}
            self.records[key] = group
            self.stats["grouped_routing_stages"] += 1
        elif layer in group:
            self.stats["grouped_routing_hits"] += 1
        if layer not in group:
            return self.original.resolve(**arguments)
        return group[layer]


def group_trace_inputs(runtime, execution, schedule):
    """The replacement is held only until prepare_scheduled_step returns."""
    source = runtime.expert_routing
    if (type(source) is not ExpertRoutingInput or source.source_kind != "explicit_assumption"
            or schedule.token_count < 16):
        return runtime
    pool = execution.deployment.worker_pools[schedule.pool_name]
    plan = pool.parallel_plan
    layers = plan.layer_to_pipeline_stage
    if (plan.config.data_parallel_size != 1 or not layers
            or len(layers) != execution.model.num_hidden_layers):
        return runtime
    grouped = _StageRouting(source, execution.model, layers, schedule.step_id, execution.fast_plans.stats)
    return replace(runtime, expert_routing=grouped)
