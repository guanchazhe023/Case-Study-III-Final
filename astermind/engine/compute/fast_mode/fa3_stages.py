"""Cell-local projection of the steady part of a FlashAttention CTA.

Keep the original launch, causal work partition, split counts, cold operands,
first wave, metadata, capacity floors and list schedule. Only the task's
interior loop over repeated KV panels can be replaced by a calibrated slope.
"""
from collections import OrderedDict
from math import isfinite
from types import FunctionType

from src.kernel.predictors import flash_attn as fa

from .native import schedule_ctas


def _local(predict, **bindings):
    if (not isinstance(predict, FunctionType) or any(
            key not in predict.__code__.co_names
            or predict.__globals__.get(key) is not getattr(fa, key, None)
            for key in bindings)):
        return predict
    local = FunctionType(predict.__code__, {**predict.__globals__, **bindings},
                         predict.__name__, predict.__defaults__, predict.__closure__)
    local.__kwdefaults__ = predict.__kwdefaults__
    return local


def _with_stage_solver(predict, solver):
    """Bind the upstream scalar leaf privately, without patching its module.

    Uni3Sim exposes the full source schedule but has no evaluator argument
    for the individual task. A private function namespace lets the Fast
    worker call that exact schedule while Detail retains its own globals.
    Decline unfamiliar entry points and implementations.
    """
    return _local(predict, _fa3_gqa_capacity_task_cost=solver)


def _schedule(costs, workers, *, first_read_prefix_costs=None):
    if first_read_prefix_costs is None and len(costs) >= 256 and isinstance(costs, (list, tuple)):
        loads = schedule_ctas(costs, workers)
        if loads is not None:
            return loads
    return fa._fa3_list_schedule(costs, workers, first_read_prefix_costs=first_read_prefix_costs)


def _one_head(q, kv, **kw):
    # Only used for a single noncausal equal-head request. The source
    # enumerates head -> split -> M. The split geometry, including empty
    # slots, is identical for every head in this launch.
    if len(q) != 1 or kw["causal"] or kw["heads"] != kw["kv_heads"]:
        raise ValueError("incompatible repeated head geometry")
    kw["heads"] = kw["kv_heads"] = 1
    return fa._fa3_gqa_source_tasks(q, kv, **kw)


def stages_for(execution):
    plans = execution.fast_plans
    series = getattr(plans, "gqa_stages", None)
    if series is None:
        plans.gqa_stages = series = PanelSeries(plans.stats)
    return series


class PanelSeries:
    """A bounded collection of single-task slopes, private to one executor."""
    def __init__(self, stats):
        self.stats = stats
        self.services = OrderedDict()
        self.short_tasks = {}
        self.original = fa._fa3_gqa_capacity_task_cost
        self.predict = _with_stage_solver(fa._fa3_gqa_observed_prediction, self.cost)
        self.single = _local(fa._fa3_mla_prefill_capacity_costs,
                             _fa3_gqa_source_tasks=_one_head,
                             _fa3_gqa_capacity_task_cost=self.measured)
        self.ordered = _with_stage_solver(fa._fa3_mla_prefill_capacity_costs, self.measured)
        bindings = dict(_fa3_list_schedule=_schedule, _fa3_mla_prefill_capacity_costs=self.capacity)
        self.unsplit = _local(fa._fa3_prefill_prediction, **bindings)
        self.split = _local(fa._fa3_split_prefill_prediction, **bindings)

    def capacity(self, kernel, hardware, splits):
        if (self.single is fa._fa3_mla_prefill_capacity_costs
                or kernel.attributes["causal"] or len(splits) != 1):
            return self.ordered(kernel, hardware, splits)
        costs = self.single(kernel, hardware, splits)
        self.stats["mla_head_expansions"] += 1
        return costs * kernel.shape["num_query_heads"]

    def context(self, spec, device):
        """Price a validated MLA stage with the original task order."""
        if spec.variant == "mla_prefill" and spec.launch is not None:
            if spec.launch.algorithm == fa._FA3_PREFILL_SPLIT_ALGORITHM:
                return self.split(spec, device)
            if spec.launch.algorithm == fa._FA3_PREFILL_ALGORITHM and fa.has_fa3_prefill_source(spec):
                work = fa.fa3_prefill_prediction_work(spec, device)
                with fa.fa3_prefill_source_work(spec, work):
                    return self.unsplit(spec, device)

    def measured(self, panels, rows, first_kv, **services):
        # Unsplit and split MLA use scalar operands. Keep their exact
        # task services separate from extrapolation over GQA panels.
        key = (panels, self.original, rows, first_kv, tuple(services.items()))
        try:
            known = self.short_tasks.get(key)
        except TypeError:
            return self.original(panels, rows, first_kv, **services)
        if known is not None:
            self.stats["mla_task_hits"] += 1
            return known
        value = self.original(panels, rows, first_kv, **services)
        if len(self.short_tasks) >= 1024:
            self.short_tasks.pop(next(iter(self.short_tasks)))
        self.short_tasks[key] = value
        return value

    def cost(self, panels, rows, first_kv, **services):
        # At most two masked panels can precede the steady-state run in
        # the admitted stencil. Keep tails, empty splits and short tiles
        # on the full task solver.
        if (not 1 <= panels <= 512 or services.get("causal_masked_panels", 0) > 2):
            return self.original(panels, rows, first_kv, **services)
        key = (self.original, rows, first_kv, tuple(
            (k, tuple(v.items()) if isinstance(v, dict) else v) for k, v in services.items()))
        try:
            known = self.short_tasks.get((panels, key)) if panels < 16 else self.services.get(key)
        except TypeError:
            return self.original(panels, rows, first_kv, **services)
        if panels < 16:
            # The same short CTA can recur in a different request.
            # Keep its measured service only when all operands,
            # readiness, masks and queue parameters match. The
            # current task partition and list schedule still run.
            if known is not None:
                self.stats["gqa_short_task_hits"] += 1
                return known
            value = self.original(panels, rows, first_kv, **services)
            if len(self.short_tasks) >= 1024:
                self.short_tasks.pop(next(iter(self.short_tasks)))
            self.short_tasks[panels, key] = value
            self.stats["gqa_short_task_samples"] += 1
            return value
        if known is None:
            try:
                a, b, c = (self.original(n, rows, first_kv, **services) for n in (5, 8, 11))
                slope = (c-a)/6
                # Verify a third point and the incremental service, not just
                # total elapsed time which may be dominated by startup.
                if (all(isfinite(t) and t > 0 for t in (a, b, c, slope))
                        and abs(a+c-2*b) <= .001*(c-a)):
                    known = a, slope
                else:
                    known = False
            except (NotImplementedError, ValueError):
                known = False
            self.services[key] = known
            if len(self.services) > 2048:
                self.services.popitem(last=False)
            self.stats["gqa_stage_calibrations"] += 1
        else:
            self.services.move_to_end(key)
        if not known:
            return self.original(panels, rows, first_kv, **services)
        self.stats["gqa_stage_projections"] += 1
        return known[0] + (panels-5)*known[1]
