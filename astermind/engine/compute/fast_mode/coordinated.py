"""Reprice representative layers for an Engine-owned, multi-rank plan.

The scheduler still runs every replica. A template describes the full device
graph and the source layers needed to obtain new kernel inputs. It contains
neither a previous batch latency nor an expert routing decision.
"""
from collections import OrderedDict
from contextlib import contextmanager
from copy import copy

from src.serving.workload.traced_forward import trace_layer_inputs

from .phase_plans import PhasePlan
from .programs import OperatorGraph
from .rank_decode import RankDecode
from .live import clock_services


@contextmanager
def _trial(execution):
    """Publish retained input buffers only if this source trace is accepted.

    Source history is run-owned. Replaying a step ID after a rejected trace
    would otherwise be an error, and an idle replica could see the wrong ID.
    Template entries and retained input records are immutable. Copy only
    their indexes, retaining original pool and device identities.
    """
    original = execution._source_program_cache
    temporary = copy(original)
    for name, value in vars(original).items():
        if isinstance(value, dict):
            setattr(temporary, name, value.copy())
    temporary.kimi_input_history = copy(original.kimi_input_history)
    temporary.kimi_input_history.states = original.kimi_input_history.states.copy()
    workspaces = execution._source_workspace_capacity_by_pool
    ports = execution._source_capture_ports
    recorded = execution._recorded_source_program_bound
    execution._source_program_cache = temporary
    execution._source_workspace_capacity_by_pool = workspaces.copy()
    execution._source_capture_ports = ports.copy()
    accepted = False
    def commit():
        nonlocal accepted
        accepted = True
    try:
        yield commit
    finally:
        if not accepted:
            execution._source_program_cache = original
            execution._source_workspace_capacity_by_pool = workspaces
            execution._source_capture_ports = ports
            execution._recorded_source_program_bound = recorded


class CoordinatedPlans:
    """Private to one execution, including retained history and placements."""
    def __init__(self, execution, owners, capacity=8):
        self.execution = execution
        self.owners = owners
        self.capacity = capacity
        self.plans = OrderedDict()
        self.capture = None
        self.stats = execution.fast_plans.stats
        self.decode = RankDecode(execution)

    def _key(self, step, lengths):
        schedule = step.schedule
        if (not self.execution.fast_plans.programs.enabled or step.model_source_inputs is not None
                or not schedule.requests or schedule.preempted_request_ids
                or self.execution._source_program_cache.dspark_sources
                or any(e.action.value in ("load", "store", "evict") for e in step.kv_cache_events)):
            return None
        rows = []
        for r, prompt in zip(schedule.requests, lengths, strict=True):
            if (r.resumed_from_preemption or r.recomputed_tokens or r.prefix_replay_tokens
                    or r.mtp_proposed_tokens or r.mtp_proposer_tokens or r.mtp_verified_tokens):
                return None
            if r.phase == "decode" and r.scheduled_tokens == 1:
                kind = "decode"
            elif r.phase == "prefill" and r.scheduled_tokens > 1:
                kind = ("prefill", bool(r.computed_tokens),
                        r.computed_tokens+r.scheduled_tokens < prompt)
            else:
                return None
            rows.append((r.data_parallel_rank, kind))
        return schedule.pool_name, tuple(rows)

    def prepare(self, step, lengths):
        from ..runtime import prepare_scheduled_step

        self.capture = None
        key = self._key(step, lengths)
        if key is None:
            self.decode.reset()
        if key is not None:
            fast = self.decode.try_step(step)
            if fast is not None:
                return fast
            if key not in self.plans:
                self.capture = key, step.schedule
            else:
                self.plans.move_to_end(key)
                template = self.plans[key]
                if template is not None:
                    result = self._bind(template, step, lengths)
                    if result is not None:
                        return result
                    # Sources which require all layers or changed the DAG
                    # retain native tracing for this phase and replica mix.
                    self.plans[key] = None
                    self.stats["coordinated_fallbacks"] += 1
        return prepare_scheduled_step(self.execution, step, lengths)

    def _bind(self, template, step, lengths):
        from ..runtime import prepare_scheduled_step

        execution = self.execution
        with _trial(execution) as commit:
            try:
                with trace_layer_inputs(template.layers):
                    plan = prepare_scheduled_step(execution, step, lengths)
                current = template.bind(execution, step, plan, self.owners)
            except (NotImplementedError, ValueError):
                # The full source runs next and must independently validate.
                return None
            if current is None:
                return None
            graph, services, calls, _ = current
            timed = graph.bind(step.schedule.step_id, services)
            self.decode.observe(graph, calls, services)
            commit()
        self.stats["coordinated_hits"] += 1
        self.stats["coordinated_source_calls"] += len(plan.calls)
        self.stats["coordinated_logical_calls"] += len(calls)
        self.stats["isl_plans" if graph.remote else "compact_plans"] += 1
        return timed

    def observe(self, calls, layout, prices):
        if self.capture is None and self.decode.pending is None:
            return
        capture = self.capture
        schedule = capture[1] if capture else self.decode.pending
        self.capture = None
        if not all(c.call_id.startswith(schedule.step_id + ":") for c in calls):
            return
        graph = OperatorGraph.compile(calls, layout, schedule.step_id)
        # Independent remote branches can contend. Keep the original
        # event order in that case, and always resubmit real transfers.
        if graph.remote and not graph.ordered_transfers():
            return
        if self.decode.pending is not None:
            services = tuple(None if j in graph.remote else prices[c.call_id].t_total_s
                             for j, c in enumerate(calls))
            self.decode.observe(graph, calls, clock_services(services) if graph.remote else services)
        if capture is None:
            return
        key = capture[0]
        template = PhasePlan.compile(
            self.execution, schedule, graph, calls, layout, prices,
            retain_stage_ends=True, record_pattern=False)
        self.plans[key] = template if template and template.layers else None
        if len(self.plans) > self.capacity:
            self.plans.popitem(last=False)
        if self.plans[key] is not None:
            self.stats["coordinated_templates"] += 1
