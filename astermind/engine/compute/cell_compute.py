"""Compute inside the Cell's existing CPU scheduler process.

The Engine owns routing, delivery and the global clock. Prediction consumes
the actual native plan. In request mode the Cell commits local steps within
the Engine's conservative time grant.
"""
from typing import NamedTuple

from .cell_network import CellNetwork


class TimedCall(NamedTuple):
    call_id: str
    pool_name: str
    rank: int
    kind: object
    resources: tuple
    duration: float | None
    hardware_id: str
    transfer: object

    @property
    def kernel_spec(self):
        # KernelSpec includes read-only mapping proxies. A communication
        # kernel is fully specified by the hardware and physical transfer.
        from src.kernel.kernel_spec import KernelSpec
        return KernelSpec(self.kind, self.hardware_id, transfer=self.transfer)


class TimedPlan(NamedTuple):
    calls: dict
    logical: tuple
    stats: dict
    native: dict


def predict_device_plan(plan, execution, owners, *, summary=False, batch_state=None):
    """Preserve Uni3Sim predictions for every call except a real ISL transfer."""
    from src.kernel.kernel_spec import KernelKind

    fast = getattr(execution, "fast_plans", None)
    if fast is not None:
        result = fast.evaluate(plan, execution, owners, summary=summary, batch_state=batch_state)
        if result is not None:
            predictions, external, native = result
            if native is not None:
                return result
            return predictions, external, _native_intervals(plan, execution, predictions)

    external = set()
    if len(set(owners.values())) > 1:
        for call in plan.calls:
            spec = call.kernel_spec
            if spec.kind is not KernelKind.COMMUNICATION:
                continue
            transfer = spec.transfer
            ranks = ((transfer.source_rank, transfer.destination_rank)
                     if transfer.operation == "send_recv" else transfer.participants)
            if len({owners[call.pool_name, rank] for rank in ranks}) > 1:
                external.add(call.call_id)
    if external:
        # Return the original transfer. Each logical occurrence is submitted
        # independently by the executor when all its predecessors have finished.
        predictions = execution.predict_plan(
            plan, communication=lambda key, spec: spec.transfer, external_ids=external)
        return predictions, external, {}

    predictions = execution.predict_plan(plan)
    return predictions, external, _native_intervals(plan, execution, predictions)


def _native_intervals(plan, execution, predictions):
    from src.serving.kernel_lowering.execution_timeline import build_execution_timeline

    timeline = build_execution_timeline(
        plan, predictions, host_launch_profiles=execution.host_launch_profiles,
        runtime_graph_mode="NONE" if execution.host_launch_profiles else None,
        materialize_timeline_details=True)
    # Intervals of repeated calls store the final iteration. Use the expanded
    # traces for those calls to preserve all occurrences and native overlap.
    offsets = {(key, i): pair for repeat in timeline.block_repeats
               for key, intervals in repeat.call_intervals for i, pair in enumerate(intervals)}
    repeated = {key for key, _ in offsets}
    offsets.update({(item.call_id, -1): (item.start_time_s, item.end_time_s)
                    for item in timeline.intervals if item.call_id not in repeated})
    if len(offsets) != plan.logical_call_count:
        raise RuntimeError("incomplete Uni3Sim timeline")
    return dict(offsets=offsets, duration=timeline.duration_s)


class DetailCompute:
    """Lower and time device kernels for the local or Engine DAG executor."""

    def __init__(self, config, control, paths=None):
        from .runtime import create_midlayer_runtime
        if config.data_parallel_size != 1 or config.host_launch_profile_file:
            raise ValueError("detail Cell worker requires device-only DP1")
        self.config = config
        self.requests = control.specs if hasattr(control, "specs") else control._requests
        _, self.execution, _ = create_midlayer_runtime(config, with_scheduler=False)
        self.network = CellNetwork(paths) if paths and not isinstance(paths, dict) else None
        self.owners = (paths if isinstance(paths, dict) else
                       {(p.pool_name, p.rank): p.satellite_id for p in self.network.placements}
                       if self.network else {})

    def predict(self, step):
        from .runtime import prepare_scheduled_step
        from src.kernel.kernel_spec import KernelKind
        from src.serving.kernel_lowering.execution_timeline import (
            _logical_schedule, _plan_schedule_inputs, call_reserved_resource_ids,
        )
        local = self.network and self.network.request_mode
        fast = getattr(self.execution, "fast_plans", None) if local else None
        if fast is not None:
            if step.embedding_token_ids is None:
                step = fast.programs.prediction_inputs(step)
            compiled = fast.programs.lookup(step, self.requests)
            if compiled is not None:
                return compiled
        lengths = tuple(self.requests[r.request_id].input_tokens for r in step.schedule.requests)
        if fast is not None:
            bound = fast.programs.phase_plans.lookup(fast.programs, step, lengths, self.owners)
            if bound is not None:
                return bound
        plan = prepare_scheduled_step(self.execution, step, lengths)
        if local:
            # Same process: hand the original plan directly to RuntimeBatchExecutor.
            return plan

        # Only a batch crossing the process boundary needs a wire representation.
        # MappingProxyType in a native KernelSpec cannot cross the pipe.
        estimates, external, native = predict_device_plan(plan, self.execution, self.owners)
        inputs = _plan_schedule_inputs(plan)
        calls = {}
        for call in plan.calls:
            kind = call.kernel_spec.kind
            link = kind is KernelKind.COMMUNICATION
            estimate = estimates[call.call_id]
            calls[call.call_id] = TimedCall(
                call.call_id, call.pool_name, call.rank, kind,
                call_reserved_resource_ids(call),
                None if call.call_id in external else estimate.t_total_s,
                call.kernel_spec.hardware_id, call.kernel_spec.transfer if link else None)
        logical = tuple(_logical_schedule(plan, *inputs))
        if len(logical) != plan.logical_call_count:
            raise ValueError("incomplete Cell kernel schedule")
        return TimedPlan(calls, logical, self.execution.performance_stats(), native)
