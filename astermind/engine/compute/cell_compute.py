"""Compute inside the Cell's existing CPU scheduler process.

The Engine owns routing, delivery and the global clock. Prediction consumes
the actual native plan. In request mode the Cell commits local steps within
the Engine's conservative time grant.
"""
from typing import NamedTuple

from .fast_mode.predictor import Predictor, scheduled_rows
from .cell_network import CellNetwork


class CellTiming(NamedTuple):
    replica_tokens: tuple
    replica_logits: tuple
    stage_compute_s: tuple
    communication_s: float | None
    runtime: tuple | None
    io_s: tuple = ()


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
    local: dict


class DetailCompute:
    """Lower and time device kernels for the local or Engine DAG executor."""

    def __init__(self, config, control, paths=None):
        from .runtime import create_midlayer_runtime
        from .executor_base import NetworkBatchExecutor
        if config.data_parallel_size != 1 or config.host_launch_profile_file:
            raise ValueError("detail Cell worker requires device-only DP1")
        self.config = config
        self.requests = control.specs if hasattr(control, "specs") else control._requests
        _, self.execution, _ = create_midlayer_runtime(config, with_scheduler=False)
        self.network = CellNetwork(paths) if paths else None
        if self.network:
            net = self.network
            self.adapter = NetworkBatchExecutor(net.cell_id, net.loop, net, net.placements)

    def _local_plans(self, step, plan):
        from astermind.engine.comm.native_intra import clear_native_contexts
        from astermind.engine.comm.operator import CommunicationOperator
        from src.kernel.kernel_spec import KernelKind
        net = self.network
        if not net:
            return {}
        prepared = {}
        pool = self.execution.deployment.worker_pools["main"]
        group = pool.physical_ranks_for_pipeline_stage(0)
        step_id = step.schedule.step_id
        if len(group) > 1:
            op = CommunicationOperator("broadcast", None, tuple(self.adapter._device("main", r) for r in group),
                                       step.schedule.token_count * 8, "payload", cell_id=net.cell_id,
                                       task_id=f"{net.cell_id}/main/{step_id}/input/0")
            self.adapter._bind_input_distribution(op, self.execution, pool)
            if not (net.request_mode and net.external(op)):
                prepared[None] = net.detail_plan(op)
        for call in plan.calls:
            if call.kernel_spec.kind is KernelKind.COMMUNICATION:
                op = self.adapter._operator(call, self.execution, step_id)
                if net.request_mode and net.external(op):
                    continue  # ISL routes are resolved at the actual release tick.
                local = net.detail_plan(op)
                if local is not None:
                    prepared[call.call_id] = (op, local)
        clear_native_contexts(net.network, net.cell_id, f"{net.cell_id}/main/")
        return prepared

    def predict(self, step):
        from .runtime import prepare_scheduled_step
        from src.kernel.kernel_spec import KernelKind
        from src.serving.kernel_lowering.execution_timeline import (
            _logical_schedule, _plan_schedule_inputs, call_reserved_resource_ids,
        )
        lengths = tuple(self.requests[r.request_id].input_tokens for r in step.schedule.requests)
        plan = prepare_scheduled_step(self.execution, step, lengths)
        estimates = self.execution.predict_local_plan(plan)
        calls = {}
        for call in plan.calls:
            kind = call.kernel_spec.kind
            link = kind is KernelKind.COMMUNICATION
            if link and call.call_id in estimates:
                raise ValueError("Cell compute cannot charge a communication kernel")
            calls[call.call_id] = TimedCall(
                call.call_id, call.pool_name, call.rank, kind,
                () if link else call_reserved_resource_ids(call),
                None if link else estimates[call.call_id].t_total_s,
                call.kernel_spec.hardware_id, call.kernel_spec.transfer if link else None)
        logical = tuple(_logical_schedule(plan, *_plan_schedule_inputs(plan)))
        if len(logical) != plan.logical_call_count:
            raise ValueError("incomplete Cell kernel schedule")
        return TimedPlan(calls, logical, self.execution.performance_stats(), self._local_plans(step, plan))


class CellCompute:
    def __init__(self, config, control, paths=None):
        self.requests = control.specs if hasattr(control, "specs") else control._requests
        self.predictor = Predictor(**config)
        self.network = CellNetwork(paths) if paths else None
        if self.network:
            self.network.fast_program(self.predictor, config["ranges"])
        self.pending = None

    def predict(self, step):
        lengths = (self.requests[r.request_id].input_tokens for r in step.schedule.requests)
        rows = scheduled_rows(step, lengths)
        seconds = runtime = detail = None
        if self.network and self.network.live:
            estimate, detail = self.predictor.estimate(rows, with_detail=True)
            runtime = self.network.runtime_plan(estimate, detail)
        else:
            estimate = self.predictor.estimate(rows)
            if self.network:
                seconds = self.network.price(estimate)
        self.pending = step.schedule.step_id, estimate, detail
        return CellTiming(estimate.replica_tokens, estimate.replica_logits, estimate.stage_compute_s,
                          seconds, runtime, estimate.io_s)

    def phase_detail(self, step_id):
        if self.pending is None or self.pending[0] != step_id:
            raise RuntimeError("phase request does not match the current Cell batch")
        _, estimate, detail = self.pending
        if detail is None:
            detail = self.predictor.phase_detail(estimate)
            self.pending = step_id, estimate, detail
        return detail

