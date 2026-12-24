"""Event-driven external executor consuming the existing unpriced KernelPlan."""
from dataclasses import asdict, replace
from astermind.engine.clock import Time
from astermind.engine.compute.executor_base import NetworkBatchExecutor
from astermind.engine.compute.cell_compute import TimedPlan, predict_device_plan
from astermind.engine.comm.operator import CommunicationOperator
from astermind.engine.comm.native_intra import clear_native_contexts
from astermind.engine.compute.ep_routing import direct_ep_matrices
from astermind.engine.timeline import nanoseconds
from src.kernel.kernel_spec import KernelKind
from src.serving.kernel_lowering.kernel_plan import KernelPlan
from src.serving.kernel_lowering.execution_timeline import (
    _plan_schedule_inputs,_logical_schedule,call_reserved_resource_ids,call_host_lanes,
)


class RuntimeBatchExecutor(NetworkBatchExecutor):
    fast_summary = False
    local_programs = False

    def _publish_completed_batch(self, record, on_complete):
        self.records.append(record)
        on_complete(self.loop.now_s)
        if self._on_batch_complete is not None:
            self._on_batch_complete(record)

    def start_batch(self,cell_id,step_id,components,execution,on_complete,*,token_count,
                    pool_name="main",on_next_batch=None,replica_tokens=None,on_failure=None):
        if cell_id!=self.cell_id or pool_name in self._active:
            raise ValueError("invalid Cell or batch already in flight")
        if (isinstance(components, TimedPlan) and components.native
                and (self.local_programs or (self.fast_summary and components.native.get("whole_cell")))
                and token_count > 0 and replica_tokens == (token_count,)):
            # A private whole-Cell duration already includes input fan-out.
            # Retain the same completion priority, timing and scheduler callbacks.
            self._active.add(pool_name)
            def complete():
                self._active.remove(pool_name)
                self._publish_completed_batch(dict(step_id=step_id, pool_name=pool_name, cell_id=cell_id,
                                                   status="completed",
                                                   native_batch_duration_s=components.native["duration"]), on_complete)
                if self._on_batch_boundary:
                    self._on_batch_boundary()
                if on_next_batch:
                    on_next_batch()
            self.loop.schedule(self.loop.now_s + components.native["duration"], 1, "batch:complete",
                               complete, owner_id=self.cell_id)
            return
        state = dict(alive=True, tasks=set(), pool=pool_name, step=step_id,
                     failure=on_failure, origin=self.loop.now_s, record=None)
        try:
            return self._start_batch(cell_id,step_id,components,execution,on_complete,
                token_count=token_count,pool_name=pool_name,on_next_batch=on_next_batch,
                replica_tokens=replica_tokens,state=state)
        except Exception as error:
            if not state['alive']:raise
            self._abort_batch(state,error)

    def _abort_batch(self,state,error):
        if not state['alive']:
            return
        state['alive']=False
        # Cancellation callbacks may re-enter this method; mark terminal first.
        for identity in tuple(state['tasks']):
            if identity in getattr(self.comm,'tasks',{}):
                self.comm.cancel(identity)
        self._active.discard(state['pool'])
        clear_native_contexts(getattr(self.comm,'network',None),self.cell_id,
                              f"{self.cell_id}/{state['pool']}/{state['step']}/")
        detail=error.model_dump() if hasattr(error,'model_dump') else dict(reason=str(error))
        failure=dict(cell_id=self.cell_id,pool_name=state['pool'],step_id=state['step'],
                     time_s=self.loop.now_s,reason=detail.get('reason',str(error)),communication=detail)
        record=state['record'] or dict(cell_id=self.cell_id,pool_name=state['pool'],step_id=state['step'],
            start_time_ns=nanoseconds(state['origin']),start_time_ticks=str(state['origin'].ticks),calls=[],
            native_communication_duration_charged_s=0.)
        record.update(status='failed',end_time_ns=nanoseconds(self.loop.now_s),
                      end_time_ticks=str(self.loop.now_s.ticks),failure=failure)
        self.records.append(record)
        if state['failure'] is None:
            raise RuntimeError(f"batch communication failed: {failure['reason']}")
        state['failure'](failure)
        if self._on_batch_boundary:self._on_batch_boundary()

    def _submit_batch_task(self,state,operator,callback,identity):
        if not state['alive']:return
        state['tasks'].add(identity)
        try:
            self.comm.submit(operator,callback,lambda error:self._abort_batch(state,error),task_id=identity)
        except Exception as error:
            if not state['alive']:raise
            self._abort_batch(state,error)

    def _start_batch(self,cell_id,step_id,components,execution,on_complete,*,token_count,
                    pool_name,on_next_batch,replica_tokens,state):
        clear_native_contexts(getattr(self.comm,'network',None),self.cell_id,f'{self.cell_id}/{pool_name}/')
        if not isinstance(components,(KernelPlan, TimedPlan)):raise ValueError("runtime requires a kernel plan")
        if execution.host_runtime_prepare_profiles is not None:
            raise NotImplementedError("Host runtime preparation is outside this executor")
        owners = {(p.pool_name, p.rank): p.satellite_id for p in self.placements.values()}
        predictions = inputs = None
        if isinstance(components, KernelPlan):
            if self.fast_summary:
                state["project_first"] = hasattr(self.comm, "transfers")
                predictions, external, native = predict_device_plan(
                    components, execution, owners, summary=True, batch_state=state)
                if "first_plan" in state:
                    components = state.pop("first_plan")
                elif not native and "fast_schedule" not in state:
                    inputs = _plan_schedule_inputs(components)
            else:
                inputs = _plan_schedule_inputs(components)
                predictions, external, native = predict_device_plan(components, execution, owners)
        else:
            native = components.native
            if self.fast_summary:
                from .fast_mode.live import LiveSchedule
            if self.fast_summary and isinstance(components.logical, LiveSchedule):
                external = components.calls
            else:
                external = {key for key, call in components.calls.items() if call.duration is None}
        pool=execution.deployment.worker_pools[pool_name]
        dp=pool.parallel_plan.config.data_parallel_size
        counts=(token_count,) if dp==1 and replica_tokens is None else replica_tokens
        if not counts or len(counts)!=dp or sum(counts)!=token_count or any(type(n) is not int or n<0 for n in counts):
            raise ValueError("input distribution needs valid per-replica token counts")
        ranks=pool.physical_ranks_for_pipeline_stage(0)
        groups=(ranks,) if dp==1 else tuple(dict.fromkeys(pool.physical_rank_group("tensor",
            pool.logical_rank_for_physical_rank(r)) for r in ranks))
        if len(groups)!=dp:raise ValueError("input distribution replica count mismatch")
        self._active.add(pool_name)
        origin=nanoseconds(self.loop.now_s)
        origin_ticks=str(self.loop.now_s.ticks)
        pending=[]
        for replica,(group,count) in enumerate(zip(groups,counts,strict=True)):
            # Uni3Sim owns local input handling. Only an off-satellite
            # distribution needs a separate transfer before the device DAG.
            if count and len({owners[pool_name, rank] for rank in group}) > 1:
                pending.append((replica,CommunicationOperator("broadcast",None,
                    tuple(self._device(pool_name,r) for r in group),count*8,"payload",
                    cell_id=self.cell_id,task_id=f'{self.cell_id}/{pool_name}/{step_id}/input/{replica}')))
        if pending and dp == 1 and self.fast_summary and isinstance(components, TimedPlan):
            from .fast_mode.live import LiveSchedule
            live = components.logical
            transfers = getattr(self.comm, "transfers", None)
            if isinstance(live, LiveSchedule) and transfers is not None:
                binding = transfers.prepare(live, self, step_id, pool_name, execution, components.calls)
                if binding is not None:
                    # Input broadcast is the root dependency, before all
                    # local work. A failure still aborts the whole batch.
                    state["relay_binding"] = binding
                    state["relay_entry"] = pending.pop()[1]
        deliveries=[]
        def start():
            if not state['alive']:return
            if deliveries:self.input_distributions.append(dict(cell_id=cell_id,pool_name=pool_name,step_id=step_id,
                ready_ns=origin,ready_ticks=origin_ticks,completed_ticks=str(self.loop.now_s.ticks),
                completed_ns=nanoseconds(self.loop.now_s),replicas=deliveries))
            try:self._run_plan(step_id,components,inputs,predictions,external,native,execution,pool_name,on_complete,on_next_batch,state,counts)
            except Exception as error:
                if not state['alive']:raise
                self._abort_batch(state,error)
        if not pending:start();return
        left=len(pending)
        def delivered(replica,estimate):
            nonlocal left
            if not state['alive']:return
            deliveries.append(dict(replica=replica,communication_estimate=asdict(estimate)))
            left-=1
            if not left:start()
        for replica,operator in pending:
            if not state['alive']:break
            self._submit_batch_task(state,operator,lambda estimate,r=replica:delivered(r,estimate),
                                    f"{cell_id}/{pool_name}/{step_id}/input/{replica}")

    def _run_plan(self,step_id,plan,inputs,predictions,external,native,execution,pool_name,on_complete,on_next_batch,state,replica_tokens):
        live = None
        if self.fast_summary and isinstance(plan, TimedPlan) and not native:
            from .fast_mode.live import LiveSchedule
            if isinstance(plan.logical, LiveSchedule):
                live = plan.logical
        if self.fast_summary and (native or live is not None):
            # Private request workers discard per-call records. No global
            # time advance until the usual completion event actually fires.
            def complete_local():
                if not state["alive"]:
                    return
                state["alive"] = False
                clear_native_contexts(getattr(self.comm, 'network', None), self.cell_id,
                                      f'{self.cell_id}/{pool_name}/{step_id}/')
                self._active.remove(pool_name)
                self._publish_completed_batch(dict(step_id=step_id, pool_name=pool_name,
                                                   cell_id=self.cell_id, status="completed",
                                                   native_batch_duration_s=native.get("duration")), on_complete)
                if self._on_batch_boundary:
                    self._on_batch_boundary()
                if on_next_batch:
                    on_next_batch()
            if live is not None:
                live.start(self, step_id, pool_name, execution, plan.calls, state, complete_local)
            else:
                self.loop.schedule(self.loop.now_s + native["duration"], 1, "batch:complete",
                                   complete_local, owner_id=self.cell_id)
            return
        start_time=self.loop.now_s
        start_ns=nanoseconds(start_time)
        timed = isinstance(plan, TimedPlan)
        if timed:
            calls, logical = plan.calls, plan.logical
            routed = {}
        else:
            if "fast_schedule" in state:
                calls = {call.call_id: call for call in plan.calls}
                logical = state["fast_schedule"]
            else:
                calls=inputs[1]
                logical=tuple(_logical_schedule(plan,*inputs))
            routed = direct_ep_matrices(
                calls, execution, pool_name, step_id,
                replica_tokens=replica_tokens, source_nodes=plan.wide_ep_source_nodes,
            ) if external else {}
        host_end={};gaps=None
        if not native and execution.host_launch_profiles:
            from src.serving.kernel_lowering.execution_timeline import _DeviceLaunchGapTracker,eager_host_ready_times
            gaps=_DeviceLaunchGapTracker(execution.host_launch_profiles)
            host_end={k:Time(t) for k,t in eager_host_ready_times(inputs[0],tuple(k for k,_,_,_ in logical),execution.host_launch_profiles).items()}
        rows={};last={};successors={};remaining={};operators={};records=[]
        # Without a host launch profile, every node has the same release floor.
        # The final predecessor callback already runs at max(predecessor ends).
        launch_times = {} if gaps is not None else None
        end_times = {}
        zero = Time()
        start_ticks = str(start_time.ticks)
        for key,deps,position,_ in logical:
            call=calls[key[0]]
            kind = call.kind if timed else call.kernel_spec.kind
            communication=kind is KernelKind.COMMUNICATION
            deps=set(deps)
            if key[0] in external:
                operator = self._operator(call, execution, step_id)
                if key[0] in routed:
                    matrix = routed[key[0]]
                    operator = replace(operator, operation="all_to_all", algorithm=None,
                                       bytes=sum(map(sum, matrix)), bytes_semantics="aggregate_input",
                                       reduction=None, partition_bytes=(), traffic_matrix_bytes=matrix)
                operators[key]=operator
                resources=call.resources if timed else call_reserved_resource_ids(call)
                prediction=None
            else:
                self._device(call.pool_name,call.rank)
                resources=call.resources if timed else call_reserved_resource_ids(call)
                prediction=call.duration if timed else predictions[call.call_id].t_total_s
            # On an all-local graph, occupancy and overlap have already
            # been resolved by Uni3Sim, including fractional bandwidth.
            # Compiled live schedules already include the resource predecessors.
            for resource in (() if native or "fast_schedule" in state else resources):
                if resource in last:deps.add(last[resource])
                last[resource]=key
            if launch_times is not None:
                gap=Time(gaps.observe(call.kernel_spec.hardware_id,tuple((lane,None) for lane in call_host_lanes(call))))
                ready=start_time+host_end.get(key,zero)
                launch_times[key]=(ready,gap)
                ready_ns,ready_ticks=nanoseconds(ready),str(ready.ticks)
                gap_ns,gap_ticks=nanoseconds(gap),str(gap.ticks)
            else:
                ready_ns,ready_ticks=start_ns,start_ticks
                gap_ns,gap_ticks=0,"0"
            row=dict(pool_name=pool_name,call_id=call.call_id,occurrence=key[1],rank=call.rank,kind=kind.value,
                communication=communication,dependencies=sorted(deps),position=position,start_time_ns=None,
                end_time_ns=None,native_prediction_s=prediction,host_ready_time_ns=ready_ns,
                host_ready_time_ticks=ready_ticks,launch_gap_ticks=gap_ticks,launch_gap_ns=gap_ns)
            if communication and prediction is not None:
                transfer = call.transfer if timed else call.kernel_spec.transfer
                row["communication_operation"] = transfer.operation
                row["communication_backend"] = "uni3sim"
            if native:
                begin_s, end_s = native["offsets"][key]
                begin_at, end_at = start_time + begin_s, start_time + end_s
                row.update(start_time_ns=nanoseconds(begin_at), end_time_ns=nanoseconds(end_at),
                           start_time_ticks=str(begin_at.ticks), end_time_ticks=str(end_at.ticks),
                           native_interval_s=(begin_s, end_s))
            rows[key]=row;records.append(row);remaining[key]=len(deps)
            for dep in deps:successors.setdefault(dep,[]).append(key)
        if len(rows)!=(len(logical) if timed else plan.logical_call_count) or not rows:raise ValueError("KernelPlan did not expand completely")
        batch=dict(cell_id=self.cell_id,pool_name=pool_name,step_id=step_id,start_time_ticks=str(start_time.ticks),start_time_ns=start_ns,end_time_ns=None,calls=records,
            native_batch_duration_s=native.get("duration"), native_communication_duration_charged_s=0.,
            model="Uni3Sim" if native else "Uni3Sim kernels with runtime ISL")
        state['record']=batch

        def publish():
            if not state['alive']:
                return
            state['alive']=False
            batch["end_time_ns"]=nanoseconds(self.loop.now_s)
            batch["end_time_ticks"]=str(self.loop.now_s.ticks)
            # This counter is the sum of local kernel service, not an
            # additional charge on top of the graph's critical path.
            batch["native_communication_duration_charged_s"] = sum(
                row["native_prediction_s"] for row in records if row.get("communication_backend") == "uni3sim")
            clear_native_contexts(getattr(self.comm,'network',None),self.cell_id,f'{self.cell_id}/{pool_name}/{step_id}/')
            self._active.remove(pool_name)
            self._publish_completed_batch(batch, on_complete)
            if self._on_batch_boundary:self._on_batch_boundary()
            if on_next_batch:on_next_batch()

        if native:
            self.loop.schedule(start_time + native["duration"], 1, "batch:complete", publish, owner_id=self.cell_id)
            return
        finished=set()
        def finish(key,estimate=None):
            if not state['alive']:return
            if key in finished:raise RuntimeError("duplicate task completion")
            if launch_times is not None:
                end_times[key]=self.loop.now_s
            row=rows[key];row["end_time_ns"]=nanoseconds(self.loop.now_s)
            row["end_time_ticks"]=str(self.loop.now_s.ticks)
            if estimate is not None:
                row["communication_estimate"]=asdict(estimate)
                row["communication_operation"]=operators[key].operation
                if key[0] in routed:
                    row["ep_strategy"] = "direct"
            finished.add(key)
            for child in successors.get(key,()):
                remaining[child]-=1
                if not remaining[child]:arm(child)
            if len(finished)==len(rows):
                self.loop.schedule(self.loop.now_s,1,"batch:complete",publish,owner_id=self.cell_id)
        def arm(key):
            if not state['alive']:return
            row=rows[key]
            when=self.loop.now_s
            if launch_times is not None:
                ready,gap=launch_times[key]
                dep_end=max((end_times[d] for d in row["dependencies"]),default=start_time)
                when=max(when,dep_end+gap,ready)
            def begin():
                if not state['alive']:return
                row["start_time_ns"]=nanoseconds(self.loop.now_s)
                row["start_time_ticks"]=str(self.loop.now_s.ticks)
                if key in operators:
                    self._submit_batch_task(state,operators[key],lambda estimate:finish(key,estimate),
                        f"{self.cell_id}/{pool_name}/{step_id}/{key[0]}/{key[1]}")
                else:self.loop.schedule(self.loop.now_s+row["native_prediction_s"],1,"kernel:complete",lambda:finish(key))
            self.loop.schedule(when,3,"kernel:start",begin)
        for key in rows:
            if remaining[key]==0:arm(key)
