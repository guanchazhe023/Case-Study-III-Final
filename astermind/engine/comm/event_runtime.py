"""Native FlowSim max-min allocation over each P2P's complete external path.

Only external resources compete. GPU-to-terminal access is omitted;
intra-only traffic retains surrogate timing. GlobalTimeline owns all events.
"""
from dataclasses import asdict,dataclass
from math import isfinite
from types import SimpleNamespace
from astermind.engine.clock import Time
from astermind.engine.timeline import nanoseconds
from time import perf_counter
from .flow_allocator import FlowAllocator
from .isl_service import ISLService
from .frame_surrogate import NoRouteError,CommunicationRouting
from .planner import plan_communication
from .operator import OperatorEstimate
from .path_budget import path_budget, resource_capacities
from .registered_profiles import p2p_duration
from .intra_wave import local_wave_limits
from .intra_topology import p2p_ns as legacy_p2p_ns


@dataclass(frozen=True)
class CommunicationFailure:
    id: str
    reason: str
    failure_time_ns: int
    kind: str='failed'
    def model_dump(self):return asdict(self)


class TickTrace(list):
    def __init__(self, loop):
        self.loop = loop
    def append(self, row):
        super().append(dict(row, time_ticks=str(self.loop.now_s.ticks)))


class RuntimeCommunication(CommunicationRouting):
    def __init__(self,network,loop,policy,allocator=None,*,shared_bandwidth=True):
        self.network,self.loop,self.policy=network,loop,policy
        self.fast_frame = None
        self.shared_bandwidth = shared_bandwidth
        self.isl = ISLService() if shared_bandwidth else None
        self.allocator = allocator or (FlowAllocator() if shared_bandwidth else
                                      SimpleNamespace(provenance='independent_path_quote'))
        self.tasks={};self.flows={};self.active={};self.capacities={};self.rates={}
        self._trace_capacity_source=None;self._trace_capacities=None
        self.last_time=self.loop.now_s;self.last_ns=self.now_ns;self.serial=0;self.generation=0;self.trace=TickTrace(loop)
        self.closed=False;self.routes=None;self.frame_deadline=None
        self._admission_rebalance_pending = False
        self._frame_version=None;self._frame_ticks=None;self._observed_network_state=None
        self.delivery_paths={};self.used_ids=set()
        self.stats=dict(peak_active_flows=0,max_path_links=0,rate_allocations=0,
            allocation_wall_s=0.,route_wall_s=0.,retries=0,discarded_application_bytes=0.,
            cell_estimate_calls=0,cell_estimate_wall_s=0.,
            cell_estimate_context_calls=0,cell_estimate_context_wall_s=0.,
            network_notifications=0,coalesced_network_notifications=0,network_frame_builds=0,
            network_frame_wall_s=0.)
        if not shared_bandwidth:
            self.stats['idle_network_notifications'] = 0
            self.fast_lane_templates = {}

    def prepare_fast_frames(self):
        from .fast_frame import FastFrame
        self.fast_frame = FastFrame()
        if self.isl is not None:
            self.isl.prepare_path = self.fast_frame.path

    @property
    def now_ns(self):return self.loop.now_s.ticks/10**9

    def _later(self,delay_ns,callback,kind='comm:event',priority=1):
        if not isfinite(delay_ns) or delay_ns<0:raise ValueError('invalid communication delay')
        at = (self.fast_frame.deadline(self.loop.now_s, delay_ns) if self.fast_frame is not None
              else self.loop.now_s + Time.from_ns(delay_ns))
        self.loop.schedule(at,priority,kind,callback)

    def _network_version(self):
        version=getattr(self.network,'state_version',None)
        return version() if version is not None else None

    def _refresh(self,force=False):
        version=self._network_version()
        if self.routes is not None and version==self._frame_version:
            # A forced notification can refer to the exact frame already read
            # by another notification or a route query at this same tick.
            if version is not None and self._frame_ticks==self.loop.now_s.ticks:
                return self.routes
            if not force:
                valid_until=self.routes.frame.valid_until_s
                if valid_until is None or self.loop.now_s<valid_until:return self.routes
        started=perf_counter()
        frame=self.network.frame_at(self.loop.now_s);self.routes=self.network.routes(frame)
        self.capacities=resource_capacities(self.routes,self.policy)
        self.stats['network_frame_wall_s']+=perf_counter()-started
        self._frame_version=version;self._frame_ticks=self.loop.now_s.ticks
        self.stats['network_frame_builds']+=1
        deadline=frame.valid_until_s
        if deadline is not None and deadline>self.loop.now_s and deadline!=self.frame_deadline:
            self.frame_deadline=deadline
            def update():
                if self.closed or not self.tasks:return
                self.frame_deadline=None;self.network_changed()
            self.loop.schedule(deadline,0,'comm:network_frame',update)
        return self.routes

    def _valid(self,f,attempt):
        return self.flows.get(f['id']) is f and f['attempt']==attempt and f['task'] in self.tasks

    def _settle(self):
        now = self.loop.now_s
        elapsed_ticks = now.ticks - self.last_time.ticks
        if elapsed_ticks <= 0:
            return
        dt=elapsed_ticks/10**9;finished=[]
        for identity,f in tuple(self.active.items()):
            rate=self.rates.get(identity,0.)
            sent=min(f['remaining'],rate*dt);f['remaining']-=sent;f['sent']+=sent
            if sent and self.policy.trace_service and self._discard_trace():
                self.trace.count += 1
            elif sent and self.policy.trace_service:
                self.trace.append(dict(kind='service',id=identity,task=f['task'],attempt_id=f['attempt'],
                    start_ns=self.last_ns,end_ns=self.now_ns,start_ticks=str(self.last_time.ticks),
                    end_ticks=str(self.loop.now_s.ticks),application_bytes=sent,rate_gbps=rate*8,
                    resources=list(f['trace_demand'])))
            if rate>0 and f['remaining']<=max(1e-9,f['size']*1e-12):finished.append(f)
        self.last_time=self.loop.now_s
        self.last_ns=self.now_ns
        for f in finished:
            self.active.pop(f['id'],None);f['state']='tail';attempt=f['attempt']
            self._later(f['budget']['tail'],lambda f=f,a=attempt:self._arrive(f,a),'comm:arrival')

    def _discard_trace(self):
        return self.fast_frame is not None and getattr(self.trace, "discard_rows", False) is True

    def _schedule_admission_rebalance(self):
        if self._admission_rebalance_pending:
            return
        self._admission_rebalance_pending = True

        def flush():
            self._admission_rebalance_pending = False
            if not self.closed:
                self._rebalance()

        # Admissions (priority 1) settle old service and join individually.
        # Allocate once after all of them, before Cell kernel starts (priority 3).
        self._later(0, flush, 'comm:admission_rebalance', priority=2)

    def _rebalance(self):
        self.generation+=1;generation=self.generation
        # FlowSim reads the current budgets synchronously and never mutates
        # them. Preserve defensive copies for user-supplied allocators.
        demands={i:f['budget']['demand'] for i,f in self.active.items()}
        capacities=self.capacities
        if self.shared_bandwidth:
            if type(self.allocator) is not FlowAllocator:
                demands = {i: dict(row) for i, row in demands.items()}
                capacities = dict(capacities)
            started=perf_counter()
            packed = None
            if (self.fast_frame is not None and len(demands) >= 64
                    and type(self.allocator) is FlowAllocator and "rates" not in vars(self.allocator)
                    and type(self.isl) is ISLService and "publish" not in vars(self.isl)):
                packed = self.fast_frame.allocate(self.allocator, demands, capacities)
            if packed is None:
                self.rates=self.allocator.rates(demands,capacities)
                self.isl.publish(demands, self.rates)
            else:
                self.rates, usage = packed
                self.isl.publish_usage(usage)
                self.stats["sparse_allocations"] = self.stats.get("sparse_allocations", 0) + 1
            self.stats['allocation_wall_s']+=perf_counter()-started;self.stats['rate_allocations']+=1
        else:
            # Use the resource limit of each path in isolation. The original
            # transfer lifecycle still handles outages and records paths.
            self.rates = {identity: min(capacities[key] / coefficient
                                       for key, coefficient in demand.items())
                          for identity, demand in demands.items()}
        if self.shared_bandwidth and self.policy.trace_service and self._discard_trace():
            self.trace.count += 1
        elif self.shared_bandwidth and self.policy.trace_service:
            # Physical refresh replaces the capacity mapping. Between those
            # boundaries only flow rates change; share the immutable evidence
            # table instead of rebuilding every pool's label per allocation.
            if self._trace_capacity_source is not self.capacities:
                if self._trace_capacity_source != self.capacities:
                    self._trace_capacities={str(k):v for k,v in capacities.items()}
                self._trace_capacity_source=self.capacities
            self.trace.append(dict(kind='allocation',capacities=self._trace_capacities,
                flows={i:dict(rate_bytes_per_ns=self.rates[i],demand=f['trace_demand'].copy())
                       for i,f in self.active.items()}))
        self.stats['peak_active_flows']=max(self.stats['peak_active_flows'],len(self.active))
        waits=[f['remaining']/self.rates[i] for i,f in self.active.items() if self.rates[i]>0]
        if waits:
            def wake():
                if generation!=self.generation or self.closed or self._admission_rebalance_pending:return
                self._settle();self._rebalance()
            self._later(max(min(waits),1e-6),wake,'comm:serialization_complete')

    def _arrive(self,f,attempt):
        if not self._valid(f,attempt):return
        self.flows.pop(f['id']);f['state']='completed'
        self.delivery_paths[f['task']]=tuple(f['path'])
        if self._discard_trace():
            self.trace.count += 1
        else:
            self.trace.append(dict(kind='p2p_complete',id=f['id'],task=f['task'],attempt_id=attempt,time_ns=self.now_ns))
        f['done']()

    def _attempt(self,f,initial_route=None):
        if f['task'] not in self.tasks:return
        routes=self._refresh()
        first_hop=self.tasks[f['task']].get('first_hop')
        frame = self.fast_frame
        key = cached = None
        if (frame is not None and initial_route is None and first_hop is None
                and not self.tasks[f['task']].get('local_runtime') and f.get('wave_limit') is None):
            key = frame.transfer_key(routes, self.policy, f)
            if key is not None:
                cached = frame.transfers.get(key)
        started=perf_counter()
        try:
            route = cached[0] if cached else initial_route
            if route is None:
                route = routes.route(f['source'], f['target'], f['size'], first_hop=first_hop)
        except NoRouteError as error:
            if not getattr(routes.frame, 'can_wait_for_route', True):
                self._later(0, lambda reason=str(error): self._fail(f['task'], reason),
                            'comm:route_unavailable')
                return
            f['state']='waiting'
            self.trace.append(dict(kind='route_wait',id=f['id'],task=f['task'],time_ns=self.now_ns));return
        finally:self.stats['route_wall_s']+=perf_counter()-started
        f['attempt']+=1;attempt=f['attempt'];f['remaining']=float(f['size']);f['sent']=0.
        f['path_keys']=tuple(route['resources'])
        f['path']=tuple(route['path'])
        self.stats['max_path_links']=max(self.stats['max_path_links'],len(route['resources']))
        same=routes.topology.devices[f['source']].satellite==routes.topology.devices[f['target']].satellite
        if (cached and cached[1] is not None) or (not cached and same and all(
                e['source_owner']==e['target_owner'] for e in routes.route_resources(route))):
            f['state']='local'
            details={}
            shared=False
            if cached:
                duration = cached[1]
            elif all(routes.topology.devices[n].kind=='gpu' for n in (f['source'],f['target'])):
                from astermind.engine.comm.intra_hierarchy import classify_participants
                scope, hierarchy, _, _ = classify_participants(routes.frame, (f['source'], f['target']))
                task_state = self.tasks[f['task']]
                if not task_state.get('local_runtime'):
                    duration = legacy_p2p_ns(routes, route, f['size'], hierarchy)
                    if key is not None:
                        frame.remember(key, route, duration)
                else:
                    effective = task_state.get('policy', self.policy)
                    cards = task_state.get('hardware_by_gpu', {})
                    hardware = tuple(cards.get(gpu, self.policy.gpu_hardware.get(gpu, self.policy.default_hardware_id))
                                     for gpu in (f['source'], f['target']))
                    plan_limit = f.get('wave_limit')
                    shared = plan_limit is not None and plan_limit[0] == tuple(route['resources'])
                    duration, details = p2p_duration(routes, route, f['size'], scope, hardware, effective,
                                                     include_startup=not task_state.get('collective'),
                                                     wave_rate_limit=plan_limit[1] if shared else None)
                    details['intra_profile']=effective.resolved_intra_profile.summary(custom=effective.intra_profile is not None)
            else:duration=8*f['size']/route['bandwidth_gbps']+route['latency_ns']
            if self.policy.trace_service and self._discard_trace():
                self.trace.count += 1
            elif self.policy.trace_service:
                self.trace.append(dict(kind='intra_service',id=f['id'],task=f['task'],path=route['path'],
                    bandwidth_gbps=route['bandwidth_gbps'],latency_ns=route['latency_ns'],duration_ns=duration,
                    intra_competition=shared,**details))
            self._later(duration,lambda:self._arrive(f,attempt),'comm:intra_complete');return
        if key is not None and cached is None:
            frame.remember(key, route)
        f['budget']=(self.isl.budget(routes,route,f['size'],self.policy,self.capacities)
                     if self.isl else path_budget(routes,route,f['size'],self.policy))
        if self.policy.trace_service:
            # Resource membership and costs are invariant within an attempt.
            # Network changes validate this contract; retries replace it.
            f['trace_demand'] = {str(k):v for k,v in f['budget']['demand'].items()}
        f['state']='startup'
        def admit():
            if not self._valid(f,attempt):return
            self._settle()
            if any(k not in self.capacities for k in f['budget']['demand']):
                self._fail(f['task'],'missing shared capacity pool');return
            f['state']='sending';self.active[f['id']]=f
            if self._discard_trace():
                self.trace.count += 1
            else:
                self.trace.append(dict(kind='admit',id=f['id'],task=f['task'],attempt_id=attempt,time_ns=self.now_ns,
                    path=f['budget']['path'],budgets=f['budget']['budgets'],startup_ns=f['budget']['startup'],
                    tail_ns=f['budget']['tail'],sampled_errors=False,ack_flows=False))
            self._schedule_admission_rebalance()
        self._later(f['budget']['startup'],admit,'comm:admit')

    def _p2p(self,task,source,target,size,done,*,wave_limit=None,initial_route=None):
        if not size or source==target:self._later(0,lambda:done() if task in self.tasks else None);return
        self.serial+=1;identity=f'{task}/p2p/{self.serial}'
        f=dict(id=identity,task=task,source=source,target=target,size=size,done=done,
               attempt=0,retries=0,sent=0.,state='new',path_keys=(),wave_limit=wave_limit)
        self.flows[identity]=f;self._attempt(f,initial_route)

    def network_changed(self):
        self.stats['network_notifications']+=1
        version=self._network_version()
        observed=(self.loop.now_s.ticks,version) if version is not None else None
        if observed is not None and observed==self._observed_network_state:
            self.stats['coalesced_network_notifications']+=1
            return
        if self.fast_frame is not None and self.fast_frame.wave_windows is not None:
            self.fast_frame.wave_windows.restore(self)
        host = getattr(self.network, 'host', None)
        cache = getattr(host.net, '_path_route_cache', None) if host is not None else None
        if not self.shared_bandwidth and observed is not None and not (self.tasks or self.flows):
            # Keep path invalidation at every observed transition. Materialize
            # the Comm resource view only when a later quote or transfer uses it.
            if cache is not None and cache.entries:
                cache.synchronize(host.net, host.now)
            if observed != (self._frame_ticks, self._frame_version):
                self.routes = None
            self._observed_network_state = observed
            self.stats['idle_network_notifications'] += 1
            return
        self._settle();routes=self._refresh(force=True)
        # Updating path validity never rewrites an in-flight attempt. Only
        # actual lost resources below trigger retry; capacity changes rebalance.
        if cache is not None:
            cache.synchronize(host.net, host.now)
        for f in tuple(self.flows.values()):
            if f['task'] not in self.tasks:continue
            if f['state']=='waiting':self._attempt(f);continue
            if any(k not in routes.edges for k in f['path_keys']):
                self.active.pop(f['id'],None);f['attempt']+=1;f['retries']+=1
                self.stats['retries']+=1;self.stats['discarded_application_bytes']+=f['sent']
                self.trace.append(dict(kind='retry',id=f['id'],task=f['task'],time_ns=self.now_ns,
                    discarded_application_bytes=f['sent'],retry_count=f['retries']))
                if f['retries']>self.policy.retry_limit:self._fail(f['task'],'route retry limit exceeded')
                else:self._attempt(f)
            elif f['state'] in ('sending','startup'):
                route=dict(path=f['budget']['path'],resources=f['path_keys'])
                updated=(self.isl.budget(routes,route,f['size'],self.policy,self.capacities)
                         if self.isl else path_budget(routes,route,f['size'],self.policy))
                if updated['demand']!=f['budget']['demand']:
                    self._fail(f['task'],'protocol/resource membership changed during active attempt')
                else:
                    # Sending/startup phases use the latest sampled propagation.
                    # Once the tail is scheduled, its arrival time is not rewritten.
                    f['budget']['tail']=updated['tail']
        self._rebalance()
        # Only mark a successfully applied update. Providers without an
        # explicit version contract retain their original forced-refresh path.
        self._observed_network_state=observed

    def _register(self,identity,on_failure,deadline_s):
        if self.closed:raise RuntimeError('communication runtime closed')
        if identity in self.used_ids:raise ValueError('duplicate communication ID')
        if deadline_s is None and self.policy.task_timeout_s is not None:deadline_s=self.loop.now_s+self.policy.task_timeout_s
        horizon=getattr(self.network,'horizon',None)
        horizon_cleanup = horizon is not None and (deadline_s is None or deadline_s > horizon)
        if horizon_cleanup:deadline_s=horizon
        if deadline_s is not None and deadline_s<self.loop.now_s:raise ValueError('deadline is in the past')
        self.tasks[identity]=dict(start=self.loop.now_s,failure=on_failure)
        self.used_ids.add(identity)
        if deadline_s is not None:
            token=self.tasks[identity]
            if horizon_cleanup and self.fast_frame is not None:
                windows = self.fast_frame.wave_windows
                if windows is not None and windows.cleanup.reserve(self, horizon, token):
                    return
            def expire():
                if self.tasks.get(identity) is token:self._fail(identity,'communication deadline exceeded')
            # The inclusive host horizon drains same-tick completions before cleanup.
            # Explicit task deadlines retain the upstream priority-zero policy.
            self.loop.schedule(deadline_s,100 if horizon_cleanup else 0,'comm:deadline',expire)

    def _fail(self,identity,reason):
        self._settle()
        task=self.tasks.pop(identity,None)
        if task is None:return
        for key,f in tuple(self.flows.items()):
            if f['task']==identity:self.flows.pop(key);self.active.pop(key,None)
        self._rebalance()
        failure=CommunicationFailure(identity,str(reason),nanoseconds(self.loop.now_s));self.trace.append(failure.model_dump())
        if task['failure']:task['failure'](failure)
        else:raise RuntimeError(f'communication {identity} failed: {reason}')

    def cancel(self,identity,reason='cancelled'):
        self._settle();self._fail(identity,reason)

    def _local_wave(self, transfers, plan):
        routes = self._refresh()
        # Local physical paths are resolved together at the wave's
        # release, before their sends allocate any shared capacity.
        current = []
        local_routes = {}
        for i, (route, size) in enumerate(transfers):
            source, target = route['path'][0], route['path'][-1]
            if routes.topology.devices[source].satellite == routes.topology.devices[target].satellite:
                try:
                    route = routes.route(source, target, size)
                    if all(edge['source_owner'] == edge['target_owner']
                           for edge in routes.route_resources(route)):
                        local_routes[i] = route
                except NoRouteError:
                    route = {**route, 'unavailable': True}
            current.append((route,size))
        limits = local_wave_limits(routes, current, plan.policy,
                                   plan.selection['hardware_by_gpu'], self.capacities)
        return current, local_routes, limits

    def submit(self,operator,on_complete,on_failure=None,*,task_id=None,deadline_s=None,prepared=None,
               _relay_release=None, _resume_wave=None):
        self.serial+=1;identity=task_id or f'communication-{self.serial}'
        self._register(identity,on_failure,deadline_s)
        try:
            self._settle();routes=self._refresh()
            expand = self.fast_frame.plan if self.fast_frame is not None else plan_communication
            plan = prepared or expand(self.network, self.policy, operator, self.loop.now_s, routes=routes)
            task = self.tasks[identity]
            if _relay_release is not None:
                task["relay_slot"] = _relay_release
            task['policy'] = plan.policy
            if plan.local_runtime:
                task.update(local_runtime=True, hardware_by_gpu=plan.selection['hardware_by_gpu'],
                            collective=operator.operation != 'send_recv')
            self.trace.append(dict(kind='comm_plan',id=identity,time_ns=self.now_ns,**plan.selection,
                model=plan.estimate.mode,whole=not bool(plan.waves),model_inputs=plan.estimate.model_inputs))
            def complete():
                task=self.tasks.pop(identity,None)
                if task is None:return
                e=plan.estimate
                on_complete(OperatorEstimate(nanoseconds(self.loop.now_s-task['start']),e.rounds,e.flow_count,
                    e.cross_satellite_flows,e.cross_satellite_bytes))
            if not plan.waves:self._later(plan.estimate.duration_ns,complete,'comm:whole_intra_complete')
            else:
                def wave(index):
                    if identity not in self.tasks:return
                    if index==len(plan.waves):complete();return
                    pending=len(plan.waves[index])
                    if not pending:self._later(0,lambda:wave(index+1));return
                    def arrived():
                        nonlocal pending
                        pending-=1
                        if not pending:self._later(0,lambda:wave(index+1))
                    if not plan.local_runtime:
                        windows = self.fast_frame.wave_windows if self.fast_frame is not None else None
                        # A normal caller can submit another transfer at this
                        # same tick. Only a standalone relay release may give
                        # its first send the continuation's lookahead.
                        if (windows is not None and (index or _relay_release)
                                and windows.replay(self, plan.waves, index, identity, wave)):
                            return
                        for route, size in plan.waves[index]:
                            self._p2p(identity, route['path'][0], route['path'][-1], size, arrived)
                        return
                    try:
                        current, local_routes, limits = self._local_wave(plan.waves[index], plan)
                    except Exception as error:
                        self._fail(identity, error)
                        return
                    for i,(route,size) in enumerate(current):
                        if identity not in self.tasks:
                            break
                        try:
                            self._p2p(identity, route['path'][0], route['path'][-1], size, arrived,
                                      wave_limit=limits.get(i), initial_route=local_routes.get(i))
                        except Exception as error:
                            if identity not in self.tasks:
                                raise
                            self._fail(identity,error)
                if _resume_wave is not None:
                    # A verified calendar cut leaves the operator in flight.
                    # Its outstanding arrivals resume this same native closure.
                    _resume_wave.append(wave)
                elif plan.startup_ns:
                    self.trace.append(dict(kind='collective_startup', id=identity,
                                           duration_ns=plan.startup_ns,
                                           by_scope_us=plan.selection['startup_us_by_scope']))
                    self._later(plan.startup_ns, lambda: wave(0), 'comm:collective_started')
                else:
                    wave(0)
        except Exception as error:
            if identity not in self.tasks:raise
            self._fail(identity,error)
        return identity

    def submit_transfer(self,identity,source,target,size,on_complete,on_failure=None,*,deadline_s=None,
                        first_hop=None):
        if type(size) is not int or size<0:raise ValueError('payload must be nonnegative integer bytes')
        if first_hop is not None:
            if first_hop==source:raise ValueError('first hop must differ from source')
            routes=self._refresh()
            if first_hop not in routes.adj:raise ValueError(f'unknown first hop {first_hop}')
            if not any(key[2]==first_hop and routes.edges[key]['bandwidth_gbps']>0
                       for key in routes.adj.get(source,())):
                raise NoRouteError(f'first hop {first_hop} is not an established neighbor of {source}')
        self._register(identity,on_failure,deadline_s)
        self.tasks[identity]['first_hop']=first_hop
        try:
            self._settle();self._refresh()
            def complete():
                if self.tasks.pop(identity,None) is not None:on_complete()
            self._p2p(identity,source,target,size,complete)
        except Exception as error:
            if identity not in self.tasks:raise
            self._fail(identity,error)
        return identity

    def close(self):
        if self.fast_frame is not None and self.fast_frame.wave_windows is not None:
            self.fast_frame.wave_windows.pending.clear()
        if self.isl:
            self.isl.publish({}, {})
        self.closed=True;self.active.clear();self.flows.clear();self.tasks.clear();self.generation+=1
