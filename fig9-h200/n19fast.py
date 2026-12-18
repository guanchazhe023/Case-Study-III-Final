"""Scoped to sharded W41 K3 synchronous CPU worker. No external controller or migration."""
from astermind.engine.clock import Time
def install(sim,sm,p,names):
    for cid in names:
        c=sim.cells[cid]
        e=sim.executors[cid]
        assert e.predictor.family=='k3' and e.predictor.dp==1 and not e.link_contention
        assert c._native_fast_plan and c._fast_pair[0] is c.backend._control_plane
        lane=c._fast_pair[0]._connection
        native=lane.control
        c._fast_pair=None
        from srlight import bind,energy
        bind(e)
        # Native scheduler is in this process. The observer needs no queue snapshot
        # between steps. Prefix discovery still calls the actual hybrid allocator.
        c.backend.plan_step=native.plan_step
        c.backend.complete_step=native.complete_step
        c.backend.add_request=native.add_request
        c.backend.has_work=native.has_work
        c._record_load=lambda:None
        c.storage_rpc=lambda name,*args,_ctrl=native:getattr(_ctrl,name)(*args)
        def start(cell_id,step_id,components,execution,on_complete,*,token_count,pool_name,on_next_batch,replica_tokens,on_failure,_e=e):
            assert components.replica_tokens==(token_count,) and pool_name=='main'
            t=sim.loop.now_s
            comm,deadline,pricing=_e._price(components)
            end=t+Time(sum(components.stage_compute_s)+comm)
            assert deadline is None or end<deadline
            if p.battery is not None:energy(p.battery,cell_id,float(t),components,comm,_e)
            def finish():
                sm.counts['batches']+=1
                on_complete(end)
                if _e._on_batch_boundary:_e._on_batch_boundary()
                on_next_batch()
            sim.loop.schedule(end,1,'cell:fast-mode-complete',finish,owner_id=cell_id)
        e.start_batch=start
