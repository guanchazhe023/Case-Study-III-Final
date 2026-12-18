"""Same-page K3 continuation only. Install on per-process managers, never change vLLM on disk."""
import os
def install(sim,names):
    from vllm.v1.request import RequestStatus
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager,MambaManager
    from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
    counts=[0,0,0]
    def patch(sched):
        mgr=sched.kv_cache_manager
        co=mgr.coordinator
        groups=tuple(co.single_type_managers)
        rec=tuple(g for g in groups if type(g) is MambaManager)
        if not (type(co) is HybridKVCacheCoordinator and len(groups)==4 and len(rec)==3
            and sum(type(g) is FullAttentionManager for g in groups)==1
            and mgr.block_pool.hash_block_size==co.scheduler_block_size==768
            and not sched.num_lookahead_tokens and not co.enable_partial_hash_hits
            and all(g.enable_caching and g.block_size==768 and not g.use_eagle for g in groups)
            and all(g.mamba_cache_mode=='align' and not g.num_speculative_blocks and not g.has_prefill_checkpoint_blocks for g in rec)):
            counts[2]+=1;return
        orig=mgr.allocate_slots
        empty=mgr.empty_kv_cache_blocks
        running=RequestStatus.RUNNING
        every=int(os.environ.get('H19_CHECK_EVERY','8192'))
        def snapshot(i):
            return (mgr.block_pool.get_num_free_blocks(),tuple((g.num_cached_block.get(i),tuple((q.block_id,q.ref_cnt,q.block_hash) for q in g.req_to_blocks[i])) for g in groups),tuple((g.last_state_block_idx.get(i),frozenset(g.cached_blocks_this_step),i in g._allocated_block_reqs,g._num_retired_blocks.get(i)) for g in rec))
        def allocate(request,num_new_tokens,*,num_lookahead_tokens=0,**other):
            counts[0]+=1
            n=request.num_computed_tokens
            if (num_new_tokens==1 and not num_lookahead_tokens and not other and request.status is running
                and n>request.num_prompt_tokens+1 and n+1==request.num_tokens and n+1<mgr.max_model_len
                and not request.num_in_flight_tokens and 3<=n%768<767):
                i=request.request_id
                full=n//768
                if (all(len(g.req_to_blocks[i])==full+1 and g.num_cached_block.get(i,0)==full
                    and not g.req_to_blocks[i][-1].is_null for g in groups)
                    and all(i in g._allocated_block_reqs and i not in g._partial_hit_reqs and i not in g._checkpoints
                        and (i not in g.last_state_block_idx or g.req_to_blocks[i][g.last_state_block_idx[i]].is_null) for g in rec)):
                    counts[1]+=1
                    if every and counts[1]%every==0:
                        before=snapshot(i)
                        assert orig(request,1,num_lookahead_tokens=0) is empty
                        assert before==snapshot(i),'unexpected KV mutation'
                    return empty
            return orig(request,num_new_tokens,num_lookahead_tokens=num_lookahead_tokens,**other)
        mgr.allocate_slots=allocate
    for name in names:patch(sim.cells[name].backend.plan_step.__self__.scheduler)
    return counts
