"""Reuse a live native K3 allocation between aligned KV boundaries."""

import atexit
import json


class IncrementalK3KV:
    def __init__(self, audit=False):
        self.audit = audit
        self.reused_steps = 0
        self.audited_steps = 0
        self.attached_cells = 0
        atexit.register(self.report)

    def report(self):
        print("incremental_k3_kv " + json.dumps({
            "reused_steps": self.reused_steps,
            "audited_steps": self.audited_steps,
            "attached_cells": self.attached_cells,
        }), flush=True)

    def attach(self, control):
        from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
        from vllm.v1.request import RequestStatus

        scheduler = control.scheduler
        cache = scheduler.kv_cache_manager
        coordinator = cache.coordinator
        if (control.runtime_info["exports_k3_session_state"]
                or control.runtime_info["physical_model_execution"]
                or scheduler.connector is not None
                or scheduler.num_lookahead_tokens
                or type(coordinator) is not HybridKVCacheCoordinator):
            return

        groups = coordinator.single_type_managers
        recurrent = tuple(group for group in groups if type(group) is MambaManager)
        full = tuple(group for group in groups if type(group) is FullAttentionManager)
        block_size = coordinator.hash_block_size
        if (len(recurrent) != 3 or len(full) != 1 or len(groups) != 4
                or coordinator.scheduler_block_size != block_size
                or any(group.block_size != block_size or group.use_eagle for group in groups)
                or any(group.mamba_cache_mode != "align" or group.num_speculative_blocks
                       for group in recurrent)):
            return

        stock = cache.allocate_slots
        running = RequestStatus.RUNNING

        def allocate(
            request, num_new_tokens, num_new_computed_tokens=0, new_computed_blocks=None,
            num_lookahead_tokens=0, num_external_computed_tokens=0, delay_cache_blocks=False,
            num_encoder_tokens=0, full_sequence_must_fit=False, reserved_blocks=0,
            has_scheduled_reqs=True,
        ):
            done = request.num_computed_tokens
            eligible = (
                num_new_tokens == 1 and request.status is running
                and not (num_new_computed_tokens or new_computed_blocks is not None
                         or num_lookahead_tokens or num_external_computed_tokens
                         or delay_cache_blocks or num_encoder_tokens
                         or full_sequence_must_fit or reserved_blocks or request.num_in_flight_tokens)
                and request.num_prompt_tokens <= done < cache.max_model_len
                and done + 1 == request.num_tokens
            )
            window = getattr(request, "_orbitserve_k3_kv_window", None)
            if eligible and window is not None:
                owner, expected, limit = window
                if owner is cache and expected == done and done < limit:
                    if self.audit:
                        before = _allocation_state(cache, groups, request.request_id)
                        outcome = stock(request, 1)
                        if outcome is not cache.empty_kv_cache_blocks or before != _allocation_state(
                            cache, groups, request.request_id,
                        ):
                            raise AssertionError("K3 KV fast path suppressed an allocator state change")
                        self.audited_steps += 1
                    self.reused_steps += 1
                    request._orbitserve_k3_kv_window = (cache, done + 1, limit)
                    return cache.empty_kv_cache_blocks

            if window is not None:
                request._orbitserve_k3_kv_window = None
            result = stock(
                request, num_new_tokens, num_new_computed_tokens, new_computed_blocks,
                num_lookahead_tokens, num_external_computed_tokens, delay_cache_blocks,
                num_encoder_tokens, full_sequence_must_fit, reserved_blocks, has_scheduled_reqs,
            )
            if eligible and result is cache.empty_kv_cache_blocks:
                block, offset = divmod(done, block_size)
                # Let the native allocator run around page boundaries and
                # confirm its retirement and cache-publication state once.
                if 2 <= offset < block_size - 2 and _retains_current_block(
                    groups, recurrent, request.request_id, block,
                ):
                    limit = (block + 1) * block_size - 1
                    request._orbitserve_k3_kv_window = (cache, done + 1, limit)
            return result

        cache.allocate_slots = allocate
        self.attached_cells += 1


def _retains_current_block(groups, recurrent, request_id, block):
    for group in groups:
        table = group.req_to_blocks.get(request_id, ())
        if (len(table) <= block or table[block].is_null or table[block].ref_cnt <= 0
                or request_id in group._partial_hit_reqs
                or group.num_cached_block.get(request_id, 0) < block):
            return False
    for group in recurrent:
        previous = group.last_state_block_idx.get(request_id)
        if (request_id not in group._allocated_block_reqs or request_id in group._checkpoints
                or group._num_retired_blocks.get(request_id, 0) < block
                or (previous is not None and previous < block
                    and not group.req_to_blocks[request_id][previous].is_null)):
            return False
    return True


def _allocation_state(cache, groups, request_id):
    """Read the native state a zero-allocation step must leave intact."""
    return cache.block_pool.get_num_free_blocks(), tuple(
        (
            tuple((b.block_id, b.ref_cnt, b.block_hash) for b in group.req_to_blocks[request_id]),
            group.num_cached_block.get(request_id),
            tuple(group.new_block_ids),
            getattr(group, "_checkpoints", {}).get(request_id),
            getattr(group, "_num_retired_blocks", {}).get(request_id),
            getattr(group, "last_state_block_idx", {}).get(request_id),
            frozenset(getattr(group, "cached_blocks_this_step", ())),
        )
        for group in groups
    )
