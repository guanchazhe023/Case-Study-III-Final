"""Dispatch Fast Mode session histories to the native Scheduler that owns them."""

from dataclasses import replace
from src.serving.schedule.schedule_step import ScheduledRequest
from src.serving.backend.vllm import _DataParallelControlPlane


class SessionDataParallel(_DataParallelControlPlane):
    def __init__(self, replicas, *, pool_name, source_scheduler_config):
        super().__init__(replicas, pool_name=pool_name, source_scheduler_config=source_scheduler_config)
        self._session_owners = {}
        # Each replica owns a real independent worker. Keep DP coordination
        # and membership unchanged; only accelerate local 0.30 RPCs.
        from src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess
        for replica in replicas:
            worker = replica._control_plane
            if (isinstance(worker, VLLM030SchedulerProcess)
                    and replica.runtime_info.get("session_cache_layout") in ("mla", "paged_varlen")):
                worker.enable_fast_steps()

    @staticmethod
    def _fast_ranked(request, *, data_parallel_rank):
        """The local Scheduler already validated the immutable record.

        Rank is a nonnegative coordinator index. The two derived counters
        (prefix difference and MTP rejections) do not depend on it.
        """
        if (type(request) is not ScheduledRequest or type(data_parallel_rank) is not int
                or data_parallel_rank < 0):
            return replace(request, data_parallel_rank=data_parallel_rank)
        data = vars(request).copy()
        data["data_parallel_rank"] = data_parallel_rank
        row = object.__new__(ScheduledRequest)
        object.__setattr__(row, "__dict__", data)
        return row

    def enable_fast_transport(self):
        """Each independent native replica keeps both of its own snapshots."""
        from src.serving.backend.vllm import VLLMBackend
        from src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess
        if not all(type(replica) is VLLMBackend
                   and type(replica._control_plane) is VLLM030SchedulerProcess
                   and replica._control_plane._session_storage for replica in self.replicas):
            return False
        for replica in self.replicas:
            replica._control_plane.enable_fast_transport()
        return True

    def _active_workers(self, step):
        if self._pending is None or self._pending[0] is not step:
            raise ValueError("DP continuation requires the current group step")
        return tuple((self.replicas[i]._control_plane, row) for i, row in self._pending[1])

    def submit_fenced_resume(self, step, end):
        for worker, row in self._active_workers(step):
            worker.submit_fenced_resume(row, end)

    def complete_for_resume(self, step, now):
        # Inactive replicas have no pending local step. Their ordinary
        # plan_step still runs in the coordinator before the next batch.
        active = self._active_workers(step)
        for worker, row in active:
            if getattr(worker, "_fenced_command", None) is None:
                worker.submit_fenced_resume(row, now)
        for worker, row in active:
            worker.complete_for_resume(row, now)
        self._pending = None

    def omit_fast_record_history(self):
        for replica in self.replicas:
            worker = replica._control_plane
            if hasattr(worker, "omit_fast_record_history"):
                worker.omit_fast_record_history()

    def rpc(self, name, *args):
        if name == "prepare_history":
            request_id, history = args
            if request_id in self._owners:
                raise ValueError("duplicate request history")
            session_id = history["session_id"]
            if session_id in self._session_owners:
                owner = self._session_owners[session_id]
            else:
                owner = self._next_replica
            self.replicas[owner]._control_plane.rpc(name, request_id, history)
            if session_id not in self._session_owners:
                self._session_owners[session_id] = owner
                self._next_replica = (owner + 1) % len(self.replicas)
            self._owners[request_id] = owner
            return None
        if name == "inspect_prefix":
            owner = self._session_owners.get(args[0]["session_id"])
            if owner is None:
                return {"resident_prefix_tokens": 0, "effective_prefix_hit_tokens": 0,
                        "block_ids": [], "bytes": 0, "state_version": 0}
            return self.replicas[owner]._control_plane.rpc(name, *args)
        if name == "abort_request":
            owner = self.request_data_parallel_rank(args[0])
            return self.replicas[owner]._control_plane.rpc(name, *args)
        if name == "storage_snapshot":
            replicas = [replica._control_plane.rpc(name, *args) for replica in self.replicas]
            state = {
                "referenced_bytes": sum(replica["referenced_bytes"] for replica in replicas),
                "free_or_reclaimable_blocks": sum(replica["free_or_reclaimable_blocks"] for replica in replicas),
                "waiting_request_ids": [rid for replica in replicas for rid in replica["waiting_request_ids"]],
            }
            if not args or not args[0]:
                state["replicas"] = replicas
                state["records"] = [record for replica in replicas for record in replica["records"]]
            return state
        raise ValueError(f"unsupported DP session storage command {name!r}")
