"""Equivalence checks for Fast-only scheduler optimizations."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from astermind.common.bootstrap import activate

activate()
from astermind.engine.compute.cell_storage import history_block_hashes
from astermind.engine.compute.fast_mode.prefix import incremental_hasher
from astermind.engine.compute.hybrid_session import NativeGroupedSessionControl
from astermind.engine.compute.latest_vllm_backend import LatestControlPlane
from astermind.engine.compute.native_cell_storage import StorageControlPlane
from src.serving.backend.vllm import _NativeVLLMControlPlane
from src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess, VLLMSchedulerProcess
from src.serving.schedule.schedule_step import BackendStep, ScheduledRequest, ScheduleStep


class StepValidationTests(TestCase):
    def test_duplicate_missing_and_contradictory_ids(self):
        row = ScheduledRequest("a", "decode", 0, 1, raw_model_output_tokens=1)
        for rows, finished, preempted in (
                ((row, row), (), ()), ((row,), ("a", "a"), ()), ((row,), ("b",), ()),
                ((row,), (), ("b", "b")), ((row,), (), ("a",)), ((row,), ("a",), ("a",))):
            with self.assertRaises(ValueError):
                ScheduleStep("step", "main", rows, finished, preempted)
        schedule = ScheduleStep("step", "main", [row], ["a"], ["b"])
        supplied = {"a": 1}
        step = BackendStep(schedule, generated_tokens=supplied)
        supplied.clear()
        self.assertEqual(step.generated_tokens, {"a": 1})
        for bad in ({}, {"b": 1}, {"a": 1, "b": 0}, {"a": 2}, {"a": -1}, {"a": True}):
            with self.assertRaises((ValueError, TypeError)):
                BackendStep(schedule, generated_tokens=bad)
        for key in ("scheduler_plan_cpu_s", "engine_submit_host_s", "engine_wake_host_s"):
            for bad in (False, -1., float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    BackendStep(schedule, generated_tokens={"a": 1}, **{key: bad})


class PrefixTests(TestCase):
    def check_prefix(self, length, history, size):
        spec = SimpleNamespace(request_id="req", input_tokens=length)
        callback = incremental_hasher(history, spec, size)
        req = SimpleNamespace(block_hashes=[], output_token_ids=[])
        context = "req" if history is None else history["context_id"]
        prompt = (tuple(f"input:{i}" for i in range(length)) if history is None
                  else history["token_keys"])
        for count in (0, 1, 2, 15, 16, 17, 18, 55, 96):
            req.output_token_ids = [0] * count
            identity = {
                "session_id": "request:req" if history is None else history["session_id"],
                "token_keys": prompt + tuple(f"{context}:output:{i}" for i in range(count)),
            }
            expected = history_block_hashes(identity, size)
            self.assertEqual(callback(req), expected[len(req.block_hashes):])
            req.block_hashes.extend(callback(req))
            self.assertEqual(req.block_hashes, expected)
            self.assertEqual(callback(req), [])
        # A native rebuild can discard the entire chain.
        req.block_hashes.clear()
        self.assertEqual(callback(req), expected)

    def test_cold_partial_and_exact_blocks(self):
        for length in (1, 15, 16, 17, 2049):
            self.check_prefix(length, None, 16)

    def test_session_output_inside_prompt_block(self):
        history = dict(session_id="会话", context_id="turn2",
                       token_keys=tuple(f"turn1:output:{i}" for i in range(31)))
        self.check_prefix(31, history, 16)
        self.check_prefix(31, history, 8)

    def test_reject_shrinking_prefix(self):
        callback = incremental_hasher(None, SimpleNamespace(request_id="r", input_tokens=1), 16)
        with self.assertRaises(ValueError):
            callback(SimpleNamespace(block_hashes=[b"committed"], output_token_ids=[]))


class FastBlockTests(TestCase):
    def read(self, *groups):
        manager = Mock()
        manager.get_blocks.return_value.get_block_ids.return_value = groups
        manager.block_pool.null_block.block_id = 0
        plane = SimpleNamespace(_fast_steps_enabled=True, _kv_group_geometry=groups,
                                scheduler=SimpleNamespace(kv_cache_manager=manager))
        return _NativeVLLMControlPlane._block_ids(plane, "req")

    def test_preserve_ids_and_null_placeholders(self):
        self.assertEqual(self.read([]), ((),))
        self.assertEqual(self.read([1, 0, 2, 0]), ((1, 0, 2, 0),))
        self.assertEqual(self.read([6, 2, 3]), ((6, 2, 3),))
        self.assertEqual(self.read([1], [2, 0]), ((1,), (2, 0)))

    def test_duplicate_live_and_invalid_ids(self):
        with self.assertRaises(RuntimeError):
            self.read([0, 1, 1])
        for invalid in (True, "1", 1.0):
            with self.assertRaises(TypeError):
                self.read([invalid])


class LocalStepTests(TestCase):
    def plane(self, cls):
        plane = object.__new__(cls)
        request = SimpleNamespace(request_id="r", num_tokens=4, num_computed_tokens=3,
                                  status=SimpleNamespace(name="RUNNING"), all_token_ids=[1, 2, 3, 7],
                                  output_token_ids=[7], num_output_tokens=1)
        def schedule():
            request.num_computed_tokens += 1
            return SimpleNamespace(num_scheduled_tokens={"r": 1}, preempted_req_ids=(),
                                   scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=()))
        pool = SimpleNamespace(num_gpu_blocks=32, get_num_free_blocks=Mock(return_value=24))
        plane.scheduler = SimpleNamespace(requests={"r": request}, running=[request], schedule=schedule,
                                          kv_cache_manager=SimpleNamespace(block_pool=pool))
        plane.config = SimpleNamespace(pool_name="main", kv_block_size_tokens=16, kv_bytes_per_token=4)
        plane.specs = {"r": SimpleNamespace(input_tokens=3, prefix_hit_tokens=0, output_tokens=5)}
        plane.attention_layout = "paged_varlen"
        plane.bytes_per_page = 64 if cls is StorageControlPlane else 256
        plane.highwater = {"r": 3}
        plane.index = plane.version = 0
        plane._fast_steps_enabled = plane._fast_grouped_transport = plane._omit_record_history = True
        plane._parked = plane.pending = None
        plane._append_only = {"r": [object()]}
        return plane

    def test_local_and_wire_steps_match_for_both_cache_layouts(self):
        for cls in (StorageControlPlane, NativeGroupedSessionControl):
            with self.subTest(cls=cls):
                local, remote = self.plane(cls), self.plane(cls)
                step = local.plan_local_step(0)
                self.assertEqual(step, remote.plan_step(0))
                self.assertIs(remote._wire_step.step, remote.pending[0])
                self.assertFalse(hasattr(local, "_wire_step"))
                if cls is StorageControlPlane:
                    self.assertEqual(step.embedding_token_ids, (7,))
                for free in (24, 0, 31):
                    local.pool.get_num_free_blocks.return_value = free
                    self.assertEqual(local.local_kv_bytes(), local.storage_snapshot(True)["referenced_bytes"])

    def test_feedback_order_chunked_prefill_and_explicit_samples(self):
        plane = LatestControlPlane()
        step = SimpleNamespace(generated_tokens={"z": 0, "b": 1, "a": 1}, finished_request_ids=())
        rows = [SimpleNamespace(request_id=rid, new_token_ids=[7], finish_reason=None) for rid in ("a", "b")]
        update = Mock(return_value={0: SimpleNamespace(outputs=rows)})
        plane.scheduler = SimpleNamespace(update_from_output=update)
        with patch.dict("sys.modules", {"vllm.v1.outputs": SimpleNamespace(ModelRunnerOutput=SimpleNamespace)}):
            plane.pending = (step, "plan")
            plane.complete_step(step, 0)
            output = update.call_args.args[1]
            self.assertEqual(output.req_ids, ["z", "b", "a"])
            self.assertEqual(output.req_id_to_index, {"z": 0, "b": 1, "a": 2})
            self.assertEqual(output.sampled_token_ids, [[], [0], [0]])
            self.assertIsNot(output.sampled_token_ids[1], output.sampled_token_ids[2])
            plane.scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(vocab_size=10))
            plane.pending = (step, "plan")
            with self.assertRaises(ValueError):
                plane.complete_step(step, 0, sampled_token_ids={"a": [10], "b": [1], "z": []})
            update.assert_called_once()
            plane.complete_step(step, 0, sampled_token_ids={"a": [4], "b": [1], "z": []})
            self.assertEqual(update.call_args.args[1].sampled_token_ids, [[], [1], [4]])
            plane.pending = (step, "plan")
            update.return_value = {}
            with self.assertRaisesRegex(RuntimeError, "feedback disagrees"):
                plane.complete_step(step, 0)


class StepSnapshotTests(TestCase):
    def worker(self):
        worker = object.__new__(VLLM030SchedulerProcess)
        worker._fast_steps = worker._session_storage = True
        worker._closed = False
        worker._process = Mock()
        worker._process.is_alive.return_value = True
        return worker

    def test_only_immediate_compact_read_can_consume(self):
        w = self.worker()
        with patch.object(VLLMSchedulerProcess, "_rpc",
                          side_effect=[("step", {"free": 3}), {"free": 2}]) as remote:
            self.assertEqual(w._rpc(("plan_step", 1)), "step")
            self.assertEqual(w.rpc("storage_snapshot", True), {"free": 3})
            self.assertEqual(w.rpc("storage_snapshot", True), {"free": 2})
            self.assertEqual(remote.call_count, 2)

    def test_intervening_command_or_full_read_invalidates(self):
        for command in (("add_request", "new"), ("storage_snapshot",)):
            w = self.worker()
            with patch.object(VLLMSchedulerProcess, "_rpc",
                              side_effect=[(None, {"free": 3}), None, {"free": 1}]) as remote:
                w._rpc(("complete_step", "id", 2, False, False, False))
                w._rpc(command)
                self.assertEqual(w.rpc("storage_snapshot", True), {"free": 1})
                self.assertEqual(remote.call_count, 3)
