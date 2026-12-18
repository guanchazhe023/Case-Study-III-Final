"""Equivalence checks for Fast-only scheduler optimizations."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from astermind.common.bootstrap import activate

activate()
from astermind.engine.compute.cell_storage import history_block_hashes
from astermind.engine.compute.fast_mode.prefix import incremental_hasher
from src.serving.backend.vllm import _NativeVLLMControlPlane
from src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess, VLLMSchedulerProcess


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
