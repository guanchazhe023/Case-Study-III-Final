"""Guard KV publication and offline summary boundaries."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from astermind.common.bootstrap import activate

activate()
from astermind.engine.compute.offline.summary import FastSummary
from astermind.engine.compute.native_cell_storage import StorageControlPlane
from astermind.engine.compute.latest_vllm_backend import LatestControlPlane


class PublishTests(TestCase):
    def test_fences_and_holes(self):
        plane = object.__new__(StorageControlPlane)
        blocks = [NS(block_id=i,block_hash=bytes([i])) for i in range(4)]
        plane._append_only = {"r": blocks}
        plane.config = NS(kv_block_size_tokens=16)
        req = NS(num_computed_tokens=15)
        plane.scheduler = NS(requests={"r":req})
        plane.ready_hashes,plane._published,plane.version = {},{},0
        step = NS(generated_tokens={"r":1},finished_request_ids=())
        with patch.object(LatestControlPlane,"complete_step",return_value=0):
            plane.complete_step(step,1)
            self.assertEqual(plane.ready_hashes,{})
            req.num_computed_tokens=48
            blocks[1].block_hash=None
            plane.complete_step(step,2)
            self.assertEqual(set(plane.ready_hashes),{0,2})
            self.assertEqual(plane._published["r"],1)
            blocks[1].block_hash=b"ready"
            step.finished_request_ids=("r",)
            plane.complete_step(step,3)
            self.assertEqual(plane.ready_hashes[1],b"ready")
            self.assertNotIn("r",plane._published)

    def test_summary_keeps_admission_failures(self):
        plane = object.__new__(StorageControlPlane)
        plane._omit_record_history = True
        plane.records = []
        pool = NS(get_num_free_blocks=lambda:0)
        plane.scheduler=NS(requests={},kv_cache_manager=NS(block_pool=pool,watermark_blocks=0))
        plane._record("r","scheduled")
        plane._record("r","capacity_unsatisfiable")
        self.assertEqual([r["state"] for r in plane.records],["capacity_unsatisfiable"])

    def test_detailed_rejected_before_installing_sinks(self):
        sim = NS(config=NS(compute_mode="detailed"))
        with self.assertRaises(ValueError):
            FastSummary(sim)
