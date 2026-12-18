"""Guard exact Fast reuse against shape collisions and stale physical or KV state."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from astermind.common.bootstrap import activate

activate()
from astermind.engine.compute.fast_mode.comm_reuse import BoundCommunicationPlan, UnsupportedFormation
from astermind.engine.compute.fast_mode.communication import Transfer
from astermind.engine.compute.fast_mode.summary import FastSummary
from astermind.engine.compute.native_cell_storage import StorageControlPlane
from astermind.engine.compute.latest_vllm_backend import LatestControlPlane


class Policy:
    def __init__(self):
        self.intra_hierarchy = None
        self.rates = {"a": 1}

    def model_dump_json(self):
        return "{}"


class BoundPrices(TestCase):
    def setUp(self):
        routes = NS(frame=NS(revision=1))
        runtime = NS(policy=Policy(), static_timing=True, active=False, tasks={},
                     capacities={}, _refresh=lambda: routes)
        self.plan = p = BoundCommunicationPlan(NS(runtime=runtime, program=NS(tp=2, dp=2, experts=((),))))
        p.routes, p.capacities, p.deadline, p.revision = routes, runtime.capacities, 30, 1
        p._lane_ticks = {}
        p._cacheable = True
        p.inputs = ()
        p.direct = None
        p.boundaries = p.maxima = ((),)
        def ticks(size, frames):
            return size * 10**18
        first = Transfer("all_reduce", "p", (0, 1), 7, 0)
        last = Transfer("all_gather", "logits", (2, 3), 3, 1, logits=True)
        p.stages = ((((first, ticks), 2), ((last, ticks), 1)),)
        self.batch = NS(replica_tokens=(2, 9), replica_logits=(1, 1))

    def test_split_logits_and_observer(self):
        p,b = self.plan,self.batch
        self.assertEqual(p.price(b), (28,30))
        self.assertEqual(p.price(b), (28,30))
        self.assertEqual(p.price(NS(replica_tokens=(1,10), replica_logits=(1,1))), (14,30))
        b.replica_logits = (1,8)
        b.replica_tokens = (1,10)
        self.assertEqual(p.price(b), (24,30))
        visits = []
        self.assertEqual(p.price(b,lambda op,n,t: visits.append(n)), (24,30))
        self.assertEqual(visits,[7,24])
        self.assertEqual(p.stats["shape_hits"],1)

    def test_changes_guard_even_hot_shapes(self):
        p = self.plan
        p.price(self.batch)
        for obj,name,value in [(p.runtime,"active",True),(p.routes.frame,"revision",2),
                               (p.runtime,"capacities",{}),(p.runtime.policy,"rates",{"a":2})]:
            with patch.object(obj,name,value), self.assertRaises(UnsupportedFormation):
                p.price(self.batch)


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
