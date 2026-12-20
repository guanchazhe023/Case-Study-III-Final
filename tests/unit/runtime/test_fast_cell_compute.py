"""Cell computation must stay behind the native scheduling boundary."""
import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from astermind.common.bootstrap import activate
activate()
from astermind.engine.compute.cell_compute import CellCompute
from astermind.engine.compute.fast_mode.predictor import Predictor, Row
from astermind.engine.compute.serving import ServingScheduler
from astermind.engine.simulation import Simulation
from src.serving.backend import vllm_scheduler_process as rpc


def config():
    root = Path(__file__).resolve().parents[3]
    model = json.loads((root/"astermind/engine/compute/upstream/configs/model/kimi-k3.json").read_text())
    layers = model.get("text_config", model)["num_hidden_layers"]
    return dict(name="kimi-k3", model=model, tp=8, dp=1, ep=1,
                ranges=((0, layers//2), (layers//2, layers)))


def step(index, *, phase="decode", history=9, count=1):
    row = NS(request_id="r", phase=phase, computed_tokens=history, scheduled_tokens=count,
             data_parallel_rank=0)
    return NS(schedule=NS(step_id=index, requests=(row,)), finished_request_ids=())


class CellComputeTests(TestCase):
    def test_grant_is_sent_once_and_uses_long_timeout(self):
        from collections import Counter
        worker = object.__new__(rpc.VLLM030SchedulerProcess)
        worker._closed = False
        worker._process = Mock()
        worker._connection = Mock()
        worker.cell_messages = Counter()
        worker._receive = Mock(return_value=("ok", {"counts":{"batches":11}}))
        args = (3, 7, [], [], {})
        worker.submit_advance(*args)
        worker._receive.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "another Cell"):
            worker.submit_advance(*args)
        worker.advance_requests(*args)
        worker._connection.send.assert_called_once_with(("advance_requests", *args))
        worker._receive.assert_called_once_with(rpc._PRODUCTION_TRACE_COMMAND_TIMEOUT_S)
        self.assertEqual(worker.cell_messages, {"advance_requests":1})
        self.assertEqual(worker.cell_batches, 11)

    def test_private_price_distinguishes_order_logits_and_observers(self):
        from collections import Counter
        from astermind.engine.compute.fast_mode.comm_reuse import BoundCommunicationPlan, UnsupportedFormation
        plan = object.__new__(BoundCommunicationPlan)
        policy = NS(intra_hierarchy=None)
        plan.routes = NS(frame=NS(revision=7))
        plan.runtime = NS(_refresh=lambda:plan.routes, active={}, tasks={}, policy=policy,
                          shared_bandwidth=False, capacities={}, loop=NS(now_s=0))
        plan.revision, plan.capacities, plan._hierarchy = 7, plan.runtime.capacities, None
        plan._policy_fields = vars(policy).copy()
        plan._shape_prices = {}
        plan.deadline = None
        plan.inputs = ()
        plan.boundaries = plan.maxima = ((),)
        plan.direct = None
        plan.pricing = NS(program=NS(tp=1, dp=2, experts=(("group",),)),
                          _expert_seconds=Mock(side_effect=lambda ref, group, b: 2*b.replica_tokens[0]+b.replica_logits[1]))
        plan.stages = ((),)
        plan.stats = Counter()
        plan.private_local, plan._cacheable = True, False
        batch = NS(replica_tokens=(1,3),replica_logits=(1,1))
        self.assertEqual(plan.price(batch), plan.price(batch))
        batch.replica_tokens = (3,1)
        self.assertEqual(plan.price(batch)[0], 7)
        batch.replica_logits = (1,0)
        self.assertEqual(plan.price(batch)[0], 6)
        self.assertEqual(plan.price(batch, observe=Mock())[0], 6)
        self.assertEqual(plan.pricing._expert_seconds.call_count, 4)
        for i in range(140):
            batch.replica_tokens = (i,1)
            plan.price(batch)
        self.assertEqual(len(plan._shape_prices),128)
        plan.routes.frame.revision += 1
        with self.assertRaises(UnsupportedFormation):
            plan.price(batch)

    def test_request_and_pp_share_one_live_optical_link(self):
        from astermind.builder.config import SimulationConfig
        from astermind.engine.clock import Time
        from astermind.engine.comm.operator import CommunicationOperator
        from astermind.engine.network_host import DeviceRuntimeHost, DeviceCommunicationRuntime
        from tests.unit.runtime.test_comm_port import scenario

        data = scenario()
        data["physical"]["links"][-1].update(distance_km=1., islsim_config={})
        config = SimulationConfig.model_validate(data)
        topology = config.topology()
        host = DeviceRuntimeHost(topology, config)
        network = DeviceCommunicationRuntime(host, topology)
        self.addCleanup(host.close)
        self.addCleanup(network.close)
        comm = network.communication_policy
        sim = object.__new__(Simulation)
        sim.loop, sim.network = host.timeline, network
        observations, done = [], {}
        comm.submit_transfer("request", "ag", "bg", 1000,
                             lambda: done.update(request=host.now), self.fail)
        def pp():
            op = CommunicationOperator("send_recv", None, ("ag", "bg"), 500, "payload")
            comm.submit(op, lambda _: done.update(pp=host.now), self.fail, task_id="pp")
        host.timeline.schedule(Time.from_ns(200), 1, "submit_pp", pp)
        def observe():
            resources = sim.link_view()["resources"]
            link, = (v for k,v in resources.items() if k[1:] == ("at", "bt"))
            observations.append((link["active_flows"], link["utilization"], sorted(comm.rates.values())))
        for ns in (50, 300, 1300, 1700):
            host.timeline.schedule(Time.from_ns(ns), 3, "read_link", observe)
        host.run()
        self.assertEqual(observations, [(1, 1., [1.]), (2, 1., [.5, .5]), (1, 1., [1.]), (0, 0., [])])
        self.assertEqual(done["request"] - done["pp"], Time.from_ns(300))
        self.assertGreater(done["pp"], Time.from_ns(4500))

    def test_prefill_chunk_then_decode_and_runtime_fallback(self):
        spec = {"r": NS(input_tokens=9)}
        worker = CellCompute(config(), NS(specs=spec))
        worker.predictor.estimate = Mock(wraps=worker.predictor.estimate)
        reference = Predictor(**config())
        for index, row in enumerate((Row("prefill",4,0,0,0), Row("prefill",5,4,0,1),
                                     Row("decode",1,9,0,1))):
            actual = worker.predict(step(index, phase=row.phase, history=row.history, count=row.query))
            expected = reference.estimate((row,))
            combined, detail = reference.estimate((row,), with_detail=True)
            self.assertEqual(combined, expected)
            self.assertEqual(detail, reference.estimate((row,), runtime_detail=True))
            self.assertEqual(actual.stage_compute_s, expected.stage_compute_s)
            self.assertEqual(actual.replica_logits, expected.replica_logits)
            self.assertEqual(actual.replica_tokens, expected.replica_tokens)
            self.assertEqual(worker.phase_detail(index), reference.estimate((row,),runtime_detail=True))
            self.assertIs(worker.phase_detail(index), worker.phase_detail(index))
            self.assertEqual(worker.predictor.estimate.call_count, index + 1)
            with self.assertRaises(RuntimeError):
                worker.phase_detail(index-1)

    def test_device_guard_interval_and_shutdown(self):
        pipe = Mock()
        pipe.recv.side_effect = [("has_work",)] * 2049 + [("close",)]
        control = NS(scheduler_config=NS(scheduler_version="0.30.0"),
                     has_work=lambda: False, close=Mock())
        with patch.object(rpc, "_verify_no_cuda_context") as light, \
             patch.object(rpc, "_verify_no_accelerator_access") as full:
            rpc._serve_scheduler_commands(pipe, control, frozenset())
        self.assertEqual(light.call_count, 2048)
        self.assertEqual(full.call_count, 2)  # periodic and close

    def test_worker_packages_both_ordinary_and_paired_batches(self):
        commands = [
            ("bind_cell_compute", ("fast", config(), None)), ("enable_fast_transport",),
            ("admit_cell_request", NS(request_id="r"), {"turn":1}),
            ("plan_step", 1), ("complete_for_resume", 0, 2),
            ("complete_step", 1, 3, False, False, False), ("plan_step", 4), ("close",),
        ]
        pipe = Mock()
        pipe.recv.side_effect = commands
        control = NS(specs={"r": NS(input_tokens=9)}, scheduler_config=NS(scheduler_version="0.30.0"),
                     runtime_info={"session_storage": True}, prepare_history=Mock(), add_request=Mock(),
                     plan_step=Mock(side_effect=[step(0), step(1,history=10), None]),
                     complete_step=Mock(return_value=0.), close=Mock(),
                     storage_snapshot=lambda compact: {"waiting_request_ids": [], "referenced_bytes":0})
        with patch.object(rpc, "_verify_no_cuda_context"), patch.object(rpc, "_verify_no_accelerator_access"):
            rpc._serve_scheduler_commands(pipe, control, frozenset())
        control.prepare_history.assert_called_once_with("r", {"turn":1})
        self.assertEqual(pipe.send.call_args_list[0].args[0], ("ok", os.getpid()))
        messages = [pickle.loads(c.args[0])[1] for c in pipe.send_bytes.call_args_list]
        first, second = messages[0][0], messages[1][2]
        self.assertEqual([first[0].schedule.step_id, second[0].schedule.step_id], [0,1])
        self.assertEqual(first[1].replica_tokens, (1,))
        self.assertIsNone(messages[-1][0])
        self.assertEqual(control.complete_step.call_count, 2)

    def test_engine_view_never_fetches_worker_state(self):
        cell = object.__new__(ServingScheduler)
        cell.cell_id, cell.loop = "c", NS(now_s=1)
        cell._waiting, cell._completed, cell._failed = {"b"}, set(), set()
        cell._inflight, cell._kv_bytes, cell._blocked = (step(0), 0), 44, False
        cell._requests = {"b":None,"r":None}
        cell._progress = {"r":{"generated_tokens":3}}
        cell.storage_rpc = Mock(side_effect=AssertionError("unexpected polling"))
        sim = object.__new__(Simulation)
        sim.cells = {"c":cell}
        sim.requests = {"r": NS(session_id="s",context_id=None,parent_context_id=None)}
        sim.state = {"r":{"cell":"c","received_tokens":1,"status":"computing"},
                     "incoming":{"cell":"c","status":"input"}}
        self.assertEqual(sim.cell_loads()["c"]["awaiting_admission_count"], 1)
        self.assertEqual(sim.cell_loads()["c"]["in_flight_request_ids"], ("r",))
        self.assertEqual(sim.cell_loads()["c"]["waiting_request_count"], 1)
        self.assertEqual(sim.request_view("r")["generated_tokens"], 3)
        self.assertEqual(sim.request_view("r")["received_tokens"], 1)
        self.assertEqual(sim.session_view("s")["turns"][0]["cell_phase"], "decode")
        self.assertEqual(sim.session_view("s")["completed_turns"], 0)
        with self.assertRaises(KeyError):
            sim.session_view("unknown")
        cell.storage_rpc.assert_not_called()

    def test_strict_placement_does_not_silently_fall_back(self):
        scheduler = object.__new__(ServingScheduler)
        scheduler.cell_id = "c"
        scheduler.backend, scheduler.batch_executor = NS(), NS()
        scheduler.bind_cell_compute("auto")
        self.assertIsNone(scheduler.cell_worker)
        with self.assertRaises(ValueError):
            scheduler.bind_cell_compute("cell")

