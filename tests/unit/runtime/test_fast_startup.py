"""Case-local metadata handoff never shares a scheduler or an earlier case."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import patch

from astermind.common.bootstrap import activate
ROOT = activate()
from src.serving.backend import case_model_info as info


class FastStartupTests(TestCase):
    def test_fast_session_requests_hybrid_coordinates_only_for_hybrid_budget(self):
        from dataclasses import replace
        from astermind.engine.compute import factory
        from tests.unit.runtime.test_fast_programs import configuration
        from src.serving.backend import vllm_scheduler_process

        for hybrid in (False, True):
            cfg = replace(configuration("kimi-k3" if hybrid else "qwen3-8b", tp=1, pp=2),
                          compute_mode="fast_mode", enable_prefix_caching=True,
                          kv_block_size_tokens=40960 if hybrid else 16)
            requested = None if hybrid else factory.VLLMSchedulerConfig(
                model="dense", pipeline_parallel_size=2, scheduler_version="0.30.0")
            with self.subTest(hybrid=hybrid), patch.dict(os.environ, {
                    "ORBITServe_VLLM030_PYTHON": sys.executable, "ORBITServe_VLLM030_SOURCE": str(ROOT)
            }), patch.object(factory, "vllm030_byte_budget",
                             return_value=((1024, 1024), 90, (1, 1), ("BLHNC",), hybrid)), \
                    patch.object(vllm_scheduler_process, "VLLM030SchedulerProcess") as worker, \
                    patch.object(factory, "VLLMBackend") as backend:
                factory._fast_vllm030_with_byte_budget(cfg, "main", None, None, requested)
                self.assertIs(worker.call_args.kwargs["session_storage"], True)
                self.assertIs(worker.call_args.kwargs["export_k3_session_state"], hybrid)
                self.assertFalse(worker.call_args.args[0].enable_prefix_caching)
                self.assertIs(backend.call_args.args[1], worker.return_value)

    def test_template_key_ignores_only_ephemeral_directory(self):
        from src.serving.backend.case_fork import template_inputs
        from src.serving.backend.vllm import VLLMSchedulerConfig
        with TemporaryDirectory() as left, TemporaryDirectory() as right:
            for p in left, right:
                (Path(p)/"config.json").write_bytes(b"model A")
            def key(p, tp=2, budget=1, flags=(True,)):
                return template_inputs((VLLMSchedulerConfig(model=p, tensor_parallel_size=tp),
                                        "source", "main", 128, 32, 16, (budget,), (), "colocated", *flags))
            self.assertEqual(key(left), key(right))
            self.assertNotEqual(key(left), key(right, tp=4))
            self.assertNotEqual(key(left), key(right, budget=2))
            # Removing the session flag must distinguish even identical budgets.
            self.assertNotEqual(key(left), key(right, flags=()))
            (Path(right)/"config.json").write_bytes(b"model B")
            self.assertNotEqual(key(left), key(right))

    @skipUnless(sys.platform=="linux","Linux case fork server")
    def test_automatic_preload_supports_one_or_more_native_workers(self):
        with patch.object(info, "CaseModelInfo") as factory:
            for prefix in (True, False):
                self.cells[0].prefix_caching = prefix
                for cells in (self.cells, self.cells[:1]):
                    info.start(ROOT, cells, self.ids, None)
                    self.assertIs(factory.call_args.args[-1], True)
            info.start(ROOT, self.cells, self.ids, False)
            self.assertIs(factory.call_args.args[-1], False)
            self.ids["a"]["files"]["model"]["sha256"] = "other"
            self.assertIsNone(info.start(ROOT, self.cells, self.ids, None))

    def setUp(self):
        self.env = patch.dict(os.environ, ORBITServe_VLLM030_SOURCE="/src",
                              ORBITServe_VLLM030_PYTHON="/python")
        self.env.start()
        self.addCleanup(self.env.stop)
        sub = patch.object(info.subprocess, "Popen")
        self.launch = sub.start()
        self.addCleanup(sub.stop)
        self.launch.return_value.poll.return_value = 0
        self.cells = [NS(id=k, deployment="colocated", parallel=NS(dp=1),
                         scheduler_adapter="vllm_0_30", prefix_caching=True,
                         model="configs/model/qwen3-8b.json") for k in ("a","b")]
        self.ids = {k:{"files":{"model":{"sha256":"same"}}} for k in ("a","b")}

    def start_case(self):
        case = info.start(ROOT, self.cells, self.ids)
        self.assertIsNotNone(case)
        self.addCleanup(case.close)
        return case

    def test_only_this_case_hardware_files_are_preloaded(self):
        with patch.object(info, "CaseModelInfo") as factory:
            for cell in self.cells:
                cell.hardware = "configs/hardware/nvidia_h200.yaml"
            info.start(ROOT, self.cells, self.ids, True)
            expected = str((ROOT / self.cells[0].hardware).resolve())
            self.assertEqual(factory.call_args.kwargs["hardware_files"], (expected,))
            self.cells[1].hardware = "configs/hardware/nvidia_a800.yaml"
            info.start(ROOT, self.cells, self.ids, True)
            self.assertEqual(factory.call_args.kwargs["hardware_files"],
                             (expected, str((ROOT / self.cells[1].hardware).resolve())))
            info.start(ROOT, self.cells, self.ids, False)
            self.assertEqual(factory.call_args.kwargs["hardware_files"], ())

    def test_preload_uses_the_validated_config_container(self):
        import json
        with patch.object(info, "CaseModelInfo") as factory:
            for model in ("glm-5.3", "deepseek-v4-pro", "deepseek-v4-flash",
                          "kimi-k2.6", "deepseek-v3", "qwen3-32b"):
                with self.subTest(model=model):
                    for cell in self.cells:
                        cell.model = f"configs/model/{model}.json"
                    expected = json.loads((ROOT / cell.model).read_bytes())["architectures"][0]
                    self.assertIs(info.start(ROOT, self.cells, self.ids, True), factory.return_value)
                    self.assertEqual(factory.call_args.args[3], expected)

    def test_parallel_cases_and_failed_creation_restore_context(self):
        a, b = self.start_case(), self.start_case()
        self.assertNotEqual(a.root, b.root)
        self.assertEqual(self.launch.call_count, 2)
        gate = Barrier(2, timeout=5)
        def create(cell):
            gate.wait()
            return info.current.get().root
        with ThreadPoolExecutor(max_workers=2) as pool:
            paths = list(pool.map(lambda c: c.call(create, self.cells[0]), [a,b]))
        self.assertEqual(paths, [a.root,b.root])
        with self.assertRaisesRegex(ValueError, "fail"):
            a.call(lambda cell: (_ for _ in ()).throw(ValueError("fail")), self.cells[0])
        self.assertIsNone(info.current.get())

    def test_identity_mismatch_late_cache_and_private_copy(self):
        case = self.start_case()
        src, exe, sha = case.key
        self.assertIsNone(case.for_worker(src,exe,"other"))
        self.assertIsNone(case.for_worker(src/"other",exe,sha))
        self.assertIsNone(case.for_worker(src,exe/"other",sha))
        ready = Path(case.for_worker(src,exe,sha))
        with TemporaryDirectory() as private, patch.dict(os.environ,VLLM_CACHE_ROOT=private):
            self.assertFalse(info.seed_private_cache(ready))
            (case.root/"inspecting").touch()
            self.assertFalse(info.seed_private_cache(ready,timeout=0))
            ready.mkdir()
            (ready/"metadata.json").write_bytes(b"private-data")
            self.assertTrue(info.seed_private_cache(ready))
            file = Path(private)/"modelinfos/metadata.json"
            self.assertEqual(file.read_bytes(),b"private-data")
            file.write_bytes(b"changed")
            self.assertEqual((ready/"metadata.json").read_bytes(),b"private-data")

    def test_unfinished_helper_reaped_and_next_case_starts_empty(self):
        self.launch.return_value.poll.return_value = None
        a = info.start(ROOT, self.cells, self.ids)
        (a.root/"ready").mkdir()
        a.close()
        self.launch.return_value.terminate.assert_called_once()
        self.launch.return_value.wait.assert_called_once()
        self.assertFalse(a.root.exists())
        b = self.start_case()
        self.assertFalse((b.root/"ready").exists())

    def test_mixed_models_and_unsupported_config_do_not_preinspect(self):
        self.ids["b"]["files"]["model"]["sha256"] = "different"
        self.assertIsNone(info.start(ROOT,self.cells,self.ids))
        self.cells[0].prefix_caching = False
        for adapter in ("auto", "vllm_0_11"):
            self.cells[0].scheduler_adapter = adapter
            self.assertIsNone(info.start(ROOT,self.cells[:1],self.ids))
        self.cells[0].scheduler_adapter = "vllm_0_30"
        self.cells[0].parallel.dp = 2
        self.assertIsNone(info.start(ROOT,self.cells[:1],self.ids))
        self.launch.assert_not_called()

    def test_launch_failure_preserves_cold_path(self):
        self.launch.side_effect = OSError("helper unavailable")
        self.assertIsNone(info.start(ROOT,self.cells,self.ids))

    def test_hardware_yaml_parsed_once_per_case_but_instances_are_private(self):
        import yaml
        from src.kernel.hardware_spec import HWSpec
        path=ROOT/"configs/hardware/nvidia_h200.yaml"
        first, second = self.start_case(), self.start_case()
        with patch.object(yaml, "safe_load", wraps=yaml.safe_load) as parse:
            with ThreadPoolExecutor(max_workers=6) as pool:
                configs=list(pool.map(first.hardware.load, [path]*12))
            self.assertEqual(parse.call_count,1)
            self.assertIsNot(configs[0],second.hardware.load(path))
            self.assertEqual(parse.call_count,2)
        a,b=HWSpec(configs[0]),HWSpec(configs[1])
        self.assertEqual(a._source_config,HWSpec(path)._source_config)
        self.assertIsNot(a.resources,b.resources)
        a._source_config["features"]["kernel_memory_model"]="test-only"
        self.assertEqual(b._source_config,configs[0])
        self.assertNotEqual(a._source_config,b._source_config)

    def test_changed_hardware_same_path(self):
        inputs=info.HardwareInputs()
        with TemporaryDirectory() as folder:
            p=Path(folder)/"device.yaml"
            p.write_text("size: 1")
            self.assertEqual(inputs.load(p),{"size":1})
            p.write_text("size: 2")
            self.assertEqual(inputs.load(p),{"size":2})

    @skipUnless(sys.platform=="linux","Linux file change monitor")
    def test_watch_invalidates_all_readers_on_write_or_replace(self):
        from src.serving.backend.case_release import watch_release
        for operation in ("write","replace","create"):
            with self.subTest(operation=operation), TemporaryDirectory() as folder:
                root=Path(folder)
                (root/"pkg").mkdir()
                src=root/"pkg"/"code.py"
                src.write_text("old")
                alt=root/"new.py"
                alt.write_text("new")
                watch=watch_release(root)
                self.assertIsNotNone(watch)
                try:
                    watch.check(root)
                    with self.assertRaises(RuntimeError):
                        watch.check(root/"pkg")
                    if operation=="write":
                        src.write_text("new")
                        src.write_text("old")
                    elif operation=="replace":
                        alt.replace(src)
                    else:
                        (root/"pkg"/"other.py").touch()
                    for _ in range(2):
                        with self.assertRaisesRegex(RuntimeError,"source changed"):
                            watch.check(root)
                finally:
                    watch.close()

    @skipUnless(sys.platform=="linux","Linux file change monitor")
    def test_unwatchable_release_retains_full_validation(self):
        from src.serving.backend import case_release, vllm_scheduler_process as sdk
        with TemporaryDirectory() as folder:
            root=Path(folder)
            (root/"alias").symlink_to(root)
            self.assertIsNone(case_release.watch_release(root))
            with patch.object(sdk,"_PACKAGED_RELEASE",True), patch.object(sdk,"_case_release",None):
                sdk.begin_case_release(root)
                self.assertIsNone(sdk._case_release)
                with patch.object(sdk,"vllm030_source_identity"),patch.object(
                    sdk,"_package_python_manifest",return_value=(1,"bad")):
                    with self.assertRaisesRegex(RuntimeError,"pinned source"):
                        sdk.vllm030_allocator_source_identity(root)

    @skipUnless(sys.platform=="linux","Linux file change monitor")
    def test_confirm_revalidates_and_discards_guard_after_failure(self):
        from src.serving.backend import vllm_scheduler_process as sdk
        with TemporaryDirectory() as folder, patch.object(sdk,"_PACKAGED_RELEASE",True), \
                patch.object(sdk,"_case_release",None), patch.object(sdk,"vllm030_source_identity") as verify:
            root=Path(folder)
            sdk.begin_case_release(root)
            self.assertIsNotNone(sdk._case_release)
            verify.side_effect=RuntimeError("mismatch")
            with self.assertRaisesRegex(RuntimeError,"mismatch"):
                sdk.confirm_case_release(root)
            self.assertEqual(verify.call_count,2)
            self.assertIsNone(sdk._case_release)

    def test_import_server_lifetime_and_environment(self):
        with patch("src.serving.backend.case_fork.Server") as launch:
            case = info.start(ROOT,self.cells,self.ids,share_imports=True)
            with self.assertRaisesRegex(RuntimeError,"broken"):
                try:
                    self.assertIs(case.server,launch.return_value)
                    self.assertEqual(launch.call_args.args[-1]["CUDA_VISIBLE_DEVICES"],"")
                    self.assertEqual(launch.call_args.args[-1]["OMP_NUM_THREADS"],"1")
                    raise RuntimeError("broken")
                finally:
                    case.close()
            launch.return_value.close.assert_called_once()
            self.assertFalse(case.root.exists())

    def test_refuse_multithreaded_template(self):
        from src.serving.backend.case_fork import check_single_thread
        with patch.object(Path,"iterdir",return_value=iter(["1","2"])):
            with self.assertRaisesRegex(RuntimeError,"multithreaded"):
                check_single_thread()

    def test_worker_timeout_then_exit(self):
        from src.serving.backend.case_fork import Child, select, subprocess
        if not hasattr(select, "poll"):
            self.skipTest("requires poll")
        reader, writer = os.pipe()
        child = Child(101,reader,None)
        try:
            self.assertIsNone(child.poll())
            with self.assertRaises(subprocess.TimeoutExpired):
                child.wait(0)
        finally:
            os.close(writer)
        self.assertEqual(child.wait(1),0)
        self.assertEqual(child.poll(),0)
        self.assertIsNone(child.fd)

    def test_compressed_trace_matches_native_rows_across_chunks(self):
        from astermind.engine.comm.event_runtime import TickTrace
        from astermind.engine.compute.offline.summary import _PackedTickTrace
        loop = NS(now_s=NS(ticks=0))
        plain, packed = TickTrace(loop), _PackedTickTrace(loop)
        for i in range(2050):
            loop.now_s.ticks = 12345678901234567890 + i
            row = dict(kind="service", id=i, resources=["a","b"], rate=1.25)
            plain.append(row)
            packed.append(row)
        self.assertEqual(len(packed.chunks),2)
        self.assertEqual(list(packed),list(plain))
        self.assertEqual(packed[-1],plain[-1])

