"""One disposable, CPU-only model inspection per Fast simulation.

The registry loader checks the model class metadata. On Linux the case-local
server can also fork a pristine CPU scheduler. Each fork owns its mutations.
No weights, populated KV pages, timings or states from past cases are loaded.
"""
from contextvars import ContextVar
from pathlib import Path
import json
import os
import subprocess
import tempfile
import time
import threading

# Set locally in each startup thread. Never set a process-wide cache variable.
current = ContextVar("case_model_info", default=None)
# Only the disposable preload interpreter and its children see this binding.
fork_hardware = ContextVar("case_fork_hardware", default=None)


class HardwareInputs:
    """Parse each distinct hardware document once for this startup only."""
    def __init__(self):
        self.lock = threading.Lock()
        self.documents = {}

    def load(self, path):
        import yaml
        # Use the same text decoding as HWSpec(path). A changed file gets
        # a new entry, even if its pathname and size are unchanged.
        text = path.read_text()
        with self.lock:
            if text not in self.documents:
                cfg = yaml.safe_load(text)
                if not isinstance(cfg, dict):
                    return path  # retain the original loader's validation error
                self.documents[text] = cfg
            return self.documents[text]


class CaseModelInfo:
    def __init__(self, source, python, config_sha, architecture, share_imports=False, *, hardware_files=()):
        self.key = (source, python, config_sha)
        self.tmp = tempfile.TemporaryDirectory(prefix="astermind-inspect-")
        self.root = Path(self.tmp.name)
        self.process = None
        self.server = None
        self.hardware = HardwareInputs()
        env = dict(os.environ)
        env.pop("VLLM_PP_LAYER_PARTITION", None)
        env.update(
            CUDA_VISIBLE_DEVICES="", VLLM_TARGET_DEVICE="cpu", VLLM_PLUGINS="",
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
            VLLM_NO_USAGE_STATS="1", VLLM_CACHE_ROOT=str(self.root / "cache"),
            PYTHONPATH=os.pathsep.join((str(Path(__file__).resolve().parents[3]), str(source))),
        )
        try:
            if share_imports:
                import astermind
                from .case_fork import Server
                env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
                env["PYTHONPATH"] += os.pathsep + str(Path(astermind.__file__).resolve().parents[1])
                self.server = Server(source, python, self.root, architecture, env, hardware_files=hardware_files)
                return
            self.process = subprocess.Popen(
                [str(python), "-m", __name__, str(source), architecture, str(self.root)], env=env)
        except BaseException:
            self.tmp.cleanup()
            raise

    def for_worker(self, source, python, config_sha):
        if self.key == (source, python, config_sha):
            return str(self.root / "ready")
        return None

    def call(self, create, cell):
        token = current.set(self)
        try:
            return create(cell)
        finally:
            current.reset(token)

    def close(self):
        try:
            if self.server is not None:
                self.server.close()
                return
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        finally:
            self.tmp.cleanup()


def start(root, cells, identities, share_imports=False):
    """Fast path for homogeneous native CPU workers; otherwise use cold inspection."""
    source = os.environ.get("ORBITServe_VLLM030_SOURCE")
    python = os.environ.get("ORBITServe_VLLM030_PYTHON")
    if not source or not python or not cells:
        return None
    # Prefix caching changes scheduler state, not CPU imports or the model class.
    # Only explicit 0.30 workers can opt in without a session adapter.
    if any(c.deployment != "colocated" or c.parallel.dp != 1
           or c.scheduler_adapter not in ("auto", "vllm_0_30")
           or (not c.prefix_caching and c.scheduler_adapter != "vllm_0_30") for c in cells):
        return None
    hashes = {identities[c.id]["files"]["model"]["sha256"] for c in cells}
    if len(hashes) != 1:
        return None
    # Use the same schema and provenance checks as the serving runtime.
    # Inspect the container's registered class, not a nested text decoder.
    from src.serving.workload.model_config import load_model_config
    model_path = root / cells[0].model
    try:
        load_model_config(model_path)
    except (TypeError, KeyError, ValueError):
        return None
    arch = json.loads(model_path.read_bytes()).get("architectures")
    if not isinstance(arch, list) or len(arch) != 1 or not isinstance(arch[0], str):
        return None
    automatic = share_imports is None
    if automatic:
        share_imports = hasattr(os, "fork") and Path("/proc/self/task").is_dir()
    try:
        hardware_files = tuple(dict.fromkeys(
            str((root / c.hardware).resolve()) for c in cells if getattr(c, "hardware", None)
        )) if share_imports else ()
        return CaseModelInfo(Path(source).resolve(), Path(python).absolute(), hashes.pop(), arch[0],
                             share_imports, hardware_files=hardware_files)
    except OSError:
        if share_imports and not automatic:
            raise
        return None  # No speculative helper available. Native startup remains authoritative.


def inspect(source, architecture, root):
    # Equivalent to the pinned _LazyRegisteredModel's isolated class inspection.
    # This interpreter has no scheduler and exits as soon as it publishes.
    from src.serving.backend.vllm_scheduler_process import (
        vllm030_source_identity, _install_cpu_device_guard, _verify_no_accelerator_access,
    )
    vllm030_source_identity(source)
    baseline = _install_cpu_device_guard()
    from vllm.model_executor.models.registry import ModelRegistry, _LazyRegisteredModel, _ModelInfo
    entry = ModelRegistry.models.get(architecture)
    if not isinstance(entry, _LazyRegisteredModel):
        return
    import importlib.util
    spec = importlib.util.find_spec(entry.module_name)
    if spec is None or not spec.origin:
        return
    path = Path(spec.origin).resolve()
    if not path.is_relative_to(source / "vllm"):
        return
    module_hash = entry._get_modelinfo_module_hash(path)
    info = _ModelInfo.from_model_cls(entry.load_model_cls())
    _verify_no_accelerator_access(baseline)
    entry._save_modelinfo_to_cache(info, module_hash)
    cached = entry._get_cache_dir() / entry._get_cache_filename()
    if cached.is_file():
        # Publish exactly one completed, native-format file by atomic rename.
        staging = root / "staging"
        staging.mkdir()
        cached.rename(staging / cached.name)
        staging.rename(root / "ready")


def seed_private_cache(ready, *, timeout=5.0):
    """Allow a near-finished inspector to publish before duplicating its work."""
    if not ready:
        return False
    try:
        ready = Path(ready)
        deadline = time.monotonic() + timeout
        while not ready.is_dir() and (ready.parent / "inspecting").exists():
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.025)
        files = list(ready.glob("*.json"))
        if len(files) != 1:
            return False
        target = Path(os.environ["VLLM_CACHE_ROOT"]) / "modelinfos"
        target.mkdir(exist_ok=True, parents=True)
        (target / files[0].name).write_bytes(files[0].read_bytes())
        return True
    except OSError:
        return False


if __name__ == "__main__":
    import sys
    root = Path(sys.argv[3])
    marker = root / "inspecting"
    marker.touch()
    try:
        inspect(Path(sys.argv[1]), sys.argv[2], root)
    finally:
        marker.unlink(missing_ok=True)

