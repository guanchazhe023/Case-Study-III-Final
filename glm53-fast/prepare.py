"""Build a local replay package outside the source tree. Requires Linux and Python 3.12."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
REF = ROOT / "reference"
sys.path.insert(0, str(ROOT / "runtime"))
from settings import tree, digest


def save(path, data):
    path.write_bytes(json.dumps(data, indent=2).encode())


def compile_lib(source, target, compiler, *flags):
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([compiler, "-fPIC", *flags, "-shared", str(source), "-o", str(target)], check=True)


def prepare(base):
    if not __debug__ or sys.platform != "linux" or sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Linux and Python 3.12 without -O")
    if base.exists():
        raise SystemExit("Choose a new directory")
    vllm = Path(os.environ["ORBITServe_VLLM030_SOURCE"]).resolve()
    deps = json.loads((ROOT / "runtime/dependencies.json").read_bytes())
    if tree(vllm / "vllm") != deps["vllm"]:
        raise SystemExit("vLLM source differs from the reference v0.30.0 tree")
    subprocess.run([sys.executable, "-B", str(ROOT/"calibration/rebuild.py")], check=True)
    source = json.loads((REF/"manifest.json").read_bytes())
    crlf = set(json.loads((REF/"crlf.json").read_bytes()))
    lock = json.loads((REF/"release.json").read_bytes())
    assert digest(REF/"release.json") == json.loads((REF/"day70.json").read_bytes())["build"]
    base.mkdir(parents=True)
    work = base/"score_profile"
    engine = work/"engine-build"
    for key, expected in source.items():
        if key.endswith(".so"):
            continue
        src = ROOT/"engine"/key
        if not src.exists():
            src = REPO/key
        data = src.read_bytes()
        if key in crlf:
            data = data.replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
        if hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError(f"Engine source mismatch: {key}")
        dest = engine/key
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    shutil.copyfile(REPO/"pyproject.toml", engine/"pyproject.toml")
    lib = engine/"astermind/engine"
    upstream = lib/"compute/upstream"
    compile_lib(lib/"comm/native_allocator.cc", lib/"build/libcomm_allocator.so", "g++", "-std=c++17", "-O2")
    compile_lib(upstream/"src/kernel/csrc/lru_sim.c", upstream/"build/lru_sim.so", "gcc", "-O3")
    original = deps["engine"]
    engine_hash = tree(engine/"astermind")
    deps["engine"] = engine_hash
    (work/"gx_engines").mkdir()
    engine.rename(work/"gx_engines"/engine_hash)
    print("Engine", engine_hash, "matches reference", original == engine_hash)
    rt = work/"build/runtime"
    shutil.copytree(ROOT/"runtime", rt, ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    for name, expected in lock.items():
        if name not in ("zbase.py","route.so") and digest(rt/name)!=expected:
            raise ValueError(f"Unexpected change to {name}")
    compile_lib(rt/"route.c", rt/"route.so", "gcc", "-O3", "-std=c11")
    # zbase drops the optional workstation-only memory_policy_file before model construction.
    (base/"inputs").mkdir()
    template = "../inputs/kimi-k3-8-1-2-1.json"
    shutil.copyfile(REPO/"fig9-h200/inputs/kimi-k3-8-1-2-1.json", work/template)
    deps[template] = digest(work/template)
    for name, src in [("n19-dawn-dusk.npy", REPO/"fig9-h200/n19-dawn-dusk.npy"),
                      ("hbm19/plane/positions.npy", REF/"plane.npy")]:
        assert digest(src)==deps[name]
        (work/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, work/name)
    deps["python"] = sys.version.split()[0]
    save(rt/"dependencies.json", deps)
    rt.joinpath("control.py").write_bytes(rt.joinpath("control.py").read_bytes().replace(
        original.encode(),engine_hash.encode()))
    save(rt.parent/"release.json", {p.name:digest(p) for p in sorted(rt.iterdir()) if p.is_file()})
    version = digest(rt.parent/"release.json")
    (work/"gx_releases").mkdir()
    rt.parent.rename(work/"gx_releases"/version)
    (work/"local.env").write_text('python=${PYTHON:-python3}\n')
    (base/"run.sh").write_text(
        '#!/bin/bash\nset -eu\ncd "$(dirname "$0")/score_profile"\n'
        ': "${ORBITServe_VLLM030_SOURCE:?Set the absolute vLLM source root}"\n'
        f'exec bash gx_releases/{version}/runtime/start.sh "$@"\n')
    (base/"run.sh").chmod(0o755)
    shutil.copyfile(REPO/"fig9-h200/n19index.json", work/"n19index.json")
    subprocess.run([sys.executable,"-B",str(REPO/"fig9-h200/sample.py")],cwd=work,check=True)
    subprocess.run(["bash",str(base/"run.sh"),"preflight"],env={**os.environ,"PYTHON":sys.executable},check=True)
    print("Portable build",version)


if __name__ == "__main__":
    if len(sys.argv)!=2:
        raise SystemExit("Usage: python prepare.py NEW_DIRECTORY")
    prepare(Path(sys.argv[1]).resolve())
