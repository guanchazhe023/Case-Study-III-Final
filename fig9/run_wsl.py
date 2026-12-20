"""Windows launcher for the local AsterMind CPU WSL image. No automount required."""
import argparse
from pathlib import Path
import subprocess as sp
import sys
import uuid
import io
import tarfile

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument("--distro",default="AsterMind-11-95f3838ff7b1")
p.add_argument("--output",type=Path)
p.add_argument("--source-revision",help="Use a committed engine for a cold A/B run with the same measurement scripts")
p.add_argument("--time-startup",action="store_true",help="Measure cold Qwen3 worker initialization in the disposable archive")
p.add_argument("--deep-startup",action="store_true",help="Trace parent, preload server and worker initialization in the scratch copy")
p.add_argument("--no-preinspect",action="store_true",help="Use original cold initialization for --fresh")
p.add_argument("--share-imports",action="store_true",help="Use isolated Linux CPU preload for --fresh")
p.add_argument("--compress-trace",action="store_true",help="Losslessly compress the communication log during --fresh")
p.add_argument("--ring",type=int,choices=[16,32,64,96,128])
p.add_argument("--sharechat-seconds",type=int,help="Replay a ShareChat weekday window on the ring")
p.add_argument("--sharechat-start",type=int,default=0,help="Start second in the ShareChat weekday trace")
p.add_argument("--context-limit",type=int,default=40960)
p.add_argument("--load-rates",type=int,nargs="+",help="Independent constant-rate pulses on the ring, in requests/s")
p.add_argument("--pulse-seconds",type=int,default=4)
p.add_argument("--lengths",type=int,nargs=2,metavar=("INPUT","OUTPUT"))
p.add_argument("--dynamic-pairs",action="store_true",help="Send 2N simultaneous unpinned requests per ring burst")
p.add_argument("--time-selection",action="store_true",help="Time route selection and capture representative Cell estimates in the scratch archive")
p.add_argument("--time-replay",action="store_true",help="Measure exclusive main wall time and Cell CPU in the scratch archive")
p.add_argument("--bursts",type=int,choices=range(2,61),default=30,metavar="2..60")
p.add_argument("--count-events",action="store_true",help="Collect callback counts during replay")
p.add_argument("--stages", choices=["light","detail"],help="Time Engine and Cell execution in the disposable worker copy")
p.add_argument("--memory", action="store_true",help="Sample Linux RSS/PSS/USS of the replay and descendants")
p.add_argument("--collect",help="Collect existing results from /tmp/fig9-... in this WSL image")
mode=p.add_mutually_exclusive_group()
mode.add_argument("--startup-ab",action="store_true",help="Compare Kimi-K3 Fast startup modes and exact results")
mode.add_argument("--fresh",choices=["request","batch"],help="Build an independent orbital Fast case and measure QoS")
mode.add_argument("--test",action="store_true",help="Run runtime tests without replay")
mode.add_argument("--test-fast",action="store_true",help="Run Fast and startup tests without replay")
mode.add_argument("--scenario",type=Path,help="Pass an unmodified config to scripts/run_fast_offline.py")
mode.add_argument("--requests", choices=["optical","static","control","native"])
mode.add_argument("--wildchat-window", type=int, help="Start second of a 300 s window from the full WildChat trace")
p.add_argument("--trace", type=Path, help="Compressed-day session_requests.jsonl for --wildchat-window")
mode.add_argument("--baseline-test",action="store_true",help="Check the unmodified W41 communication suite")
mode.add_argument("--detail",action="store_true",help="Compare Detail worker and engine")
mode.add_argument("--probe",choices=["startup","modes","links","prefill","qwen8"],help="Single-Cell Fig.9 diagnostics")
mode.add_argument("--optical",action="store_true",help="Check one two-satellite Cell with ISLSim")
mode.add_argument("--cell-only",action="store_true",help="Compare against archived engine results")
mode.add_argument("--ablation",action="store_true",help="Hold workload and physical links fixed and isolate local compaction")
args=p.parse_args()
if args.lengths is None:
    args.lengths = (128,4) if args.probe=="qwen8" else (32768,16)
if args.probe=="qwen8" and (min(args.lengths)<1 or sum(args.lengths)>4096):
    p.error("Qwen8 probe requires a positive prompt and output within the 4096 token context")
if args.load_rates:
    if (not args.ring or args.sharechat_seconds or args.dynamic_pairs or min(args.load_rates)<1
            or min(args.lengths)<1 or args.lengths[1]<2 or sum(args.lengths)>args.context_limit
            or not 1<=args.pulse_seconds<=60 or len(args.load_rates)>60):
        p.error("use --load-rates with a ring, positive rates, valid token lengths and 1–60 s pulses")
if args.sharechat_seconds is not None and not (
        args.fresh=="request" and args.ring and args.trace and 0<args.sharechat_seconds<=86400
        and not (args.time_selection or args.dynamic_pairs)):
    p.error("ShareChat requires --fresh request --ring and --trace without synthetic burst options")
if args.ring and (args.fresh!="request" or (args.ring>16 and not args.share_imports)):
    p.error("Use --fresh request and for large rings --share-imports on this WSL host")
if args.dynamic_pairs and not args.ring:
    p.error("--dynamic-pairs requires --ring")
if args.time_selection and not (args.dynamic_pairs and args.time_startup):
    p.error("--time-selection requires --dynamic-pairs and --time-startup")
if args.time_replay:
    if args.sharechat_seconds and args.time_startup:
        p.error("ShareChat replay profiling uses compact per-worker counters without --time-startup")
    if not args.sharechat_seconds and not (args.dynamic_pairs and args.time_startup and not args.time_selection):
        p.error("--time-replay requires ShareChat or --dynamic-pairs --time-startup without --time-selection")
if args.no_preinspect and not args.fresh:
    p.error("--no-preinspect requires --fresh")
if (args.share_imports or args.compress_trace) and not args.fresh:
    p.error("--share-imports and --compress-trace require --fresh")
if args.no_preinspect and args.share_imports:
    p.error("--share-imports performs its own isolated model inspection")
if args.time_startup and args.fresh != "request":
    p.error("--time-startup requires --fresh request")
if args.deep_startup and not (args.time_startup and args.share_imports):
    p.error("--deep-startup requires --time-startup and --share-imports")
if (args.stages or args.memory) and args.wildchat_window is None:
    p.error("--stages and --memory require --wildchat-window")
if args.wildchat_window is not None and (not args.trace or not 0 <= args.wildchat_window <= 86100):
    p.error("provide --trace and a start second between 0 and 86100")
if args.probe and args.probe!="qwen8" and not (args.collect or args.trace):
    p.error("--probe requires --trace")
if not (args.test or args.test_fast or args.detail or args.optical or args.baseline_test) and (not args.output or args.output.exists()):
    p.error("provide a new --output directory for replay")
rev="3254279f2361a45ffc89551924eb9478ece81614"
tmp=args.collect or "/tmp/fig9-"+uuid.uuid4().hex
import re
if args.source_revision:
    if not re.fullmatch("[0-9a-f]{7,40}",args.source_revision):
        p.error("provide a local Git commit hash")
    rev=sp.check_output(["git","rev-parse","--verify",args.source_revision+"^{commit}"],cwd=root,text=True).strip()
if not re.fullmatch("/tmp/fig9-[a-z0-9-]+",tmp):
    raise ValueError(tmp)
def linux(*cmd,**kw):
    return sp.run(["wsl.exe","-d",args.distro,"--exec",*cmd],check=True,**kw)
if not args.collect:
    print("Scratch directory",tmp,flush=True)
    linux("mkdir","-m","700",tmp)
    # Exclude tracked deletions as well as overlaying edits. Otherwise stale
    # modules from the archived release can still be discovered and imported.
    excluded = []
    if not (args.baseline_test or args.source_revision):
        removed = sp.check_output(["git", "diff", "--diff-filter=D", "--no-renames", "--name-only", "-z",
                                   rev, "--", "astermind", "tests"], cwd=root)
        excluded = [":(exclude)" + name for name in removed.decode().split("\0") if name]
    with sp.Popen(["git","archive",rev,"astermind","examples/L3_Quick_Start","examples/native","tests","scripts/run_fast_offline.py",*excluded],cwd=root,stdout=sp.PIPE) as src:
        linux("tar","-xf","-","-C",tmp,stdin=src.stdout)
        if src.wait(): raise RuntimeError("git archive failed")
    overlay=io.BytesIO()
    with tarfile.open(fileobj=overlay,mode="w") as tar:
        if args.scenario:
            tar.add(args.scenario,arcname="scenario.json")
        if args.fresh:
            tar.add(root/"fig9"/"fresh_case.py",arcname="fresh_case.py")
            tar.add(root/"fig9"/"scale_case.py",arcname="scale_case.py")
            if args.load_rates:
                pulses = dict(rates=args.load_rates,seconds=args.pulse_seconds,max_len=args.context_limit)
                if args.trace:
                    from sharechat import pressure_lengths
                    pulses.update(pressure_lengths(args.trace,max(args.load_rates)*args.pulse_seconds,
                                                   args.context_limit,981037))
                else:
                    pulses["lengths"]=args.lengths
                payload = __import__("json").dumps(pulses).encode()
                entry = tarfile.TarInfo("pulses.json")
                entry.size = len(payload)
                tar.addfile(entry,io.BytesIO(payload))
            if args.sharechat_seconds:
                from sharechat import prepare
                doc = prepare(args.trace,args.sharechat_seconds,args.context_limit,args.sharechat_start)
                print("ShareChat",len(doc["rows"]),doc["day"],flush=True)
                payload = __import__("json").dumps(doc,separators=(",",":")).encode()
                entry = tarfile.TarInfo("sharechat.json")
                entry.size = len(payload)
                tar.addfile(entry,io.BytesIO(payload))
            if args.time_selection:
                tar.add(root/"fig9"/"selection_probe.py",arcname="selection_probe.py")
            if args.time_replay:
                tar.add(root/"fig9"/"replay_probe.py",arcname="replay_probe.py")
            if args.time_startup:
                tar.add(root/"fig9"/"worker_startup_probe.py",arcname="worker_startup_probe.py")
            if args.deep_startup:
                tar.add(root/"fig9"/"deep_startup_probe.py",arcname="deep_startup_probe.py")
        if args.probe:
            module="startup_probe.py" if args.probe=="startup" else "modes_probe.py"
            tar.add(root/"fig9"/module,arcname="experiment_probe.py")
            if args.trace:
                from wildchat_window import window
                payload = window(args.trace,7800,full_day=args.probe=="startup")
                entry = tarfile.TarInfo("probe.jsonl")
                entry.size = len(payload)
                tar.addfile(entry,io.BytesIO(payload))
        if args.wildchat_window is not None:
            from wildchat_window import window
            payload = window(args.trace, args.wildchat_window)
            entry = tarfile.TarInfo("window.jsonl")
            entry.size = len(payload)
            tar.addfile(entry, io.BytesIO(payload))
        for name in ("profile_case.py","wsl_release.py","detail_smoke.py","stage_probe.py","memory_probe.py"):
            tar.add(root/"fig9"/name,arcname=name)
        # Include new and modified modules from the current working tree.
        names=sp.check_output(["git","diff","--name-only","-z",rev,"--","astermind","tests","scripts/run_fast_offline.py"],
                              cwd=root).decode().split("\0")
        names+=sp.check_output(["git","ls-files","--others","--exclude-standard","-z",
                               "astermind","tests"],cwd=root).decode().split("\0")
        for name in ([] if args.baseline_test or args.source_revision else names):
            if ((name.endswith((".py", "/fast_mode/operators.c", "/hardware_profiles.json"))
                 or name.startswith("astermind/engine/compute/upstream/")
                 or name == "tests/scripts/compute_support_rejections.json")
                    and (root/name).is_file()):
                tar.add(root/name,arcname=name)
    linux("tar","-xf","-","-C",tmp,input=overlay.getvalue())
    run = ("python -m unittest discover -s tests/unit/runtime -p 'test_fast*.py'\n"
           "python -m unittest tests.unit.runtime.test_request_batch tests.unit.runtime.test_cell_time_records "
           "tests.unit.runtime.test_unified_clock tests.unit.runtime.test_request_prerequisites "
           "tests.unit.runtime.test_cell_contracts tests.unit.runtime.test_comm_port "
           "tests.unit.runtime.test_comm_semantics tests.unit.runtime.test_islsim_config "
           "tests.unit.runtime.test_islsim_extended_config tests.unit.runtime.test_routing_policy "
           "tests.unit.runtime.test_comm_refresh tests.unit.runtime.test_network_time_consistency" if args.test or args.baseline_test else
           ("" if args.cell_only else "python profile_case.py base --placement engine\npython profile_case.py sample --profile --placement engine\n") +
           ("" if args.cell_only else "python profile_case.py lifecycle --placement engine --parallel-close\n") +
           "python profile_case.py cell --placement cell --parallel-close")
    if args.ablation:
        run = "\n".join(f"python profile_case.py {name} --cells 1 --limit 2 --short --placement {options}"
                        for name, options in [
                            ("isolated_engine","engine"), ("isolated_cell","cell"),
                            ("shared_engine","engine --shared"), ("shared_full","cell --shared --no-compact"),
                            ("shared_cell","cell --shared")])
    if args.detail:
        run="python detail_smoke.py"
    if args.wildchat_window is not None:
        run = ("python profile_case.py window --trace window.jsonl "
               "--limit 100000 --placement cell --request-level --count-events --parallel-close")
        if args.stages:
            run = f"export FIG9_STAGE_PROBE={args.stages}\npython stage_probe.py\n" + run
        if args.memory:
            run = run.replace("python profile_case.py ", "python memory_probe.py profile_case.py ")
    if args.requests:
        flags="--parallel-close" if args.requests=="static" else "--optical --cells 1 --limit 2"
        run = ""
        run += f"python profile_case.py request --request-level --count-events --placement cell {flags}\n"
        run += f"python profile_case.py batch --count-events --placement cell {flags}"
        if args.requests=="control":
            # Only in the disposable archive, remove local sharing from the
            # legacy batch path. Keep its original first_then_rest delivery.
            run = """sed -i 's/^            limits = .*local_wave_limits(.*$/            limits = {}/' astermind/engine/compute/cell_network.py
python profile_case.py control --count-events --placement cell --optical --cells 1 --limit 2"""
        elif args.requests=="native":
            run="python -m tests.unit.runtime.fast_request_replay"
    if args.test or args.baseline_test:
        # Compare the identical selection on W41 and the working tree.
        run = "set -o pipefail\n" + run
        run += " 2>&1 | cut -c1-200"
    if args.optical:
        run="""python profile_case.py ref --placement engine --optical --cells 1 --limit 2
python profile_case.py cell --placement cell --optical --cells 1 --limit 2
python -c 'import json
a,b=[json.load(open(name+".json")) for name in ("ref","cell")]
for k in ("requests","decisions","transfers","compute_completions"):
    assert a["hashes"][k]==b["hashes"][k], k
assert a["external_sha256"]==b["external_sha256"] and a["config_sha256"]==b["config_sha256"]
print("ISLSim comparison passed")'"""
    if args.probe:
        run = (f"export FIG9_PROBE={args.probe} FIG9_PROMPT={args.lengths[0]} FIG9_OUTPUT={args.lengths[1]}\npython -u profile_case.py probe --probe --cells 1 "
               "--limit 1000000 --placement cell" + (" --trace probe.jsonl" if args.trace else ""))
    if args.fresh:
        run = f"""unset FIG9_REUSE_INFO FIG9_STAGE_PROBE
export RING_CELLS={args.ring or 0} RING_BURSTS={args.bursts}
export FIG9_COMPRESS_TRACE={int(args.compress_trace)}
export FIG9_DYNAMIC_PAIRS={int(args.dynamic_pairs)}
export FIG9_TIME_SELECTION={int(args.time_selection)}
export FIG9_TIME_REPLAY={int(args.time_replay)}
export XDG_CACHE_HOME=$PWD/fresh-cache HF_HOME=$PWD/fresh-cache/hf
{'python worker_startup_probe.py' if args.time_startup else ''}
{'python replay_probe.py' if args.time_replay else ''}
{'python deep_startup_probe.py' if args.deep_startup else ''}
python -u {'memory_probe.py ' if args.ring else ''}fresh_case.py {args.fresh} {'--no-preinspect' if args.no_preinspect else ''} {'--share-imports' if args.share_imports else ''}
{'cp memory.csv fresh/' if args.ring else ''}
tar -czf fresh.tgz fresh"""
    if args.scenario:
        run = """export XDG_CACHE_HOME=$PWD/fresh-cache HF_HOME=$PWD/fresh-cache/hf
python -u scripts/run_fast_offline.py scenario.json fresh --compress-trace
tar -czf fresh.tgz fresh"""
    if args.startup_ab:
        flags = "--placement cell --cells 2 --workers 2 --request-level --count-events"
        run = ("export FIG9_STAGE_PROBE=light\npython stage_probe.py\n"
               f"python -u profile_case.py concurrent {flags}\n"
               f"python -u profile_case.py cold {flags} --no-preinspect")
    if args.test_fast:
        run = ("python -m unittest discover -s tests/unit/runtime -p 'test_fast*.py'\n"
               "python -m unittest tests.unit.runtime.test_cell_startup")
    if args.count_events:
        run = run.replace("python profile_case.py ", "python profile_case.py --count-events ")
    # The packaged WSL appliance can predate the current Uni3Sim C ABI.
    # Compile the exact archived C source when the shipped library differs.
    base = "astermind/engine/compute/upstream"
    source = base + "/src/kernel/csrc/lru_sim.c"
    linux("mkdir", "-p", tmp + "/" + base + "/build")
    library = base + "/build/lru_sim.so"
    src = linux("cat", tmp + "/" + source, stdout=sp.PIPE).stdout
    packaged = linux("cat", "/opt/astermind/app/" + source, stdout=sp.PIPE).stdout
    if src.replace(b"\r\n", b"\n") == packaged.replace(b"\r\n", b"\n"):
        linux("cp", "/opt/astermind/app/" + library, tmp + "/" + library)
    else:
        # The stripped CPU appliance has no compiler. Keep its installed files intact.
        binary = sp.check_output(["wsl.exe", "-d", "Ubuntu", "--exec", "bash", "-c",
            """set -eu
out=$(mktemp)
trap 'rm -f "$out"' EXIT
gcc -O3 -shared -fPIC -x c - -o "$out"
cat "$out" """], input=src)
        linux("tee", tmp + "/" + library, input=binary, stdout=sp.DEVNULL)
    # Build from this snapshot, including paths outside the upstream tree.
    dag_source = tmp + "/astermind/engine/compute/fast_mode/operators.c"
    dag = linux("bash", "-c", 'if [ -f "$1" ]; then cat "$1"; fi',
                "bash", dag_source, stdout=sp.PIPE).stdout
    if dag:
        binary = sp.check_output(["wsl.exe", "-d", "Ubuntu", "--exec", "bash", "-c",
            """set -eu
out=$(mktemp)
trap 'rm -f "$out"' EXIT
gcc -std=c99 -O3 -shared -fPIC -x c - -o "$out"
cat "$out" """], input=dag)
        linux("mkdir", "-p", tmp + "/astermind/engine/build")
        linux("tee", tmp + "/astermind/engine/build/fast_operators.so", input=binary, stdout=sp.DEVNULL)
    linux("bash","-c",f"""set -eu
cd {tmp}
export PATH=/opt/astermind/python/bin:/usr/bin:/bin PYTHONPATH=. PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ORBITServe_VLLM030_SOURCE=/opt/astermind/v030/source
export ORBITServe_VLLM030_PYTHON=/opt/astermind/v030/bin/python LD_LIBRARY_PATH=/opt/astermind/python/lib:/opt/astermind/libdeps
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 MKL_NUM_THREADS=1 VLLM_LOGGING_LEVEL=ERROR
file=astermind/engine/comm/native_allocator.cc
diff --strip-trailing-cr -q "$file" "/opt/astermind/app/$file"
mkdir -p astermind/engine/build
cp /opt/astermind/app/astermind/engine/build/*.so astermind/engine/build/
python wsl_release.py
{run}
""")
if args.test_fast:
    sys.exit(0)
if args.startup_ab:
    import json
    args.output.mkdir(parents=True,exist_ok=False)
    results=[]
    for tag in ("cold","concurrent"):
        raw=linux("cat",tmp+"/"+tag+".json",stdout=sp.PIPE).stdout
        (args.output/(tag+".json")).write_bytes(raw)
        results.append(json.loads(raw))
    old,new=results
    for key in ("config_sha256","trace_sha256","hashes","timings","timeline_events","completed","received"):
        assert old[key]==new[key],key
    for key in ("counts","tokens","peak_kv_bytes","content_hit_tokens","scheduler_hit_tokens"):
        assert old["summary"][key]==new["summary"][key],key
    print("Kimi-K3 matched",old["completed"],old["summary"]["counts"],old["init"],new["init"])
    sys.exit(0)
if args.fresh or args.scenario:
    payload=linux("cat",tmp+"/fresh.tgz",stdout=sp.PIPE).stdout
    args.output.mkdir(parents=True,exist_ok=False)
    with tarfile.open(fileobj=io.BytesIO(payload),mode='r:gz') as tar:
        tar.extractall(args.output,filter="data")
    sys.exit(0)
if args.probe:
    payload=linux("cat",tmp+"/probe.json",stdout=sp.PIPE).stdout
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"probe.json").write_bytes(payload)
    sys.exit(0)
if args.wildchat_window is not None:
    import json
    args.output.mkdir(parents=True, exist_ok=False)
    data=json.loads(linux("cat",tmp+"/window.json",stdout=sp.PIPE).stdout)
    data["trace_window_s"]=[args.wildchat_window,args.wildchat_window+300]
    if args.memory:
        (args.output/"memory.csv").write_bytes(linux("cat",tmp+"/memory.csv",stdout=sp.PIPE).stdout)
    (args.output/"window.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    sys.exit(0)
if args.requests:
    args.output.mkdir(parents=True,exist_ok=False)
    names = {"control":("control",), "native":("native",)}.get(args.requests, ("request","batch"))
    for name in names:
        (args.output/(name+".json")).write_bytes(linux("cat",tmp+"/"+name+".json",stdout=sp.PIPE).stdout)
    sys.exit(0)
if args.ablation:
    args.output.mkdir(parents=True,exist_ok=False)
    for name in ("isolated_engine","isolated_cell","shared_engine","shared_full","shared_cell"):
        (args.output/(name+".json")).write_bytes(linux("cat",tmp+"/"+name+".json",stdout=sp.PIPE).stdout)
    sp.run([sys.executable,str(root/"fig9"/"compare_ablation.py")],cwd=args.output,check=True)
    sys.exit(0)
if args.optical and args.output:
    import json
    pair = [linux("cat",tmp+"/"+name+".json",stdout=sp.PIPE).stdout for name in ("ref","cell")]
    original, current = map(json.loads,pair)
    assert original["external_sha256"] == current["external_sha256"]
    assert all(original["hashes"][key] == current["hashes"][key] for key in
               ("requests","decisions","transfers","compute_completions"))
    args.output.mkdir(parents=True,exist_ok=False)
    for name, payload in zip(("ref","cell"), pair):
        (args.output/(name+".json")).write_bytes(payload)
if args.test or args.detail or args.optical or args.baseline_test:
    sys.exit(0)
args.output.mkdir(parents=True,exist_ok=False)
for name in (("cell.json",) if args.cell_only else ("base.json","sample.json","lifecycle.json","sample.txt","cell.json")):
    payload=linux("cat",tmp+"/"+name,stdout=sp.PIPE).stdout
    (args.output/name).write_bytes(payload)
if args.cell_only:
    (args.output/"base.json").write_bytes((root/"fig9/results/base.json").read_bytes())
    (args.output/"lifecycle.json").write_bytes((root/"fig9/results/lifecycle.json").read_bytes())
sp.run([sys.executable,str(root/"fig9"/"compare.py")],cwd=args.output,check=True)
