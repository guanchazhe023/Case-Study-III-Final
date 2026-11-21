"""Compare the two GLM predictors through a frozen ten-Cell Scheduler/Network harness."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys


def transform(source, variant, window, static_comm=False):
    def change(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"frozen harness seam changed: {old}")
        source = source.replace(old, new)

    for dependency in ("from install_new_comm_combined_optimized import install",
                       "'install_new_comm_combined_optimized'"):
        module = "batch_roofline" if variant == "legacy" else "install_glm_compiled"
        target = dependency.replace("install_new_comm_combined_optimized", module)
        if dependency.startswith("from ") and variant == "legacy":
            target = target.replace("import install", "import Parameters, install")
        change(dependency, target)

    old = ("install(cell,net.communication_policy,moe_timing='exact_seeded',trusted_geometry=True,"
           "max_templates=args.max_templates,grouped_moe=args.grouped_moe,trusted_variable_decode=True)")
    if variant == "candidate":
        change(old, f"""
  def observe_template(**fields):
   journal('template_events').append(dict(cell_id=cid,sim_time_s=float(timeline.now_s),**fields))
  cell.glm_template_event=observe_template
  install(cell,net.communication_policy,moe_timing='expected_uniform',trusted_geometry=True,
          max_templates=args.max_templates,grouped_moe=False,trusted_variable_decode=True,
          compute_groups=True,comm_reuse=True,reuse_current_metadata=True,sparse_families=True,
          static_comm={static_comm})""".strip("\n").lstrip())
    else:
        change(old, """install(cell,net.communication_policy,ml/c.model,residual_layer_s=0.,
          parameters=Parameters(.70,.75,force_sparse_mqa=True),reuse_intra=True)
  cell.batch_roofline_stats['batches']=Journal(cid+'.batch_predictions',write_rows=False)
  cell.template_timing_stats=cell.batch_roofline_stats
  cell.native_static_stats={}
  cell.compact_communication_stats=cell.batch_roofline_stats['intra_reuse']""")
    change("result['source_transform_manifest']=TRANSFORM_MANIFEST",
           "result['source_transform_manifest']=TRANSFORM_MANIFEST\n"
           "result['compute_contract'].update(prediction="+repr(variant)+
           ",moe_timing="+repr("expected_uniform" if variant=="candidate" else "legacy")+
           ",history_duration_cache="+repr(variant=="legacy")+
           ",approximate_efficiency_multiplier="+repr(variant=="legacy")+")\n"
           "result['scheduler_host_s']={'plan':0.,'complete':0.}\n"
           "result['phase_host_s']={}")
    if window == "short":
        check = ("if args.network_offset!=0 or args.horizon not in (300.,7200.,86400.) or not "
                 "0<args.arrival_cutoff<=args.horizon:raise ValueError('explicit validated observation window required')")
        change(check, "if (args.network_offset,args.horizon,args.arrival_cutoff)!=(0.,300.,60.):raise ValueError('short window must match the archived input')")
        change("or not manifest.get('horizon_guard')", "")
    else:
        check=("if float(manifest['horizon_s'])!=args.horizon or "
               "float(manifest['arrival_cutoff_s'])!=args.arrival_cutoff or not manifest.get('horizon_guard')")
        change(check, "if float(manifest['horizon_s'])!=args.horizon or not manifest.get('horizon_guard')")

    change("  raw=plane.plan_step", """  raw=plane.plan_step
  if hasattr(plane,'complete_step'):
   complete=plane.complete_step
   def profile_complete(*a, complete=complete, **kw):
    started=time.perf_counter()
    try:return complete(*a,**kw)
    finally:result['scheduler_host_s']['complete']+=time.perf_counter()-started
   plane.complete_step=profile_complete""")
    change("   step=raw(now)", """   began_plan=time.perf_counter()
   step=raw(now)
   result['scheduler_host_s']['plan']+=time.perf_counter()-began_plan""")
    change("  cells[cid]=cell;contexts[cid]=ctx;planes[cid]=plane;hosts[cid]=host;executors[cid]=ex",
           """  cells[cid]=cell;contexts[cid]=ctx;planes[cid]=plane;hosts[cid]=host;executors[cid]=ex
  result['phase_host_s'].setdefault('lazy_cell_startup',0.)
  result['phase_host_s']['lazy_cell_startup']+=time.perf_counter()-cell_started""")
    change("  if cid in cells:return\n  members=ready['cells'][cid]",
           "  if cid in cells:return\n  cell_started=time.perf_counter()\n  members=ready['cells'][cid]")
    ast.parse(source)
    return source


def main():
    command = argparse.ArgumentParser()
    command.add_argument("--variant", choices=("legacy","candidate"), required=True)
    command.add_argument("--window", choices=("short","busy"), required=True)
    command.add_argument("--base", type=Path, required=True)
    command.add_argument("--rpc", type=Path, required=True)
    command.add_argument("--trace", type=Path, required=True)
    command.add_argument("--cutoff", type=float, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--static-comm", action="store_true")
    command.add_argument("--policy", choices=("nearest", "min_load"), default="nearest")
    args = command.parse_args()
    if args.static_comm and args.variant != "candidate":
        command.error("--static-comm requires --variant=candidate")
    trial = Path(__file__).resolve().parent
    sys.path[:0] = [str(trial), str(args.base)]
    original = Path("/data/orbitserve/dual-jt-day18/workspace/outputs/wildchat-fast-20261114/fast/frame24_day.py")
    workspace = Path("/root/astermind-roofline70-20261114")
    frozen = args.base / "dual_combined_window_transformed.py"
    source = transform(frozen.read_text(encoding="utf-8"), args.variant, args.window, args.static_comm)
    if args.variant == "legacy":
        source = source.replace("native WorkloadGraph-derived compact Roofline; original Scheduler/KV; new Comm", "legacy grouped Roofline with force_sparse_mqa; original Scheduler/KV; legacy Comm", 1)
    manifest = json.loads((args.rpc / "manifest.json").read_text())
    os.environ.update({k:v for k,v in manifest["environment"].items() if k.startswith("ASTER_")})
    os.environ["DAY_DIR"] = str(args.output)
    horizon = manifest["horizon_s"]
    gateway_map = (args.rpc/"workspace/outputs/wildchat-fast-20261114/gateway-map-existing-five.json")
    sys.argv = [__file__, "--arrival-cutoff", str(args.cutoff), "--network-offset","0",
                "--horizon",str(horizon),"--trace",str(args.trace),"--max-templates","8",
                "--gateway-map",str(gateway_map),"--policy",args.policy,
                "--label",f"jt-{args.window}-{args.variant}"]
    args.output.mkdir(parents=True,exist_ok=True)
    generated = args.output / f"{args.variant}-{args.window}-generated.py"
    with generated.open("x", encoding="utf-8") as out:
        out.write(source)
    provenance = dict(frozen=str(frozen), source_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
                      transformed_sha256=hashlib.sha256(source.encode()).hexdigest(),
                      variant=args.variant, static_comm=args.static_comm, window=args.window, rpc=str(args.rpc),
                      policy=args.policy, legacy_force_sparse_mqa=args.variant=="legacy", legacy_predictor_sha256=hashlib.sha256((trial / "batch_roofline.py").read_bytes()).hexdigest(), link_state_index=os.environ.get("ASTER_LINK_STATE_INDEX"),
                      traffic_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest())
    exec(compile(source,str(generated),"exec"),
         dict(__file__=str(generated),OUT=trial,RPC_ROOT=args.rpc,ROOT=workspace,
              SOURCE=original,TRANSFORM_MANIFEST=provenance))


if __name__ == "__main__":
    main()
