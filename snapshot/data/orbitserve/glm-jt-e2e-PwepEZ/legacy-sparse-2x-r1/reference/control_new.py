"""Research adapter to the installed real vLLM 0.30 CPU scheduler; no model runner."""
import os,sys,json
from pathlib import Path
from types import SimpleNamespace
p=Path('/root/astermind-roofline70-20261114/outputs/uc3-online-stage-20261114/native')
root=Path('/data/orbitserve/comm-jt-review18')
sys.path[:0]=[str(root),str(p)]
os.environ.update(MIDLAYER_VLLM_SCHEDULER_WORKER="1",VLLM_NO_USAGE_STATS="1",HF_HUB_OFFLINE="1")
from astermind.common.bootstrap import activate
ml=activate()
from src.serving.backend.vllm_scheduler_process import _install_cpu_device_guard
guard=_install_cpu_device_guard()
from plane030 import StorageControlPlane
from src.serving.backend.vllm import BackendConfig
from src.serving.parallelism.pp import pipeline_layer_ranges_for_model
from src.serving.workload.model_config import load_model_config
from src.serving.request_gen.request_stream import RequestSpec

def make(model,max_batched_tokens=16384,num_kv_blocks=20000,max_model_len=131072):
    modelpath=ml/'configs/model'/f'{model}.json'
    m=load_model_config(modelpath)
    ranges=pipeline_layer_ranges_for_model(m,4)
    b=max(m.kv_bytes_per_token_for_layer_range(8,*rng) for rng in ranges)
    cfg=BackendConfig("main","colocated",max_batched_tokens,32,num_kv_blocks,16,b,scheduler_pipeline_depth=1)
    req=SimpleNamespace(model=str(modelpath),tensor_parallel_size=8,pipeline_parallel_size=4,
                        max_model_len=max_model_len,enable_prefix_caching=True,enable_expert_parallel=False)
    from src.serving.parallelism.parallel_config import ParallelConfig
    from src.serving.kv_cache.model_residency import model_rank_residencies
    from src.kernel.hardware_spec import HWSpec
    physical=HWSpec(ml/"configs/hardware/nvidia_h200.yaml").resource_by_role("dram").size_bytes
    ranks=model_rank_residencies(m,ParallelConfig(tensor_parallel_size=8,pipeline_parallel_size=4),worker_role="colocated")
    audited=[dict(rank=r.rank,layer_start=r.layer_start,layer_end=r.layer_end,weight=r.weight_resident_bytes,kv_block_bytes=16*m.kv_bytes_per_token_for_layer_range(8,r.layer_start,r.layer_end),kv=num_kv_blocks*16*m.kv_bytes_per_token_for_layer_range(8,r.layer_start,r.layer_end)) for r in ranks]
    free=min(physical-r["weight"]-r["kv"] for r in audited)
    if free<0:raise ValueError(f"explicit KV pool exceeds H200 HBM by {-free} bytes")
    return StorageControlPlane(cfg,req,{"capacity":dict(rank_geometry=audited,physical_hbm_bytes=physical,remaining_after_weights_and_kv_min=free,activation_reserve="unbound",source_mode="explicit_debug_geometry")})

if __name__=="__main__":
    import importlib.metadata
    print("vLLM",importlib.metadata.version("vllm"),flush=True)
    plane=make(sys.argv[1],max_batched_tokens=64)
    print("capacity",plane.scheduler.orbitserve_capacity,flush=True)
    for rid,n,k in [("a",96,3),("b",16,4)]:
        plane.add_request(RequestSpec(0.,rid,n,k))
    i=0
    while plane.has_work():
        s=plane.plan_step(float(i))
        print("scheduled",[(r.request_id,r.phase,r.scheduled_tokens) for r in s.schedule.requests],flush=True)
        plane.complete_step(s,float(i)+.1)
        i+=1


