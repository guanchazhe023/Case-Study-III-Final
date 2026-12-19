"""Compare native 0.30 Detail placements, including a mid-batch arrival."""
import json
import os
from pathlib import Path
from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation

def replay(placement):
    data=json.loads(Path("examples/native/two_cells.json").read_text())
    data["cells"]=data["cells"][:1]
    data.update(compute_mode="detail_mode",compute_placement=placement,
                detail_prediction_method="midlayer",horizon_ns=30*10**9)
    data["physical"]["devices"].append(dict(id="gpu2", satellite="satA", kind="gpu"))
    data["physical"]["links"].append(dict(id="local2",source="gpu2",target="switch0",bandwidth_gbps=64))
    data["cells"][0]["placements"].append(dict(rank=1,device="gpu2"))
    data["cells"][0]["parallel"] = dict(tp=2)
    data["cells"][0].update(hardware_id="nvidia_h200",hardware="configs/hardware/nvidia_h200.yaml",
        model="configs/model/qwen3-4b.json",scheduler_adapter="vllm_0_30",
        max_batched_tokens=128,max_model_len=128,enable_chunked_prefill=True)
    data["requests"]=data["requests"][:2]
    data["requests"][1]["arrival_ns"]=100
    cfg=SimulationConfig.model_validate(data)
    with Simulation(cfg) as sim:
        cell=next(iter(sim.cells.values()))
        if placement=="cell":
            def reject(*args,**kwargs):
                raise AssertionError("unexpected host kernel computation")
            cell.execution.predict_local_plan=reject
            import astermind.engine.comm.event_runtime as event_runtime
            event_runtime.plan_communication=reject
        result=sim.run()
        assert result["status"]=="completed" and result["batches"]
        assert any(c["communication"] for b in result["batches"] for c in b["calls"])
        assert result["measurement"]["compute_placement"][cell.cell_id]==placement
        if placement=="cell":
            assert cell.cell_worker.cell_compute_pid!=os.getpid()
            assert cell.cell_worker.cell_batches==len(result["batches"])
        print(placement,len(result["batches"]),sum(len(b["calls"]) for b in result["batches"]),flush=True)
        return {k: result[k] for k in ("requests","decisions","compute_completions","transfers","batches","communication_events")}

reference=replay("engine")
actual=replay("cell")
for key in reference:
    assert reference[key]==actual[key],key
print("Detail comparison passed")

