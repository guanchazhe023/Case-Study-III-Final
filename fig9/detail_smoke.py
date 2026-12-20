"""Compare native 0.30 Detail placements, including a mid-batch arrival."""
import json
import os
from pathlib import Path
from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation

def replay(placement, timeline="batch", mode="detail_mode"):
    data=json.loads(Path("examples/native/two_cells.json").read_text())
    data["cells"]=data["cells"][:1]
    data.update(compute_mode="detail_mode",compute_placement=placement,timeline_granularity=timeline,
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
    if mode == "fast_mode":
        data["compute_mode"] = mode
        del data["detail_prediction_method"]
    cfg=SimulationConfig.model_validate(data)
    with Simulation(cfg) as sim:
        cell=next(iter(sim.cells.values()))
        if placement=="cell":
            def reject(*args,**kwargs):
                raise AssertionError("unexpected host kernel computation")
            cell.execution.predict_plan=reject
            import astermind.engine.comm.event_runtime as event_runtime
            event_runtime.plan_communication=reject
        result=sim.run()
        assert result["status"]=="completed"
        assert result["measurement"]["compute_placement"][cell.cell_id]==placement
        if placement=="cell":
            assert cell.cell_worker.cell_compute_pid!=os.getpid()
        if timeline != "batch":
            assert result["measurement"]["timeline_granularity"]=="request"
            assert result["measurement"]["output_delivery"]=="by_batch"
            assert not result["batches"]
            assert result["provenance"]["requested_compute_mode"] == mode
            assert result["provenance"]["compute_mode"] == mode
            assert result["provenance"]["compute_modes"][cell.cell_id] == "midlayer"
            return result
        assert any(c["communication"] for b in result["batches"] for c in b["calls"])
        if placement=="cell":
            assert cell.cell_worker.cell_batches==len(result["batches"])
        print(placement,len(result["batches"]),sum(len(b["calls"]) for b in result["batches"]),flush=True)
        return {k: result[k] for k in ("requests","decisions","compute_completions","produced_outputs","transfers","batches","communication_events")}

reference=replay("engine")
actual=replay("cell")
for key in reference:
    assert reference[key]==actual[key],key
private=replay("cell", "auto")
compat=replay("cell", "auto", "fast_mode")
fast_counts = compat["measurement"]["request_execution"]
assert fast_counts["fast"] == fast_counts["fast_compact_plans"] == len(reference["batches"])
assert fast_counts["fast_grouped_calls"] > 0
assert "fast" not in private["measurement"]["request_execution"]
for run in (private, compat):
    assert run["measurement"]["request_execution"]["batches"] == len(reference["batches"])
for key in ("requests", "decisions", "compute_completions", "produced_outputs", "transfers"):
    assert compat[key] == private[key], key
for key in ("decisions","compute_completions","produced_outputs","transfers"):
    assert private[key]==reference[key],key
for rid, row in reference["requests"].items():
    # Request mode adds prefill and first generation timestamps.
    assert {k: private["requests"][rid][k] for k in row}==row,rid
print("Detail comparison passed")

