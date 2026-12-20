"""Native integration check: no FastSummary, one local TP group, mid-batch arrivals."""
import json
from pathlib import Path
from unittest.mock import patch

from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation


def replay():
    data = json.loads(Path("examples/native/two_cells.json").read_text())
    data.update(compute_mode="fast_mode", output_delivery="on_completion",
                horizon_ns=30 * 10**9, communication={"intra_mode":"surrogate"})
    data["cells"] = data["cells"][:1]
    data["physical"]["devices"].append(dict(id="gpu2", satellite="satA", kind="gpu"))
    data["physical"]["links"].append(dict(id="local2", source="gpu2", target="switch0", bandwidth_gbps=64))
    c = data["cells"][0]
    c["placements"].append(dict(rank=1, device="gpu2"))
    c.update(parallel=dict(tp=2), hardware_id="nvidia_h200", hardware="configs/hardware/nvidia_h200.yaml",
             model="configs/model/qwen3-4b.json", scheduler_adapter="vllm_0_30",
             max_batched_tokens=16, max_model_len=128, enable_chunked_prefill=True)
    for r, arrival, n in zip(data["requests"], [0, 100, 100], [48, 1, 8], strict=True):
        r.update(arrival_ns=arrival, output_tokens=n, cell=c["id"])
    with Simulation(SimulationConfig.model_validate(data)) as sim:
        cell = sim.cells[c["id"]]
        with patch.object(cell.batch_executor, "start_batch", side_effect=AssertionError("host batch")), \
             patch.object(sim.network.communication_policy, "submit", side_effect=AssertionError("host TP")):
            result = sim.run()
        assert result["status"] == "completed"
        assert result["measurement"]["timeline_granularity"] == "request"
        events = list(result["event_log"])
        assert len(events) == 15
        for r in data["requests"]:
            rows = [row for row in events if row["owner_id"] == r["id"]]
            assert [row["event"] for row in rows] == [
                "gateway:replay", "cell:arrival", "request:prefill", "request:decode_complete", "gateway:response"]
            assert all(a["time_s"] <= b["time_s"] for a, b in zip(rows, rows[1:]))
            assert sim.request_view(r["id"])["received_tokens"] == r["output_tokens"]
        state = result["requests"]
        assert state["r0"]["prefill_start_ns"] < state["r1"]["input_ready_ns"] < state["r1"]["prefill_start_ns"]
        assert state["r1"]["compute_complete_ns"] < state["r0"]["compute_complete_ns"]
        assert not result["batches"] and len(result["produced_outputs"]) == 3
        execution = result["measurement"]["request_execution"]
        assert execution["worker_calls"] < execution["batches"] // 2
        assert not {"plan_step", "complete_step", "complete_for_resume"}.intersection(cell.cell_worker.cell_messages)
        return dict(events=len(events), execution=execution, messages=dict(cell.cell_worker.cell_messages))


if __name__ == "__main__":
    report = replay()
    print(report)
    Path("native.json").write_text(json.dumps(report, indent=2))

