"""Provision Final's fixed two-satellite K3 Cell and its estimator."""

from collections import OrderedDict
from dataclasses import replace
import json
import os
from pathlib import Path



ROOT = Path(__file__).resolve().parent.parent
FINAL_SCENE = (
    ROOT / "snapshot/root/astermind-roofline70-20261114/outputs"
    / "astermind-v1-compute-repair-20261113/uc3-ring-profile-glm-5.2/scenario-auto.json"
)


def final_cell(pp_link=None):
    from astermind.builder.config import SimulationConfig
    from astermind.engine.compute.placement import RankPlacement

    original = json.loads(FINAL_SCENE.read_text(encoding="utf-8-sig"))
    satellites = {"sat0", "sat1"}
    physical = original["physical"]
    physical["satellites"] = [s for s in physical["satellites"] if s["id"] in satellites]
    physical["cells"] = physical["cells"][:1]
    physical["cells"][0]["satellites"] = ["sat0", "sat1"]
    physical["devices"] = [d for d in physical["devices"] if d["satellite"] in satellites]
    devices = {d["id"]: d["satellite"] for d in physical["devices"]}
    physical["links"] = [
        row for row in physical["links"] if {row["source"], row["target"]} <= devices.keys()
    ]
    if pp_link is not None:
        inter_satellite, = (row for row in physical["links"]
                            if devices[row["source"]] != devices[row["target"]])
        bandwidth_gbps, distance_km = pp_link
        inter_satellite.update(bandwidth_gbps=bandwidth_gbps, distance_km=distance_km,
                               latency_ns=round(distance_km / 299792.458 * 1e9))
    cell = original["cells"][0]
    cell.update(
        model="configs/model/kimi-k3.json",
        parallel=dict(tp=8, pp=2, dp=1, ep=1, sp=1),
        placements=cell["placements"][:16],
        output_device="g8",
        external_terminals=["t0", "t1"],
        max_requests=64,
        max_model_len=147456,
    )
    original.update(
        compute_mode="midlayer",
        ground_owners=[],
        satellite_roles={sat: "compute" for sat in satellites},
        requests=[],
    )
    placements = tuple(
        RankPlacement(cell["id"], row.get("pool", "main"), row["rank"],
                      devices[row["device"]], row["device"])
        for row in cell["placements"]
    )
    return SimulationConfig.model_validate(original), placements


def fast_cell(upstream, reuse, cell_id=None, timeline=None, quote_registry=None, *, pp_link=None):
    from astermind.engine.compute.runtime import MidlayerCellConfig
    from astermind.engine.network_host import DeviceCommunicationRuntime, DeviceRuntimeHost
    from k3_fast import FinalK3Executor

    config = MidlayerCellConfig(
        upstream, model_file="configs/model/kimi-k3.json",
        hardware_file="configs/hardware/nvidia_h200.yaml", hardware_id="nvidia_h200",
        tensor_parallel_size=8, pipeline_parallel_size=2, data_parallel_size=1,
        sequence_parallel_size=1, scheduler_adapter="vllm_0_30", expert_routing_seed=42,
        compute_mode="fast_mode", execution_mode="accelerated", max_model_len=147456,
        max_batched_tokens=16384, max_requests=64, kv_block_size_tokens=147456,
        fast_link_contention=False, enable_prefix_caching=True, enable_chunked_prefill=True,
    )
    scenario, placements = final_cell(pp_link)
    scenario = scenario.model_copy(update={"compute_mode": "fast_mode"})
    if cell_id is not None:
        placements = tuple(replace(item, cell_id=cell_id) for item in placements)
    topology = scenario.topology()
    host = DeviceRuntimeHost(topology, scenario)
    if timeline is not None:
        host.timeline = timeline
    network = DeviceCommunicationRuntime(host, topology)
    shared = decode_quotes = None
    if reuse and quote_registry is not None and not network.communication_policy.policy.cell_policies:
        signature = scenario.model_dump_json(), tuple(p.gpu_device_id for p in placements)
        shared = quote_registry.setdefault(signature, OrderedDict())
        if os.environ.get("ORBITServe_K3_SHARED_DECODE_QUOTES") == "1":
            decode_key = "decode", config.root.resolve(), signature
            decode_quotes = quote_registry.setdefault(decode_key, OrderedDict())
    executor = FinalK3Executor(
        placements[0].cell_id, host.timeline, network.communication_policy, placements, reuse=reuse, shared_quotes=shared,
        decode_quotes=decode_quotes,
    )
    return config, host, network, executor
