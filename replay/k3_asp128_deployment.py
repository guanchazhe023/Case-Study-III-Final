"""Bind Final's K3 Cell template to the declared ASPLOS deployment."""

import json
from math import isfinite


def load_deployment(scenario_path, physical_path, pp_distance_km):
    scenario = json.loads(scenario_path.read_text(encoding="utf-8-sig"))
    physical = json.loads(physical_path.read_text(encoding="utf-8-sig"))
    deployments = {row["id"]: row for row in scenario["cells"]}
    members = {row["id"]: tuple(row["satellites"]) for row in physical["cells"] if row["id"] != "ground"}
    if len(deployments) != 128 or len(scenario["cells"]) != 128 or deployments.keys() != members.keys():
        raise ValueError("expected the declared 128-Cell ASPLOS deployment")
    if not isfinite(pp_distance_km) or pp_distance_km <= 0:
        raise ValueError("a positive nominal PP separation is required")

    by_device = {row["id"]: row["satellite"] for row in physical["devices"]}
    rates = {frozenset((by_device[row["source"]], by_device[row["target"]])): row["bandwidth_gbps"]
             for row in physical["links"] if by_device[row["source"]] != by_device[row["target"]]}
    fields = ("max_model_len", "max_batched_tokens", "max_requests")
    settings = set()
    pp_links = {}
    for cell_id, cell in deployments.items():
        sats = members[cell_id]
        placements = {row["rank"]: row["device"] for row in cell["placements"]}
        if (len(sats) != 2 or cell["model"] != "configs/model/kimi-k3.json"
                or cell["hardware_id"] != "nvidia_h200" or cell["parallel"] != {"tp": 8, "pp": 2}
                or set(placements) != set(range(16)) or len(set(placements.values())) != 16
                or any(by_device[device] != sats[rank // 8] for rank, device in placements.items())):
            raise ValueError(f"K3 TP8 × PP2 placement mismatch in {cell_id}")
        settings.add(tuple(cell[k] for k in fields))
        pp_links[cell_id] = rates[frozenset(sats)], pp_distance_km
    if len(settings) != 1:
        raise ValueError("the shared K3 worker requires equal Scheduler geometry")
    options = dict(zip(fields, settings.pop(), strict=True))
    # Request automatic native KDA/MLA allocation, rather than the scenario's legacy placeholder.
    options["kv_block_size_tokens"] = options["max_model_len"]
    return members, options, pp_links
