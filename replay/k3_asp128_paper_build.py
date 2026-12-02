"""Rebuild the submission's 128-node Walker inter-Cell topology for Final."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from k3_asp128_route_build import (CROSS, GSL, PEER, RING, distances, gsl_visibility, isl_visibility,
                                   propagate, solar_margin, sunlight_windows)


NPLANES, SLOTS, CELL_COUNT = 8, 16, 128
STEP_S = 60
ISL_RATE_BPS = 400e9
GSL_RATE_BPS = 1e9
PP_RATE_BPS = 1e12
MIN_ELEVATION = 25
ISL_REACQUISITION_S = 2.0
GSL_HANDOVER_S = 0.05


def load_sources(source):
    names = ("scenario.json", "compute_physical.json", "compute_orbits.json", "satellite_catalog.json", "trace_manifest.json")
    raw = {name: (source / name).read_bytes() for name in names}
    hashes = {name: sha256(value).hexdigest() for name, value in raw.items()}
    docs = {name: json.loads(value) for name, value in raw.items()}
    historical = docs["trace_manifest.json"]
    if (historical["sha256"]["satellite_catalog_sha256"] != hashes["satellite_catalog.json"] or
            historical["trace_id"] != docs["satellite_catalog.json"]["trace_id"] or
            not historical["valid_for_paper_main_results"]):
        raise ValueError("historical satellite catalog must match the original paper manifest")
    return docs, hashes


def build_layout(docs):
    catalog = docs["satellite_catalog.json"]["records"]
    if len(catalog) != CELL_COUNT:
        raise ValueError("expected one paper logical orbit for each of 128 Cells")
    archived_by_id = {row["satellite_id"]: row for row in catalog}
    deployment = docs["compute_physical.json"]
    staged = docs["compute_orbits.json"]
    staged_by_id = {row["satellite_id"]: row for row in staged["satellites"]}
    cells = {row["id"]: row["satellites"] for row in deployment["cells"] if row["id"] != "ground"}
    cell_ids = sorted(cells)
    members = []
    bindings = {}
    for i, cid in enumerate(cell_ids):
        original = archived_by_id[f"compute-node-{i:05d}"]
        stages = cells[cid]
        plane, slot = divmod(i, SLOTS)
        expected_anomaly = (360.0 * slot / SLOTS + 360.0 * plane / CELL_COUNT) % 360.0
        if (float(original["raan_deg"]), float(original["mean_anomaly_deg"])) != (45.0 * plane, expected_anomaly):
            raise ValueError("unexpected historical Walker indexing")
        first, second = staged_by_id[stages[0]], staged_by_id[stages[1]]
        phase = (second["mean_anomaly_deg"] - first["mean_anomaly_deg"]) % 360.0
        if not 0.03 < phase < 0.05:
            raise ValueError("staged pair does not have the declared along-track offset")
        members.append(dict(original, satellite_id=stages[0]))
        members.append(dict(original, satellite_id=stages[1], satnum=second["satnum"],
                            mean_anomaly_deg=(original["mean_anomaly_deg"] + phase) % 360.0))
        bindings[original["satellite_id"]] = stages[0]
    params = dict(staged, satellites=members,
                  provenance=dict(source_kind="synthetic_sgp4_mean_elements", observationally_fitted=False,
                                  source_name="paper Walker centers plus declared stage-1 offset",
                                  source_version=docs["trace_manifest.json"]["trace_id"]))
    grounds = {row["id"]: row["ecef_position_km"] for row in deployment["satellites"]
               if "ecef_position_km" in row}
    if len(grounds) != 35:
        raise ValueError("expected 35 original ShareChat gateways")
    return params, cells, bindings, grounds


def candidates(planes):
    ring_a = planes.ravel()
    ring_b = np.roll(planes, -1, axis=1).ravel()
    cross = []
    for plane in range(NPLANES):
        first, second = planes[plane], planes[(plane + 1) % NPLANES]
        cross.append((np.repeat(first, SLOTS), np.tile(second, SLOTS)))
    return (ring_a, ring_b), cross


def select_frame(positions, ring, cross, gateways, centers, peers):
    edges = set()
    visible = isl_visibility(positions, *ring, max_range_km=np.inf)
    edges.update((min(int(a), int(b)), max(int(a), int(b)), RING, ISL_RATE_BPS)
                 for a, b in zip(ring[0][visible], ring[1][visible], strict=True))
    for first, second in cross:
        allowed = isl_visibility(positions, first, second, max_range_km=np.inf)
        a, b = first[allowed], second[allowed]
        low, high = np.minimum(a, b), np.maximum(a, b)
        order = np.lexsort((high, low, distances(positions, a, b)))
        used = set()
        for i in order:
            first_id, second_id = int(low[i]), int(high[i])
            if first_id in used or second_id in used:
                continue
            edges.add((first_id, second_id, CROSS, ISL_RATE_BPS))
            used.update((first_id, second_id))

    first = np.repeat(gateways, len(centers))
    second = np.tile(centers, len(gateways))
    visible = gsl_visibility(positions, first, second, MIN_ELEVATION)
    edges.update((int(a), int(b), GSL, GSL_RATE_BPS)
                 for a, b in zip(first[visible], second[visible], strict=True))
    visible = isl_visibility(positions, centers, peers, max_range_km=np.inf)
    if not np.all(visible):
        raise ValueError("a formation peer link is occulted in the paper scenario reconstruction")
    edges.update((int(a), int(b), PEER, PP_RATE_BPS) for a, b in zip(centers, peers, strict=True))
    return edges


def build(source, output, start_s, end_s):
    started = perf_counter()
    if not 0 <= start_s < end_s or start_s % STEP_S or end_s % STEP_S:
        raise ValueError("offline bounds must be 60-second frame boundaries")
    docs, hashes = load_sources(source)
    members, cells, bindings, grounds = build_layout(docs)
    epoch = docs["trace_manifest.json"]["time"]["epoch"]
    satellites, states = propagate({"compute_orbits.json": members}, max(0, start_s - STEP_S), end_s, STEP_S, epoch)
    gateway_ids = tuple(sorted(grounds))
    nodes = satellites + gateway_ids
    by_id = {name: i for i, name in enumerate(nodes)}
    centers = np.array([by_id[stages[0]] for stages in cells.values()])
    peers = np.array([by_id[stages[1]] for stages in cells.values()])
    gateways = np.array([by_id[identifier] for identifier in gateway_ids])
    fixed_ground = np.array([grounds[name] for name in gateway_ids])
    ring, cross = candidates(centers.reshape((NPLANES, SLOTS)))
    output.mkdir(parents=True)
    records, solar, times = [], [], []
    previous = None
    for absolute, positions, sun in states:
        positions = np.concatenate((positions, fixed_ground))
        edges = select_frame(positions, ring, cross, gateways, centers, peers)
        if absolute >= start_s:
            ordered = sorted(edges)
            first, second, kinds, rates = zip(*ordered, strict=True)
            ready = np.array([absolute if previous is None or edge in previous or edge[2] == PEER
                              else absolute + (GSL_HANDOVER_S if edge[2] == GSL else ISL_REACQUISITION_S)
                              for edge in ordered])
            np.savez(output / f"{absolute:06d}.npz", positions=positions, first=np.array(first, dtype=np.int32),
                     second=np.array(second, dtype=np.int32), kind=np.array(kinds, dtype=np.int8), rates=rates,
                     ready_s=ready)
            times.append(absolute)
            solar.append(solar_margin(positions[:len(satellites)], sun))
            records.append(dict(time_s=absolute, active=dict(Counter(kinds))))
        previous = edges

    sunlight = dict(schema="final-k3-asp128-sunlight-v1", epoch_utc=epoch, start_s=start_s, end_s=end_s,
                    sunlit_intervals=sunlight_windows(satellites, times, np.asarray(solar)))
    (output / "sunlight.json").write_text(json.dumps(sunlight, separators=(",", ":")), encoding="utf-8")
    (output / "compute_orbits.json").write_text(json.dumps(members, separators=(",", ":")), encoding="utf-8")
    scenario = docs["scenario.json"]
    scenario["orbit"].update(simulation_epoch_utc=epoch, element_files=["compute_orbits.json"])
    scenario["physical_files"] = [str((source / "compute_physical.json").resolve())]
    (output / "energy-scenario.json").write_text(json.dumps(scenario, separators=(",", ":")), encoding="utf-8")
    manifest = dict(schema="final-k3-asp128-route-v1", topology="paper-walker-8x16",
                    epoch_utc=epoch, start_s=start_s, end_s=end_s, step_s=STEP_S,
                    phase_offsets_s=[0.0, GSL_HANDOVER_S, ISL_REACQUISITION_S], nodes=nodes, gateways=gateway_ids,
                    cells=cells, relay_indices=centers.tolist(), frames=records, source_sha256=hashes,
                    archived_logical_node_map=bindings, archived_trace_id=docs["trace_manifest.json"]["trace_id"],
                    sunlight="sunlight.json", min_elevation_deg=MIN_ELEVATION, max_isl_km=None,
                    routing_geometry="paper Walker logical centers from original catalog; 5 km second member offset",
                    allocation="two in-plane ring edges and nearest disjoint matching at each adjacent-plane boundary",
                    transmission="logical inter-Cell route carried by PP stage-0 satellite; stage-1 reaches the gateway through its 1 Tbps peer link",
                    build_wall_s=perf_counter() - started)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(dict(topology=manifest["topology"], frames=len(times), wall_s=manifest["build_wall_s"],
                          sample_at_start=records[0], sample_at_end=records[-1])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    args = parser.parse_args()
    build(args.source, args.output, args.start, args.end)


if __name__ == "__main__":
    main()
