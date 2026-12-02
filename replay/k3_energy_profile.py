"""Bind ASPLOS power parameters to the network build's orbital illumination."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from k3_energy import EnergyLedger


PAPER_PROFILES = {"standard": (2_000.0, 6_000.0), "constrained": (500.0, 1_500.0)}


def change_points(intervals, start_s, end_s):
    changes = []
    edge = start_s
    if not intervals or intervals[0][0] > start_s:
        changes.append((start_s, False))
    for start, end in intervals:
        if not start_s <= start < end <= end_s or start < edge:
            raise ValueError(f"invalid sunlit interval {(start, end)} in [{start_s}, {end_s}]")
        # A sampled boundary can end the preceding interval exactly.
        if changes and changes[-1] == (start, False):
            changes.pop()
        else:
            changes.append((start, True))
        if end < end_s:
            changes.append((end, False))
        edge = end
    return changes


def materialize(args):
    scene_source = args.scenario.read_bytes()
    physics_source = args.compute_physical.read_bytes()
    sun_source = args.sunlight.read_bytes()
    scene, network, sunlight = (json.loads(raw) for raw in (scene_source, physics_source, sun_source))
    if (scene["orbit"]["simulation_epoch_utc"] != sunlight["epoch_utc"]
            or sunlight["schema"] != "final-k3-asp128-sunlight-v1"):
        raise ValueError("scene and illumination must share the simulation epoch and an illumination schema")
    cells = {row["id"]: row["satellites"] for row in network["cells"] if row["id"] != "ground"}
    if set(cells) != {row["id"] for row in scene["cells"]}:
        raise ValueError("energy Cell membership does not match deployment")
    start_s, end_s = sunlight["start_s"], sunlight["end_s"]
    battery_wh, solar_w = PAPER_PROFILES[args.paper_profile]
    satellites = {
        sat_id: dict(profile=args.paper_profile, sun_changes=change_points(
            sunlight["sunlit_intervals"][sat_id], start_s, end_s,
        ))
        for members in cells.values() for sat_id in members
    }
    profiles = {args.paper_profile: dict(
        battery_capacity_j=3600.0 * battery_wh,
        solar_array_w=solar_w,
        standby_w=args.standby_w,
        initial_soc=args.initial_soc,
        charge_efficiency=args.charge_efficiency,
        discharge_efficiency=args.discharge_efficiency,
        compute_j_per_flop=(700.0 - 70.0) / (989.0e12),
        link_j_per_byte=1e-6,
    )}
    return dict(
        schema="final-k3-energy-v1", epoch_utc=sunlight["epoch_utc"],
        start_s=start_s, end_s=end_s, cells=cells, satellites=satellites, profiles=profiles,
        k3_demand=dict(linear_flops_per_token=208e9, quadratic_flops_coefficient=1_474_560.0,
                       stage_flop_shares=[47/93, 46/93]),
        provenance=dict(
            paper="Space or Not ASPLOS submission, §4 battery equations, §5 runtime score and Fig. runtime-exp",
            scenario_sha256=sha256(scene_source).hexdigest(),
            compute_physical_sha256=sha256(physics_source).hexdigest(),
            sunlight_sha256=sha256(sun_source).hexdigest(),
            illuminated_generated_power="zero in umbra, full configured array output otherwise",
            related_coefficients="9.5 OrbitServe scripts/run_runtime_optimization_experiments.py, "
                "src/orbitserve/serving/model_profiles.py, src/orbitserve/architecture/hardware.py",
            approximations="H200 per-GPU peak-minus-standby / peak BF16 proxy; PP FLOP split uses "
                "layer counts; standby default extrapolates old 50 W platform + 20 W radio + 8x70 W "
                "H200 standby; battery initial SOC and efficiencies apply at illumination start; "
                "energy budgets are tracked on compute satellites",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--compute-physical", type=Path, required=True)
    parser.add_argument("--sunlight", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paper-profile", choices=PAPER_PROFILES, required=True)
    parser.add_argument("--initial-soc", type=float, default=.8)
    parser.add_argument("--standby-w", type=float, default=630.)
    parser.add_argument("--charge-efficiency", type=float, default=1.)
    parser.add_argument("--discharge-efficiency", type=float, default=1.)
    args = parser.parse_args()
    started = perf_counter()
    document = materialize(args)
    energy = EnergyLedger(document, coverage_start_s=document["start_s"], coverage_end_s=document["end_s"])
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, separators=(",", ":"))
    print(json.dumps(dict(cells=len(energy.cells), satellites=len(energy.batteries),
                          sunlight_transitions=sum(len(b.sun_changes) - 1 for b in energy.batteries.values()),
                          epoch_utc=energy.epoch_utc, wall_s=perf_counter()-started)))


if __name__ == "__main__":
    main()
