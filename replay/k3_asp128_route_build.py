"""Build sampled physical route frames from the ASPLOS ShareChat deployment."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.spatial import cKDTree


RING, CROSS, ACCESS, GSL, PEER = range(5)
EARTH_AXES = np.array([6378.137, 6378.137, 6356.752314245])
FILES = (
    "scenario.json", "compute_physical.json", "compute_orbits.json", "radio_physical.json",
    "internet_physical.json", "internet_orbits.json",
)


def read_inputs(source):
    raw = {name: (source / name).read_bytes() for name in FILES}
    return {name: json.loads(value) for name, value in raw.items()}, {
        name: sha256(value).hexdigest() for name, value in raw.items()
    }


def propagate(inputs, start_s, stop_s, step_s, epoch):
    from astropy import units as u
    from astropy.coordinates import CartesianRepresentation, ITRS, TEME, get_sun
    from astropy.time import Time
    from astropy.utils import iers
    from sgp4.api import SatrecArray
    from astermind.builder.orbit.sgp4.elements import load_sgp4_element_bundle
    from astermind.builder.orbit.sgp4.frames import _PINNED_IERS_A_PATH, _PINNED_IERS_README_PATH
    from astermind.builder.orbit.sgp4.propagation import _initialize_satellite, _load_sgp4_api

    api = _load_sgp4_api()
    elements = [element for name in ("compute_orbits.json", "internet_orbits.json") if name in inputs
                for element in load_sgp4_element_bundle(inputs[name]).satellites]
    satellites = tuple(element.satellite_id for element in elements)
    model = SatrecArray([_initialize_satellite(api, element) for element in elements])
    iers_table = iers.IERS_A.open(str(_PINNED_IERS_A_PATH), readme=str(_PINNED_IERS_README_PATH))
    origin = Time(datetime.fromisoformat(epoch), scale="utc")

    def states():
        # Limit the vectorized transform's transient storage on the simulation host.
        with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("iers_degraded_accuracy", "error"), \
                iers.earth_orientation_table.set(iers_table), warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=iers.IERSStaleWarning)
            seconds = list(range(start_s, stop_s + 1, step_s))
            for begin in range(0, len(seconds), 12):
                block = seconds[begin:begin + 12]
                times = origin + np.asarray(block) * u.s
                errors, pos, _ = model.sgp4(times.utc.jd1.copy(), times.utc.jd2.copy())
                if np.any(errors):
                    sat, at = np.argwhere(errors)[0]
                    raise ValueError(f"SGP4 error {errors[sat, at]} for {satellites[sat]} at {block[at]}")
                teme = TEME(CartesianRepresentation(np.moveaxis(pos, 2, 0) * u.km), obstime=times[None, :])
                ecef = teme.transform_to(ITRS(obstime=times[None, :])).cartesian.xyz.to_value(u.km)
                suns = get_sun(times).transform_to(ITRS(obstime=times)).cartesian.xyz.to_value(u.km)
                for index, seconds_s in enumerate(block):
                    yield seconds_s, ecef[:, :, index].T.copy(), suns[:, index]
    return satellites, states()


def distances(positions, first, second):
    return np.linalg.norm(positions[first] - positions[second], axis=-1)


def isl_visibility(positions, first, second, max_range_km):
    a, b = positions[first] / EARTH_AXES, positions[second] / EARTH_AXES
    v = b - a
    along = np.clip(-np.einsum("ij,ij->i", a, v) / np.einsum("ij,ij->i", v, v), 0, 1)
    above = np.linalg.norm(a + v * along[:, None], axis=1) > 1
    return above & (distances(positions, first, second) <= max_range_km)


def gsl_visibility(positions, ground, satellites, min_elevation):
    vertical = positions[ground] / EARTH_AXES**2
    line = positions[satellites] - positions[ground]
    sin_el = np.einsum("ij,ij->i", line, vertical) / (
        np.linalg.norm(vertical, axis=1) * np.linalg.norm(line, axis=1)
    )
    return sin_el >= math.sin(math.radians(min_elevation))


def solar_margin(positions, sun):
    distance = np.linalg.norm(sun)
    direction = sun / distance
    anti_sun = -(positions @ direction)
    off_axis = np.linalg.norm(positions + anti_sun[:, None] * direction, axis=1)
    umbra = EARTH_AXES[0] - anti_sun * (695700.0 - EARTH_AXES[0]) / distance
    return np.where(anti_sun <= 0, np.linalg.norm(positions, axis=1) - EARTH_AXES[0], off_axis - umbra)


def sunlight_windows(satellites, times, scores):
    windows = {}
    for index, satellite in enumerate(satellites):
        values = scores[:, index]
        begin = times[0] if values[0] > 0 else None
        spans = []
        for change in np.flatnonzero((values[1:] > 0) != (values[:-1] > 0)):
            a, b = values[change:change + 2]
            t0, t1 = times[change:change + 2]
            boundary = float(t0 + (t1 - t0) * abs(a) / (abs(a) + abs(b)))
            if begin is None:
                begin = boundary
            else:
                if boundary > begin:
                    spans.append([begin, boundary])
                begin = None
        if begin is not None and begin < times[-1]:
            spans.append([begin, times[-1]])
        windows[satellite] = spans
    return windows


def frame_links(positions, layout, previous):
    # Endpoints are physical satellites. Port keys retain the one-link limits
    # of the underlying ring, cross, RF and compute-internet devices.
    fixed = layout["fixed"]
    first, second = layout["fixed_endpoints"]
    feasible = isl_visibility(positions, first, second, layout["max_isl_km"])
    fixed_ready = {fixed[i] for i in np.flatnonzero(feasible)}
    tree = cKDTree(positions[layout["relays"]])
    dynamic = set()
    for kind, sources, k, rate in layout["access"]:
        _, indices = tree.query(positions[sources], k=list(range(1, k + 1)))
        a = np.repeat(sources, k)
        b = layout["relays"][indices.reshape(-1)]
        old = [edge for edge in previous if edge[2] == kind]
        if old:
            a = np.concatenate((a, [row[0] for row in old]))
            b = np.concatenate((b, [row[1] for row in old]))
        if kind == GSL:
            valid = gsl_visibility(positions, a, b, layout["min_elevation_deg"])
            source_port, target_port = "rf", "rf"
        else:
            valid = isl_visibility(positions, a, b, layout["max_isl_km"])
            source_port, target_port = "internet", "cross"
        dynamic.update((int(x), int(y), kind, source_port, target_port, rate)
                       for x, y in zip(a[valid], b[valid], strict=True))

    occupied = set()
    active = set()

    def select(edge):
        a, b, _, source_port, target_port, _ = edge
        ends = (a, source_port), (b, target_port)
        if not occupied.intersection(ends):
            active.add(edge)
            occupied.update(ends)

    ready = fixed_ready | dynamic
    for edge in sorted(previous & ready):
        select(edge)
    remaining = sorted(ready - active)
    if remaining:
        a, b, *_ = zip(*remaining, strict=True)
        order = np.argsort(distances(positions, list(a), list(b)), kind="stable")
        for index in order:
            select(remaining[index])
    return active


def graph_layout(inputs, satellites):
    scenario = inputs["scenario.json"]
    compute = inputs["compute_physical.json"]
    relay = inputs["internet_physical.json"]
    gateways = tuple(sorted(scenario["ground_owners"]))
    nodes = satellites + gateways
    indices = {name: i for i, name in enumerate(nodes)}
    cells = {row["id"]: row["satellites"] for row in compute["cells"] if row["id"] != "ground"}
    if len(indices) != len(nodes) or len(cells) != 128 or any(len(v) != 2 for v in cells.values()):
        raise ValueError("expected a unique 128-cell dual-satellite deployment")
    devices = {d["id"]: d["satellite"] for source in (compute, relay, inputs["radio_physical.json"])
               for d in source["devices"]}
    ground_by_id = {row["id"]: row["ecef_position_km"] for row in compute["satellites"] if row["id"] in gateways}
    ground_positions = np.array([ground_by_id[name] for name in gateways])
    fixed = []
    for link in compute["links"] + relay["links"]:
        a, b = (devices[link[key]] for key in ("source", "target"))
        if a == b:
            continue
        prefix = link["id"].split(":", 1)[0]
        if prefix in {"ring", "cross"}:
            kind = RING if prefix == "ring" else CROSS
            ports = [link[key].rsplit("/", 1)[-1] for key in ("source", "target")]
        elif link["id"].endswith("-peer-link"):
            kind, ports = PEER, ["peer", "peer"]
        else:
            raise ValueError(f"unexpected external physical edge {link['id']}")
        fixed.append((indices[a], indices[b], kind, *ports, link["bandwidth_gbps"] * 1e9))
    relay_indices = np.array(sorted(indices[s["id"]] for s in relay["satellites"]), dtype=np.int32)
    access = []
    dropped = []
    for rule in scenario["access_rules"]:
        kind = {"compute-access": ACCESS, "ground-access": GSL}[rule["id"]]
        absent = set(rule["sources"]) - devices.keys()
        allowed_absent = {f"{name}-internet" for name in gateways} if kind == ACCESS else set()
        if absent - allowed_absent:
            raise ValueError(f"access rule has unknown terminals: {sorted(absent - allowed_absent)}")
        dropped.extend(sorted(absent))
        sources = np.array([indices[devices[d]] for d in rule["sources"] if d in devices], dtype=np.int32)
        if set(indices[devices[d]] for d in rule["targets"]) != set(relay_indices):
            raise ValueError("expected the access rules to target every declared relay")
        access.append((kind, sources, rule["nearest_candidates"], rule["bandwidth_gbps"] * 1e9))
    if sorted(cells) != sorted(row["id"] for row in scenario["cells"]):
        raise ValueError("scenario and physical Cell IDs differ")
    return dict(nodes=nodes, gateways=gateways, cells=cells, ground_positions=ground_positions, fixed=fixed,
                fixed_endpoints=np.asarray([(row[0], row[1]) for row in fixed], dtype=np.int32).T,
                relays=relay_indices, access=access, dropped=dropped,
                min_elevation_deg=scenario["orbit"]["min_ground_elevation_deg"],
                max_isl_km=scenario["orbit"]["max_isl_range_km"])


def build(source, target, start_s, end_s):
    started = perf_counter()
    inputs, digests = read_inputs(source)
    orbit = inputs["scenario.json"]["orbit"]
    step_s = orbit["sample_step_ns"] // 1_000_000_000
    if not 0 <= start_s < end_s or start_s % step_s or end_s % step_s:
        raise ValueError("route bundle must start and finish on sampled frame boundaries")
    epoch = orbit["simulation_epoch_utc"]
    satellites, states = propagate(inputs, start_s, end_s, step_s, epoch)
    layout = graph_layout(inputs, satellites)
    target.mkdir(parents=True)
    previous = set()
    times = []
    solar = []
    summary = []
    for time_s, positions, sun in states:
        positions = np.concatenate((positions, layout["ground_positions"]))
        previous = frame_links(positions, layout, previous)
        a, b, kind, _, _, rates = zip(*sorted(previous), strict=True)
        np.savez(target / f"{time_s:06d}.npz", positions=positions, first=np.array(a, dtype=np.int32),
                 second=np.array(b, dtype=np.int32), kind=np.array(kind, dtype=np.int8), rates=rates)
        times.append(time_s)
        solar.append(solar_margin(positions[:len(satellites)], sun))
        summary.append(dict(time_s=time_s, active=dict(Counter(kind))))
        if len(times) == 1 or len(times) % 12 == 0:
            print(json.dumps(summary[-1]), flush=True)
    sunlight = dict(schema="final-k3-asp128-sunlight-v1", epoch_utc=epoch, start_s=start_s, end_s=end_s,
                    sunlit_intervals=sunlight_windows(satellites, times, np.array(solar)))
    (target / "sunlight.json").write_text(json.dumps(sunlight, separators=(",", ":")), encoding="utf-8")
    manifest = dict(schema="final-k3-asp128-route-v1", epoch_utc=epoch, start_s=start_s, end_s=end_s,
                    step_s=step_s, nodes=layout["nodes"], gateways=layout["gateways"], cells=layout["cells"],
                    relay_indices=layout["relays"].tolist(), frames=summary, source_sha256=digests,
                    invalid_optical_gateway_refs=layout["dropped"], sunlight="sunlight.json",
                    routing_geometry="SGP4 TEME / Astropy ITRS; WGS84 line-of-sight; time-sampled link allocations",
                    allocation="keep existing eligible terminal bindings; choose nearest four access candidates and fill free ports in increasing physical distance",
                    max_isl_km=layout["max_isl_km"], min_elevation_deg=layout["min_elevation_deg"],
                    build_wall_s=perf_counter() - started)
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(dict(frames=len(times), start_s=start_s, end_s=end_s, wall_s=manifest["build_wall_s"])), flush=True)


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
