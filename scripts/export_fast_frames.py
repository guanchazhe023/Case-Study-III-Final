"""Optional parallel Fast orbital and device frame export. Use a fresh output path.

Each process opens its own read-only copy of the physical source. The index
becomes visible only after the full set of disjoint frame ranges has been verified.
Run with PYTHONPATH set to the matching AsterMind checkout.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse
import gzip
import json
import multiprocessing
import os


def shard(count, worker, workers):
    # Adjacent times tend to use the same decoded physical blocks.
    return range(count * worker // workers, count * (worker + 1) // workers)


def initialize_reader(mib):
    # Runs only inside spawned exporter processes. A normal simulation
    # and its Detailed reader keep their original cache budgets.
    from astermind.engine.state import physical_dataset
    physical_dataset.DECODED_READ_CACHE_BYTES = mib * 1024**2


def orbital_shard(net, folder, worker, workers, horizon):
    from astermind.engine.comm.legacy_orbital_routes import OrbitalRouteCache, physical_route_rows

    if horizon <= 0 or horizon > net.end_s:
        raise ValueError("scenario horizon is outside the supplied offline interval")
    ordered = [float(t) for t in OrbitalRouteCache(net, None).frames if t < horizon]
    started = perf_counter()
    rows = []
    for i in shard(len(ordered), worker, workers):
        t = ordered[i]
        hour = folder / f"h{int(t // 3600):02d}"
        hour.mkdir(exist_ok=True)
        data = dict(physical_route_rows(net, t))
        with gzip.open(hour / f"{t}.gz", "xb", compresslevel=1) as stream:
            stream.write(json.dumps(data, separators=(",", ":"), allow_nan=False).encode())
        rows.append([t, ordered[i + 1] if i + 1 < len(ordered) else horizon])
    return horizon, rows, len(ordered), perf_counter() - started, net.physical_attributes.block_loads


def write_shard(scenario, folder, worker, workers, kind):
    from astermind.builder.config import SimulationConfig
    from astermind.builder.physical.loading import load_physics
    from astermind.engine.clock import Time
    from astermind.engine.network_host import DeviceRuntimeHost
    from astermind.engine.state.route_cache import PathRouteCache
    from astermind.engine.state.prepared_route_frames import deployment_key
    raw = json.loads(scenario.read_bytes())
    raw["fast_device_route_frames"] = None
    config = SimulationConfig.model_validate(raw)
    if not config.physical_dataset or not config.horizon_ns:
        raise ValueError("expected an offline dataset with a simulation horizon")
    if config.compute_mode != "fast_mode" or (kind == "device" and not config.fast_orbital_route_frames):
        raise ValueError("expected a Fast scenario using indexed orbital frames")
    physical, lifetime = load_physics(config)
    host = None
    try:
        if physical.spec.faults:
            raise ValueError("dynamic faults require live device routing")
        if kind == "orbital":
            return orbital_shard(physical, folder, worker, workers, config.horizon_ns / 1e9)
        host = DeviceRuntimeHost(config.topology(), config, physical)
        net = host.net
        # The exporter always materializes the complete graph.
        net.fast_device_index = None
        times = set(net.environment_times)
        times.update(t for rows in net.link_times.values() for t in rows)
        times.update(t for rows in getattr(net, "attribute_boundaries", {}).values() for t in rows)
        ordered = sorted(set(Time(x).ticks for x in times if net.start_s <= x < net.end_s))
        ordered.append(Time(net.end_s).ticks)
        key = deployment_key(net)
        cache = PathRouteCache()
        rows = []
        start_wall = perf_counter()
        for i in shard(len(ordered) - 1, worker, workers):
            t, end = ordered[i:i+2]
            tick = Time.from_ticks(t)
            net.physical.use_link_state_window(tick)
            cache.synchronize(net, tick)
            if Time(min(cache.deadline, net.end_s)).ticks != end:
                raise RuntimeError("incomplete projection interval")
            data = dict(
                edges=[(edge.link_id, edge.source, edge.target, edge.distance_km)
                       for neighbors in cache.adjacency.values() for edge in neighbors],
                states=[(name, row["state"], row["propagation_delay_s"])
                        for name, row in cache.link_states.items()],
                directions=[(*identity, row) for identity, row in cache.directional_attributes.items()])
            target = folder / f"{t}.json.gz"
            with gzip.open(target, "xb", compresslevel=1) as stream:
                stream.write(json.dumps(data, separators=(",", ":"), allow_nan=False).encode())
            rows.append([t, end])
        return key, rows, len(ordered) - 1, perf_counter() - start_wall, physical.physical_attributes.block_loads
    finally:
        if host is not None:
            host.close()
        physical.close()
        if lifetime:
            lifetime.cleanup()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenario", type=Path)
    p.add_argument("folder", type=Path)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    p.add_argument("--workers", type=int, default=min(cpus, 4))
    p.add_argument("--worker-cache-mib", type=int, default=768,
                   help="decoded physical block budget per worker, not a process memory limit")
    p.add_argument("--kind", choices=("orbital", "device"), default="device")
    a = p.parse_args()
    if a.worker_cache_mib <= 0:
        p.error("worker cache must be positive")
    if not 1 <= a.workers <= cpus:
        p.error("workers must fit the assigned CPU set")
    a.folder.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize_reader, initargs=(a.worker_cache_mib,)) as executor:
        futures = [executor.submit(write_shard, a.scenario, a.folder, i, a.workers, a.kind) for i in range(a.workers)]
        receipts = [f.result() for f in futures]
    identity, = {r[0] for r in receipts}
    n, = {r[2] for r in receipts}
    frames = sorted(row for _,chunk,_,_,_ in receipts for row in chunk)
    if (len(frames) != n or not frames or frames[0][0] != 0
            or any(t >= end for t, end in frames)
            or any(left[1] != right[0] for left, right in zip(frames, frames[1:]))):
        raise RuntimeError("incomplete or inconsistent frame ranges")
    temp = a.folder / "index.pending"
    if a.kind == "orbital":
        index = dict(times=[r[0] for r in frames], end=identity)
        name = "index-24h.json"
    else:
        index = dict(format=1, deployment=identity, frames=frames)
        name = "index.json"
    temp.write_text(json.dumps(index))
    temp.replace(a.folder / name)
    print(json.dumps(dict(kind=a.kind, workers=a.workers, frames=n, total_s=perf_counter() - started,
                          cache_mib=a.worker_cache_mib, block_loads=sum(r[4] for r in receipts))))


if __name__ == "__main__":
    main()
