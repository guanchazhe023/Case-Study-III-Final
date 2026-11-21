"""Static metadata once, time-sharded position arrays and immutable link columns."""

import bisect
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

from astermind.common import atomic_output, write_json
from astermind.engine import NetworkSpec, NetworkState

SCHEMA = "orbitserve.snapshot_store.v1"


def write_store(network, root, regular_times, *, chunk_samples=32):
    root = Path(root)
    state = root / "state"
    hashes = {}
    network._snapshot_nodes(network.start_s)
    ids = [row["node_id"] for row in network._snapshot_catalog]
    times = network.environment_times
    shards = []
    for offset in range(0, len(times), chunk_samples):
        batch = times[offset : offset + chunk_samples]
        values = np.array(
            [[network.position(n, t) for n in ids] for t in batch], dtype="<f8"
        )
        name = f"positions/part-{offset // chunk_samples:06d}.npy"
        with atomic_output(state / name) as output:
            np.save(output, values, allow_pickle=False)
        hashes[str((state / name).resolve())] = output.sha256
        shards.append({"path": name, "offset": offset, "count": len(batch)})
    static = {
        "schema_version": SCHEMA,
        "trace_id": network.physical_attributes.metadata["trace_id"],
        "network": network.spec.to_dict(),
        "nodes": network._snapshot_catalog,
        "edges": network.edges,
        "pool_capacities": network.pool_capacities,
        "environment_times": times,
        "regular_times": regular_times,
        "position_shards": shards,
        "attribute_boundaries": network.attribute_boundaries,
    }
    timeline = {
        name: getattr(network, name)
        for name in ("frames", "link_frames", "events", "observed_faults")
    }
    if len(network.events)>600000 and not network.observed_faults and all(
        timeline[k] is network.physical_attributes.metadata[k] for k in ('frames','link_frames','events')
    ):
        static['timeline_matches_physical_state']=True
    for name, value in (("index.json", static), ("timeline.json", timeline)):
        path = state / name
        if name=='timeline.json' and len(timeline['events'])>600000:
            # Preserve the ordinary timeline JSON while bounding the encoder's temporary buffers.
            from astermind.common import atomic_output
            with atomic_output(path) as output:
                dump=lambda item: json.dumps(item,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
                output.write(b'{')
                for i,key in enumerate(sorted(value)):
                    if i:output.write(b',')
                    output.write(dump(key)+b':')
                    rows=value[key]
                    if key=='link_frames':
                        output.write(b'{')
                        for j,link in enumerate(sorted(rows)):
                            if j:output.write(b',')
                            output.write(dump(link)+b':'+dump(rows[link]))
                        output.write(b'}')
                    elif key=='events':
                        output.write(b'[')
                        for start in range(0,len(rows),4096):
                            if start:output.write(b',')
                            output.write(dump(rows[start:start+4096])[1:-1])
                        output.write(b']')
                    else:output.write(dump(rows))
                output.write(b'}\n')
            hashes[str(path.resolve())]=output.sha256
        else:hashes[str(path.resolve())] = write_json(path, value)
    return hashes


class SnapshotSource(NetworkState):
    """Each worker opens shared read-only arrays; no full trace/model is pickled."""

    def __init__(self, root, *, _share_static=False):
        self.root = Path(root)
        self._share_snapshot_metadata = _share_static
        self.manual_disabled_links = set()
        self.added_edge_ids = set()
        value = json.loads((self.root / "state/index.json").read_text(encoding="utf-8"))
        if value.get("schema_version") != SCHEMA:
            raise ValueError("unsupported snapshot store")
        self.physical_attributes = NetworkState.open_physical_attributes(
            self.root / "physical_state.sqlite"
        )
        if value["trace_id"] != self.physical_attributes.metadata["trace_id"]:
            raise ValueError("snapshot store trace mismatch")
        self.spec = NetworkSpec.from_value(value["network"])
        self.nodes = {n.node_id: n for n in self.spec.nodes}
        self._snapshot_catalog = value["nodes"]
        self.node_indices = {
            n["node_id"]: i for i, n in enumerate(self._snapshot_catalog)
        }
        self.edges = value["edges"]
        self.pool_capacities = value["pool_capacities"]
        self.environment_times = value["environment_times"]
        self.start_s, self.end_s = self.environment_times[0], self.environment_times[-1]
        self.regular_times = value["regular_times"]
        self.attribute_boundaries = value["attribute_boundaries"]
        self.position_shards = value["position_shards"]
        self.shard_offsets = [s["offset"] for s in self.position_shards]
        self._positions = OrderedDict()
        timeline_file=self.root / 'state/timeline.json'
        shared_timeline=value.get('timeline_matches_physical_state')
        if not shared_timeline and timeline_file.stat().st_size>1_000_000_000 and not self.spec.faults:
            # Pre-flag datasets: compare the exact snapshot bytes with the
            # allocation already loaded from SQLite before sharing it.
            import hashlib
            expected=hashlib.sha256()
            dump=lambda row:json.dumps(row,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
            meta=self.physical_attributes.metadata
            expected.update(b'{"events":[')
            for start in range(0,len(meta['events']),4096):
                if start:expected.update(b',')
                expected.update(dump(meta['events'][start:start+4096])[1:-1])
            expected.update(b'],"frames":'+dump(meta['frames'])+b',"link_frames":{')
            for i,link in enumerate(sorted(meta['link_frames'])):
                if i:expected.update(b',')
                expected.update(dump(link)+b':'+dump(meta['link_frames'][link]))
            expected.update(b'},"observed_faults":{}}\n')
            with timeline_file.open('rb') as stream:
                shared_timeline=hashlib.file_digest(stream,'sha256').digest()==expected.digest()
        if shared_timeline:
            timeline={k:self.physical_attributes.metadata[k] for k in ('frames','events','link_frames')}
            timeline['observed_faults']={}
        else:
            timeline = json.loads(
                (self.root / "state/timeline.json").read_text(encoding="utf-8")
            )
        for name, rows in timeline.items():
            setattr(self, name, rows)
        self.link_times = {
            key: [v["time_s"] for v in rows] for key, rows in self.link_frames.items()
        }
        self.frame_times = [v["time_s"] for v in self.frames]

    def __enter__(self):
        self.physical_attributes.open_read_session()
        return self

    def __exit__(self, *unused):
        self.close()

    def close(self):
        self.physical_attributes.close_read_session()
        self._positions.clear()

    def position(self, node_id, time_s):
        if not self.start_s <= time_s <= self.end_s:
            raise ValueError("position outside snapshot store")
        index = bisect.bisect_right(self.environment_times, time_s) - 1
        number = bisect.bisect_right(self.shard_offsets, index) - 1
        if number not in self._positions:
            shard = self.position_shards[number]
            relative = Path(shard["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("invalid snapshot position path")
            values = np.load(
                self.root / "state" / relative, mmap_mode="r", allow_pickle=False
            )
            if values.dtype != np.dtype("<f8") or values.shape != (
                shard["count"],
                len(self.nodes),
                3,
            ):
                raise ValueError("invalid snapshot position shape")
            self._positions[number] = values
            while len(self._positions) > 2:
                self._positions.popitem(last=False)
        self._positions.move_to_end(number)
        return tuple(
            self._positions[number][
                index - self.shard_offsets[number], self.node_indices[node_id]
            ].tolist()
        )
