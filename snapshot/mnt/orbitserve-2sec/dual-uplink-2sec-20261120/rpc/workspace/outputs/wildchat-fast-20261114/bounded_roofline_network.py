"""Local bounded window of the existing offline state; original Network transfer."""
import json,zlib,bisect
from pathlib import Path
from collections import OrderedDict
from functools import lru_cache
from threading import RLock
from astermind.engine.state.physical_dataset import PhysicalAttributes
from astermind.builder.physical.snapshot_store import SnapshotSource

class LinkTimes(dict):
    def __init__(self,db):super().__init__();self.db=db
    def get(self,key,default=()):
        if key not in self:self[key]=[r[0] for r in self.db.execute('SELECT time FROM attributes WHERE link=? ORDER BY time',(key,))]
        return self[key]

def load(root, start_s, horizon_s):
    if not 0 <= start_s < horizon_s:
        raise ValueError('Invalid absolute Network window')

    def project(history):
        times = [float(row['time_s']) for row in history]
        start = max(0, bisect.bisect_right(times, start_s) - 1)
        end = bisect.bisect_right(times, horizon_s)
        return history[start:end]

    def bounded(self,path,**unused):
        self.path=Path(path).resolve();self._read_connection=self.connect(immutable=True)
        db=self._read_connection
        meta=json.loads(db.execute('SELECT value FROM metadata').fetchone()[0])
        for field in meta.pop('chunked_fields',[]):
            if field=='events':meta[field]=[];continue
            data={}
            for packed, in db.execute('SELECT value FROM metadata_parts WHERE field=? ORDER BY sequence',(field,)):
                for link,history in json.loads(zlib.decompress(packed)):
                    kept=project(history)
                    if kept:data[link]=kept
            meta[field]=data
        from astermind.engine.state.physical_dataset import SCHEMA, LEGACY_SCHEMA
        if meta.get("schema_version") not in {SCHEMA,LEGACY_SCHEMA}:raise ValueError("Unsupported physical state schema")
        meta['frames']=project(meta['frames'])
        self.metadata=meta;self.block_times=LinkTimes(db);self._packed=None
        self._blocks=OrderedDict();self._cache_lock=RLock()
        self.decoded_bytes=self.peak_decoded_bytes=0;self.read_decode_s=0.;self.block_loads=0
        self._cached_at=lru_cache(maxsize=4096)(self._at)
        from copy import deepcopy
        self.at=lambda link,t:deepcopy(self._cached_at(link,t))
    value=json.loads((Path(root)/"state/index.json").read_text())
    from astermind.builder.physical.snapshot_store import SCHEMA as SNAPSHOT_SCHEMA
    if value.get("schema_version")!=SNAPSHOT_SCHEMA:raise ValueError("Snapshot schema mismatch")
    if value["environment_times"][0]>start_s or value["environment_times"][-1]<horizon_s:raise ValueError("Snapshot does not cover projected window")
    import os
    timeline_path=Path(root)/"state/timeline.json"
    if os.environ.get("ASTER_ALLOW_MISSING_TIMELINE")!="1" and timeline_path.exists():
        with timeline_path.open("rb") as fp:
            fp.seek(-150,2);tail=fp.read().rstrip()
        if not tail.endswith(b'"observed_faults":{}}'):raise ValueError("Cannot establish fault-free offline timeline")
    elif os.environ.get("ASTER_ALLOW_MISSING_TIMELINE")!="1":raise ValueError("Missing original timeline; explicit physical-only mode required")
    net=SnapshotSource.__new__(SnapshotSource)
    net.root=Path(root);net._share_snapshot_metadata=False
    net.manual_disabled_links=set();net.added_edge_ids=set()
    attrs=PhysicalAttributes.__new__(PhysicalAttributes);bounded(attrs,Path(root)/"physical_state.sqlite")
    net.physical_attributes=attrs
    if value["trace_id"]!=attrs.metadata["trace_id"]:raise ValueError("Trace mismatch")
    from astermind.engine import NetworkSpec
    net.spec=NetworkSpec.from_value(value["network"]);net.nodes={n.node_id:n for n in net.spec.nodes}
    net._snapshot_catalog=value["nodes"];net.node_indices={n["node_id"]:i for i,n in enumerate(value["nodes"])}
    net.edges=value["edges"];net.pool_capacities=value["pool_capacities"]
    net.environment_times=value["environment_times"];net.start_s=float(value['environment_times'][0]);net.end_s=float(horizon_s)
    net.regular_times=value["regular_times"];net.attribute_boundaries=value["attribute_boundaries"]
    net.position_shards=value["position_shards"];net.shard_offsets=[x["offset"] for x in net.position_shards];net._positions=OrderedDict()
    for key in ("frames","events","link_frames"):setattr(net,key,attrs.metadata[key])
    net.link_times={k:[v["time_s"] for v in rows] for k,rows in net.link_frames.items()};net.frame_times=[v["time_s"] for v in net.frames]
    if net.spec.faults or getattr(net,"observed_faults",{}):raise ValueError("Single-request projection requires no fault events")
    net.calendars={};net.shared_load={};net.shared_pool_load={};net.active_faults={};net.observed_faults={};net.fault_boundaries=set();net.revision=0
    net.candidate_edge_ids={e['link_id'] for e in net.edges};net.edge_by_id={e['link_id']:e for e in net.edges}
    raw=net.transfer
    def guarded(source,target,t,payload,*args,**kwargs):
        if not start_s<=t<horizon_s:raise ValueError('Transfer outside projected Network window')
        end,hops=raw(source,target,t,payload,*args,**kwargs)
        if end>horizon_s:raise ValueError('Transfer exceeds exact projected horizon')
        return end,hops
    net.transfer=guarded
    return net

