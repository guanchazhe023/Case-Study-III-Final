"""Disk-backed canonical ephemeris rows; no change to values or JSON identity."""
from collections.abc import Sequence
from collections import OrderedDict
from pathlib import Path
import bisect
import json
import hashlib
import tempfile
import numpy as np

from .ephemeris_columns import DTYPE, VECTORS, CONSTANTS


class DiskRows(Sequence):
    def __init__(self, root, payload):
        self.root = str(Path(root).resolve())
        self.payload = payload
        self.identifiers = payload['satellite_ids']
        self.constants = payload['constants']
        self.starts = []
        count = 0
        for shard in payload['shards']:
            self.starts.append(count)
            count += shard['rows']
        if count != payload['record_count']:
            raise ValueError('incomplete disk ephemeris')
        self._cache = OrderedDict()

    def __len__(self): return self.payload['record_count']

    def __eq__(self, other):
        if self is other: return True
        if not isinstance(other, Sequence): return NotImplemented
        return len(self)==len(other) and all(a==b for a,b in zip(self,other))

    def _array(self, shard):
        if shard not in self._cache:
            self._cache[shard] = np.load(Path(self.root)/self.payload['shards'][shard]['path'], mmap_mode='r', allow_pickle=False)
            while len(self._cache)>4: self._cache.popitem(last=False)
        self._cache.move_to_end(shard)
        return self._cache[shard]

    def value(self, index):
        if index < 0: index += len(self)
        if not 0 <= index < len(self): raise IndexError(index)
        part = bisect.bisect_right(self.starts,index)-1
        return self._array(part)[index-self.starts[part]]

    def numeric_slice(self,start,stop):
        result=np.empty(stop-start,dtype=DTYPE)
        cursor=start
        while cursor<stop:
            part=bisect.bisect_right(self.starts,cursor)-1
            values=self._array(part);offset=cursor-self.starts[part]
            count=min(stop-cursor,len(values)-offset)
            result[cursor-start:cursor-start+count]=values[offset:offset+count]
            cursor+=count
        return result

    def __getitem__(self,index):
        if isinstance(index,slice): return [self[i] for i in range(*index.indices(len(self)))]
        v=self.value(index)
        return {'time_s':float(v['time_s']), 'satellite_id':self.identifiers[int(v['satellite_index'])],
                **{k:v[k].tolist() for k in VECTORS}, **self.constants}

    def __getstate__(self):
        return {k:v for k,v in self.__dict__.items() if k!='_cache'}

    def __setstate__(self,state):
        self.__dict__.update(state);self._cache=OrderedDict()

    def check_domain(self, identifiers, time):
        if set(self.identifiers)!=set(identifiers): raise ValueError('ephemeris satellite IDs mismatch')
        if not len(self) or self[0]['time_s']<time['start_s'] or self[-1]['time_s']>time['end_s']:
            raise ValueError('ephemeris time outside horizon')

    def satellite_rows(self, identifier):
        index=self.identifiers.index(identifier)
        for part,start in enumerate(self.starts):
            values=self._array(part)
            for local in np.flatnonzero(values['satellite_index']==index):
                yield self[int(start+local)]

    def regular_samples(self):
        n=len(self.identifiers)
        if len(self)%n: raise ValueError('ephemeris is not a complete regular grid')
        times=tuple(float(self.value(i)['time_s']) for i in range(0,len(self),n))
        if any(a>=b for a,b in zip(times,times[1:])): raise ValueError('invalid ephemeris time order')
        # Network geometry walks one satellite over all times. A compact
        # satellite-major numeric array avoids opening hundreds of time shards
        # for every edge. 6040 x 8641 x 3 doubles occupy 1.17 GiB, rather than
        # tens of GiB of per-row Python dictionaries and boxed coordinates.
        positions=np.empty((n,len(times),3),dtype=np.float64)
        time_array=np.asarray(times)
        for part,start in enumerate(self.starts):
            values=self._array(part)
            indices=np.arange(start,start+len(values))
            satellite=indices%n;sample=indices//n
            if (not np.array_equal(values['satellite_index'],satellite)
                    or not np.array_equal(values['time_s'],time_array[sample])):
                raise ValueError('ephemeris is not a complete regular grid')
            positions[satellite,sample]=values['position_itrs_km']
        positions.flags.writeable=False
        return {name:PositionRows(times,positions[i]) for i,name in enumerate(self.identifiers)}, times


class PositionRows(Sequence):
    """Compact immutable positions; workers pickle only the requested satellites."""
    def __init__(self,times,positions):self.times,self.positions=times,positions
    def __len__(self):return len(self.times)
    def __getitem__(self,index):
        if isinstance(index,slice):return [self[i] for i in range(*index.indices(len(self)))]
        return self.times[index],tuple(float(x) for x in self.positions[index])


class SatelliteRows(Sequence):
    def __init__(self,rows,index,count):self.rows,self.index,self.count=rows,index,count
    def __len__(self):return len(self.rows)//self.count
    def __getitem__(self,index):
        if isinstance(index,slice):return [self[i] for i in range(*index.indices(len(self)))]
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        v=self.rows.value(index*self.count+self.index)
        return float(v['time_s']),tuple(float(x) for x in v['position_itrs_km'])


class Spool(DiskRows):
    def __init__(self,parent,identifiers):
        self.directory=tempfile.TemporaryDirectory(prefix='.ephemeris-',dir=parent)
        super().__init__(self.directory.name,dict(satellite_ids=sorted(identifiers),constants={},shards=[],record_count=0))

    def extend(self,values):
        from .trace import _prepare_ephemeris
        values=list(values)
        if not values:return
        values=_prepare_ephemeris(values,set(self.identifiers),{'start_s':values[0]['time_s'],'end_s':values[-1]['time_s']})
        if len(self) and values[0]['time_s']<=self[-1]['time_s']:raise ValueError('nonmonotonic ephemeris batch')
        constants={k:values[0][k] for k in CONSTANTS}
        if self.constants and constants!=self.constants:raise ValueError('ephemeris constants changed')
        self.constants.update(constants)
        n=len(self.identifiers)
        if len(values)%n or any(row['satellite_id']!=self.identifiers[i%n] for i,row in enumerate(values)):
            raise ValueError('incomplete ephemeris batch')
        if any(row['time_s']!=values[(i//n)*n]['time_s'] for i,row in enumerate(values)):
            raise ValueError('inconsistent ephemeris batch times')
        if any(any(row[k]!=constants[k] for k in CONSTANTS) for row in values):
            raise ValueError('ephemeris constants changed within batch')
        index={name:i for i,name in enumerate(self.identifiers)}
        array=np.empty(len(values),dtype=DTYPE)
        array['time_s']=[row['time_s'] for row in values]
        array['satellite_index']=[index[row['satellite_id']] for row in values]
        for name in VECTORS:array[name]=[row[name] for row in values]
        name=f'{len(self.starts):06d}.npy'
        np.save(Path(self.root)/name,array,allow_pickle=False)
        self.starts.append(len(self));self.payload['record_count']+=len(values)
        self.payload['shards'].append(dict(path=name,rows=len(values),start_s=values[0]['time_s'],end_s=values[-1]['time_s']))

    def close(self):
        self._cache.clear();self.directory.cleanup()


def streaming_identity(value):
    """Exactly json.dumps(sort_keys=True,separators=(',',':')) plus newline."""
    digest=hashlib.sha256()
    def emit(value):
        if isinstance(value,dict):
            digest.update(b'{')
            for i,key in enumerate(sorted(value)):
                if i:digest.update(b',')
                emit(key);digest.update(b':');emit(value[key])
            digest.update(b'}')
        elif isinstance(value,(list,tuple,DiskRows)):
            digest.update(b'[')
            for i,row in enumerate(value):
                if i:digest.update(b',')
                # Serialize one canonical row at a time, never the full array.
                digest.update(json.dumps(row,allow_nan=False,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode())
            digest.update(b']')
        else:
            digest.update(json.dumps(value,allow_nan=False,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode())
    emit(value);digest.update(b'\n');return digest.hexdigest()


class WindowAccumulator:
    """Merge adjacent batch windows immediately using the original rule."""
    def __init__(self, kind):
        self.fields={'sgl_windows':('ingress_id','satellite_id'),
                     'isl_windows':('endpoint_a','endpoint_b'),
                     'sunlight_windows':('satellite_id','sunlit')}[kind]
        self.groups={}

    def extend(self, rows):
        for row in rows:
            group=self.groups.setdefault(tuple(row[k] for k in self.fields),[])
            if group and group[-1]['end_s']==row['start_s']:
                last=group[-1];last['end_s']=row['end_s']
                for key,value in row.items():
                    if '_min_' in key or key.endswith('_min'):last[key]=min(last.get(key,value),value)
                    elif '_max_' in key or key.endswith('_max'):last[key]=max(last.get(key,value),value)
                last['duration_s']=last['end_s']-last['start_s']
            else:group.append(dict(row))

    def finish(self):return [row for group in self.groups.values() for row in group]
