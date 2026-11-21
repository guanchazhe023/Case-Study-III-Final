"""Exact fixed-profile columns for regular sampled physical attributes."""
from array import array
import math
from astermind.engine.state.attribute_cache import AttributeBlock
from astermind.engine.state.physical_dataset import _encode_block
from astermind.engine.state.network import C_KM_PER_S

def supports(network, edge):
    profiles=network.spec.link_profiles.values()
    return (not edge.get('topology_patch') and not network.observed_faults
            and not network.manual_disabled_links and all(
                p.capacity_model=='fixed' and not p.capacity_schedule and p.sun_exclusion_angle_deg is None
                for p in profiles))

def encode_edge(network,edge):
    """Generate templates with the native evaluator; only time/range/window end vary."""
    a,b=edge['endpoint_a'],edge['endpoint_b']
    times=network.environment_times
    windows=network.windows.get((a,b),())
    profile=network.spec.link_profiles[edge.get('profile_id',edge['kind'])]
    samples=[]
    for node in (a,b):
        if node in network.ground_positions:
            samples.append([network.ground_positions[node]]*len(times))
        else:
            samples.append(network.samples[node].positions.tolist())
    # A single representative per eligibility reason supplies all immutable fields.
    templates={}; wi=0
    records=[]
    for idx,t in enumerate(times):
        while wi<len(windows) and windows[wi]['end_s']<=t:wi+=1
        window=windows[wi] if wi<len(windows) and windows[wi]['start_s']<=t else None
        d=math.dist(samples[0][idx],samples[1][idx])
        reason=('geometry_blocked' if window is None else 'out_of_range' if profile.max_distance_km is not None and d>profile.max_distance_km else None)
        if reason not in templates:
            geom=network._geometry_attributes(edge,t)
            assert geom['reason']==reason
            templates[reason]=(geom,network.directions(edge,t,geometry=geom))
        records.append((reason,d,window['end_s'] if window else None))
    for start in range(0,len(times),256):
        part=records[start:start+256]; ts=times[start:start+256]
        # Same grouping by schema and first occurrence as AttributeBlock.
        block=AttributeBlock.__new__(AttributeBlock)
        block.times=array('d',ts);block.group_ids=array('H',[0])*len(part);block.row_ids=array('H',[0])*len(part)
        schemas={}; block.groups=[]
        for i,(reason,d,end) in enumerate(part):
            shape=tuple(templates[reason][0])
            schemas.setdefault(shape,[]).append(i)
        for g,indices in enumerate(schemas.values()):
            template,dirs=templates[part[indices[0]][0]]
            sample=AttributeBlock([(ts[indices[0]],{'geometry':template,'directions':dirs})])
            fields,directions=sample.groups[0]
            for j,i in enumerate(indices):
                block.group_ids[i]=g;block.row_ids[i]=j
            shared={}
            for key,values in (
                ('distance_km',[part[i][1] for i in indices]),
                ('propagation_delay_s',[part[i][1]/C_KM_PER_S for i in indices]),
                ('attributes_time_s',[ts[i] for i in indices]),
                ('geometry_end_s',[part[i][2] for i in indices]),
                ('reason',[part[i][0] for i in indices])):
                if all(v==values[0] for v in values):
                    fields.constants[key]=values[0]
                else:
                    fields.constants.pop(key,None)
                    if all(type(v) is float for v in values):
                        col=array('d',values)
                        fields.columns[key]=shared.setdefault(col.tobytes(),col)
                    else:fields.columns[key]=tuple(values)
            block.groups.append((fields,directions))
        yield edge['link_id'],ts[0],_encode_block(block),len(ts)

def encoded_chunk(payload):
    from astermind.engine.state.network import NetworkState
    from types import SimpleNamespace
    ctx,edges=payload
    network=NetworkState.__new__(NetworkState)
    network.__dict__.update(ctx)
    network.spec=SimpleNamespace(link_profiles=ctx['profiles'])
    result=[]
    for edge in edges:
        if not supports(network,edge):
            from astermind.engine.state.physical_dataset import _edge_blocks
            for k,t,rows in _edge_blocks(network,edge,encoded=False):
                result.append((k,t,_encode_block(rows),len(rows)))
        else:
            result.extend(encode_edge(network,edge))
    return result
