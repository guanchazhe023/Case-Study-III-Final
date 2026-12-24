"""Adapt physical intra-satellite P2P paths to the legacy H200 timing model."""
from math import ceil,isfinite
from ._vendor.intra_theory import hierarchical_upstream as theory

def _ns(us):
    if not isfinite(us) or us<0:raise ValueError('invalid intra surrogate duration')
    return ceil(us*1000)


def p2p_ns(routes,route,size,config=None):
    if not size:return 0
    if len({routes.topology.devices[n].satellite for n in route['path']})!=1:
        raise ValueError('intra path leaves satellite')
    cross=False
    if config:
        membership={g:i for i,group in enumerate(config.su_groups) for g in group}
        a,b=route['path'][0],route['path'][-1]
        if a not in membership or b not in membership:raise ValueError('GPU absent from configured su domains')
        cross=membership[a]!=membership[b]
    cap=route['bandwidth_gbps']*125
    if cross:
        model=theory.make_h200_roce_theory(num_lanes=1,ring_bw_bytes_per_us=cap*.4,
            packet_bw_bytes_per_us=cap*.4,link_latency_us=route['latency_ns']/1000)
    else:
        model=theory.make_h200_sendrecv_theory(ring_bw_bytes_per_us=min(177000,cap),
            packet_bw_bytes_per_us=min(177000,cap),link_latency_us=route['latency_ns']/1000)
    return _ns(model.predict(size,2,'ring',128,collective='sendrecv'))
