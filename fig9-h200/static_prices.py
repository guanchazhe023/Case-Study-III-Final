"""Only installed by the homogeneous, private, static Fig9 fixture.
No sharing of inference state, queue, battery, timing outside this simulation,
or dynamic gateway delays. Do not install on arbitrary topologies."""
from collections import Counter
def attach(sim):
    prices={};seen=set();count=Counter()
    # fig9local.make builds translated copies of the input Cell. No external
    # traffic enters this network (handled by Profile.route), no EP or overlap
    # with competing bandwidth. Require matching rank -> local device maps.
    ref=None
    assert sim.host.net.physical is None and len(sim.host.net.environment_times)==2
    net=sim.host.net
    assert not (net.calendars or net.disabled_device_links or net.failed_device_links or net.active_faults)
    for cid,e in sim.executors.items():
        assert not e.link_contention and not any(e.pricing.program.experts)
        assert e.predictor.tp==8 and e.predictor.dp==1 and e.predictor.family=='k3'
        assert not (e.comm.policy.cell_policies or e.comm.policy.gpu_hardware or e.comm.policy.gpu_port_gbps)
        ranks=tuple(e.pricing.devices[i].removeprefix(cid+'-') for i in range(16))
        contract=ranks,e.comm.policy.model_dump_json(),tuple(e.predictor.stage_kinds)
        if ref is None:ref=contract
        assert contract==ref
        def price(batch,_base=e._price,_cid=cid):
            key=tuple(batch.replica_tokens),tuple(batch.replica_logits)
            # First shape in each Cell is priced by that Cell as a cross-check.
            if _cid not in seen or key not in prices:
                value=_base(batch)
                if key in prices:
                    assert value==prices[key],(value,prices[key])
                assert value[1] is None or value[1]>=7200
                prices[key]=value;seen.add(_cid)
                count["priced"]+=1
                return value
            count["reused"]+=1
            return prices[key]
        e._price=price
    return count
