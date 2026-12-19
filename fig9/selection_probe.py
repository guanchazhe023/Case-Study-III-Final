"""Count and time route lookup only within request admission. WSL scratch process."""
from collections import Counter
from time import perf_counter
from astermind.engine.policies import scheduling
from astermind.engine.comm.target_network import TargetRoutes


def install(sim, stats):
    active = False
    counts = Counter()
    seconds = Counter()
    deltas = Counter()
    hops = Counter()
    per_burst = {}
    stats.update(counts=counts, seconds=seconds, network=deltas, hops=hops, by_burst=per_burst)

    def measure(obj, method, name):
        original = getattr(obj, method)
        def wrapped(*args, **kwargs):
            if not active:
                return original(*args, **kwargs)
            t = perf_counter()
            try:
                result = original(*args, **kwargs)
            finally:
                seconds[name] += perf_counter()-t
                counts[name] += 1
            if name=="route":
                hops[len(result["resources"])] += 1
            elif name=="position" and result is None:
                counts["missing_position"] += 1
            return result
        setattr(obj,method,wrapped)

    policy=sim.network.communication_policy
    net=sim.host.net
    measure(sim.network,"route","route")
    measure(policy,"_refresh","refresh")
    measure(TargetRoutes,"_select_route","lookup")
    measure(TargetRoutes,"_result","aggregate")
    measure(type(sim.topology),"physical_path","project")
    measure(scheduling,"_geometric_distance","distance")
    measure(net,"position","position")
    select=sim._select
    def snapshot():
        cache=getattr(net,"_path_route_cache",None)
        values={k:getattr(cache,k,0) for k in
                ("hits","negative_hits","searches","search_wall_s","snapshot_builds","snapshot_wall_s")}
        values["frames"]=policy.stats.get("network_frame_builds",0)
        return values
    def timed(req):
        nonlocal active
        before=snapshot()
        active=True
        start=perf_counter()
        try:
            return select(req)
        finally:
            dt=perf_counter()-start
            active=False
            seconds["select"]+=dt
            counts["select"]+=1
            bucket=per_burst.setdefault(req.id.split("-")[0], Counter())
            bucket["s"]+=dt
            bucket["calls"]+=1
            for k,v in snapshot().items():
                deltas[k]+=v-before[k]
                bucket[k]+=v-before[k]
    sim._select=timed

