"""Quote equivalent K3 PP lanes once while retaining the full runtime rank plan."""

from astermind.engine.comm.frame_surrogate import NoRouteError
from astermind.engine.comm.path_budget import _capacity_contract
from astermind.engine.comm.target_network import TargetRoutes
from astermind.engine.compute.fast_mode.comm_reuse import BoundCommunicationPlan


def _lane_signature(routes, policy, capacities, source, target):
    route = routes.route(source, target, 1)
    path = route["path"]
    if len(path) != 6:
        return None
    devices = routes.topology.devices
    if tuple(devices[node].kind for node in path) != ("gpu", "switch", "terminal", "terminal", "switch", "gpu"):
        return None
    src, dst = devices[source].satellite, devices[target].satellite
    if (src == dst or {src, dst} & routes.ground_owners
            or tuple(devices[node].satellite for node in path) != (src,) * 3 + (dst,) * 3):
        return None
    hops = routes.route_resources(route)
    if len(hops) != 5:
        return None
    contract = []
    for index, edge in enumerate(hops):
        key = edge["resource_key"]
        attrs = {**edge["attributes"], **policy.resource_profiles.get(key[0], {})}
        pools = tuple(sorted(
            (pool, capacities["pool", pool], edge.get("shared_pool_coefficients", {}).get(pool))
            for pool in edge["shared_pools"]
        ))
        contract.append((
            key if 1 <= index <= 3 else None,
            edge["bandwidth_gbps"], edge["latency_ns"], capacities[key],
            _capacity_contract(attrs, policy.runtime_capacity_basis),
            attrs.get("processing_ns"), attrs.get("comm_technology"), pools,
        ))
    # GPU identities vary by rank. The two switches, two terminals and all
    # three directed central edges must be physically identical.
    return tuple(path[1:-1]), route["bandwidth_gbps"], route["latency_ns"], tuple(contract)


class K3PPQuotePlan(BoundCommunicationPlan):
    """A fixed, exclusive-rate K3 DP1 TP8 PP2 send phase is a max over equal lanes."""

    def __init__(self, pricing, *, direct_factory, fixed_cell):
        super().__init__(pricing, direct_factory=direct_factory)
        self.fixed_cell = fixed_cell
        self.phase_members = {}

    def prepare(self):
        super().prepare()
        self.phase_members.clear()
        program = self.pricing.program
        policy = self.runtime.policy
        if ((program.dp, program.tp, program.pp) != (1, 8, 2)
                or not self.fixed_cell() or type(self.routes) is not TargetRoutes
                or policy.cell_policies or self.hierarchical_owners & self.cell_owners
                or len(self.boundaries[0]) != 4 or self.boundaries[1]):
            return
        phases = self.boundaries[0]
        expected_ranks = tuple((rank, rank + 8) for rank in range(8))
        admitted = {}
        for index, role in ((0, "hidden_states"), (2, "residual")):
            members = tuple(transfer for transfer, _ in phases[index])
            if (tuple(t.ranks for t in members) != expected_ranks
                    or len({t.per_row_bytes for t in members}) != 1
                    or any(t.operation != "send_recv" or t.role != role or t.replica
                           or t.logits or t.split_rows or t.requires_multirow for t in members)):
                continue
            try:
                signatures = {
                    _lane_signature(self.routes, policy, self.capacities,
                                    *(self.pricing.devices[rank] for rank in transfer.ranks))
                    for transfer in members
                }
            except NoRouteError:
                continue
            if None not in signatures and len(signatures) == 1:
                admitted[index] = phases[index][:1]
                self.phase_members[members[0]] = members
                self.stats["pp_equivalent_phases"] += 1
                self.stats["pp_redundant_quotes"] += len(members) - 1
        self.boundaries = (tuple(admitted.get(i, phase) for i, phase in enumerate(phases)), ())

    def price(self, batch, observe=None):
        if observe is None or not self.phase_members:
            return super().price(batch, observe)

        def observe_full_phase(transfer, size, ticks):
            for member in self.phase_members.get(transfer, (transfer,)):
                observe(member, size, ticks)

        return super().price(batch, observe_full_phase)
