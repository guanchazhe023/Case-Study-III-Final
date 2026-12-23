"""One live ISL allocation state for request routes and deferred Cell operators.

The optical model supplies capacity. FlowSim allocates that capacity jointly
at the current tick. Reading utilization never reserves a future interval.
"""
from .path_budget import path_budget


class ISLService:
    @staticmethod
    def optical_capacity(distance_km, limit_bps, parameters, expected=None):
        """Both processes use ISLSim with the same physics and source digest."""
        from astermind.builder.config.network import LinkProfile
        profile = LinkProfile(limit_bps, 0., capacity_model="islsim", islsim_config=parameters,
                              islsim_source_sha256=expected or {})
        budget = profile.attributes(distance_km, 0.)
        if budget["bandwidth_bps"] <= 0:
            raise ValueError("infeasible fixed optical link")
        inputs = distance_km, limit_bps, profile.islsim_config, budget["islsim_source_sha256"]
        return dict(budget, capacity_basis="net_after_existing_fec", islsim_inputs=inputs)

    def __init__(self):
        self.prepare_path = path_budget
        self.usage = {}
        self.version = 0

    def publish(self, demands, rates):
        # Demand includes link framing/FEC and shared port coefficients.
        usage = {}
        for flow, demand in demands.items():
            for resource, coefficient in demand.items():
                used, count = usage.get(resource, (0., 0))
                usage[resource] = used + rates[flow] * coefficient, count + 1
        self.usage = usage
        self.version += 1

    def publish_usage(self, usage):
        """Accept the native ordered per-resource sums for this allocation."""
        self.usage = usage
        self.version += 1

    def view(self, capacities, resources=None):
        result = {}
        for key in capacities if resources is None else resources:
            capacity = capacities[key]
            used, count = self.usage.get(key, (0., 0))
            result[key] = dict(capacity_gbps=8 * capacity, used_gbps=8 * used,
                               available_gbps=8 * max(0., capacity - used),
                               utilization=used / capacity if capacity else None, active_flows=count)
        return result

    def budget(self, routes, route, size, policy, capacities):
        # Both submit_transfer and PP ultimately enter here, including retry.
        # The final rate is assigned after all arrivals at this tick are known.
        budget = self.prepare_path(routes, route, size, policy)
        budget["link_state"] = self.view(capacities, budget["demand"])
        budget["link_version"] = self.version
        return budget

