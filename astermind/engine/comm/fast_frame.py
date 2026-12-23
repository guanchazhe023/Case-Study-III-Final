"""Bounded, case-local preparation for the Fast request timeline.

A plan describes waves and endpoints. Only deterministic routes within the
same fixed frame may be reused. Live flows always acquire capacity together.
"""
from astermind.engine.clock import Time
from .operator import CommunicationOperator
from .path_budget import path_budget
from .planner import plan_communication, PlannedCommunication
from .target_network import TargetRoutes


class FastFrame:
    def __init__(self):
        self.routes = self.policy = None
        self.plans = {}
        self.plan_capacity = 256
        self.budgets = {}
        self.transfers = {}
        self.delays = {}
        self.wave_windows = None
        self.path_allocation = None

    def allocate(self, allocator, demands, capacities):
        if self.path_allocation is None:
            from .fast_allocation import PathAllocation
            self.path_allocation = PathAllocation(allocator)
        return self.path_allocation.solve(demands, capacities)

    def _bind(self, routes, policy):
        if routes is not self.routes or policy is not self.policy:
            self.routes, self.policy = routes, policy
            self.plans.clear()
            self.budgets.clear()
            self.transfers.clear()

    def transfer_key(self, routes, policy, flow):
        """Immutable path data for a GPU pair, direction and payload.

        Only paths proven to remain on one satellite can retain a duration.
        Other paths re-enter ISLService and the live allocator on every use.
        """
        self._bind(routes, policy)
        if (type(routes) is not TargetRoutes or routes.frame.expand is not None
                or routes.routing_policy not in ("min_hops", "min_propagation")):
            return None
        a, b = flow['source'], flow['target']
        devices = routes.topology.devices
        if a in devices and b in devices and devices[a].kind == devices[b].kind == 'gpu':
            return a, b, flow['size'], routes.routing_policy
        return None

    def remember(self, key, route, local_ns=None):
        if len(self.transfers) >= 8192:
            self.transfers.clear()
        self.transfers[key] = route, local_ns

    def known_collective(self, fields):
        """Same semantic key as plan(), with no planner side effects."""
        op, algorithm, ranks, size, semantics, order, reduction, partition, matrix, cell = fields
        if matrix or type(size) is not int:
            return None
        try:
            return self.plans.get((cell, op, algorithm, ranks, size, semantics, order, reduction, partition))
        except TypeError:
            # Mutable adapter fields use the normal planner, as in plan().
            return None

    def plan(self, network, policy, op, now, routes):
        self._bind(routes, policy)
        if (type(routes) is not TargetRoutes
                or routes.routing_policy not in ("min_hops", "min_propagation")
                or type(op) is not CommunicationOperator or type(op.bytes) is not int
                or not op.cell_id or not isinstance(op.task_id, str) or not op.task_id.strip()
                or op.traffic_matrix_bytes):
            return plan_communication(network, policy, op, now, routes)
        # Include semantic inputs and the Cell's hardware/algorithm policy.
        # Use the original validator for mutable adapters and exotic inputs.
        key = (op.cell_id, op.operation, op.algorithm, op.participants, op.bytes,
               op.bytes_semantics, op.ring_order, op.reduction, op.partition_bytes)
        try:
            plan = self.plans.get(key)
        except TypeError:
            return plan_communication(network, policy, op, now, routes)
        if plan is None:
            plan = plan_communication(network, policy, op, now, routes)
            if (not plan.local_runtime and plan.waves and plan.selection["scope"] == "inter_satellite"
                    and not plan.startup_ns and len(plan.waves) <= 256
                    and len(op.participants) <= 32):
                if len(self.plans) >= self.plan_capacity:
                    self.plans.clear()
                self.plans[key] = plan
            return plan
        return PlannedCommunication(plan.estimate, plan.waves, plan.model, plan.policy,
                                    dict(plan.selection, task_id=op.task_id))

    def path(self, routes, route, size, policy):
        self._bind(routes, policy)
        if type(routes) is not TargetRoutes:
            return path_budget(routes, route, size, policy)
        # Use the physical path chosen *on this attempt*, including direction.
        # Never pin a route across policy decisions or retain utilization.
        key = tuple(route["resources"]), size
        fixed = self.budgets.get(key)
        if fixed is None:
            fixed = path_budget(routes, route, size, policy)
            if len(self.budgets) >= 2048:
                self.budgets.clear()
            self.budgets[key] = fixed
        # tail can change on an in-flight refresh. link_state and link_version
        # are attached independently by ISLService for every single attempt.
        return dict(fixed, path=route["path"])

    def deadline(self, now, ns):
        if not ns:
            return now
        key = (type(ns), ns)
        delta = self.delays.get(key)
        if delta is None:
            delta = Time.from_ns(ns).ticks
            if len(self.delays) >= 512:
                self.delays.clear()
            self.delays[key] = delta
        return Time.from_ticks(now.ticks + delta)
