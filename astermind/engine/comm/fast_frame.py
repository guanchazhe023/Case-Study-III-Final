"""Bounded, case-local preparation for the Fast request timeline.

A plan describes waves and endpoints. The runtime still selects the actual
route, admits each flow, and allocates capacity against all active traffic.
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
        self.budgets = {}
        self.delays = {}

    def _bind(self, routes, policy):
        if routes is not self.routes or policy is not self.policy:
            self.routes, self.policy = routes, policy
            self.plans.clear()
            self.budgets.clear()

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
                if len(self.plans) >= 256:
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
