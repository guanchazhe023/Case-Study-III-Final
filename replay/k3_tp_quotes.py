"""Bind the existing homogeneous K3 TP8 ring's explicit wave prices."""

from astermind.engine.comm.planner import plan_communication
from astermind.engine.comm.target_network import TargetRoutes
from astermind.engine.compute.fast_mode.comm_reuse import UnsupportedFormation
from src.kernel.launch_config.nvidia_h200.collective_rules import COLLECTIVE_RULES

from k3_pp_quotes import K3PPQuotePlan


class K3TPPPQuotePlan(K3PPQuotePlan):
    """Quote the stock 8-rank homogeneous ring with one representative local lane."""

    def _operation(self, quote, transfer):
        op, ranks = transfer.operation, transfer.ranks
        p = self.pricing.program
        policy = self.runtime.policy
        if (op not in ("all_gather", "all_reduce")
                or ranks not in (tuple(range(8)), tuple(range(8, 16)))
                or (p.dp, p.tp, p.pp) != (1, 8, 2)
                or self.default_card != "nvidia_h200" or self.default_card != COLLECTIVE_RULES.hardware_id
                or 8 in COLLECTIVE_RULES.participant_counts
                or policy.intra_mode != "surrogate" or policy.cell_policies
                or policy.gpu_hardware or self.hierarchical_owners & self.cell_owners
                or type(quote.routes) is not TargetRoutes or not self.fixed_cell()):
            return super()._operation(quote, transfer)
        key = op, ranks
        if key in self.programs:
            return self.programs[key]
        try:
            lane = self._local_group(quote, tuple(self.pricing.devices[rank] for rank in ranks))
            evaluate = self._bind_explicit_ring(quote, transfer, lane)
        except UnsupportedFormation:
            return super()._operation(quote, transfer)
        self.programs[key] = evaluate
        self.stats["tp_explicit_ring_groups"] += 1
        return evaluate

    def _bind_explicit_ring(self, quote, transfer, lane):
        """Certify stock wave counts, equal partitions and the whole-profile fallback."""
        op, ranks = transfer.operation, transfer.ranks
        divisor, wave_count = (8, 14) if op == "all_reduce" else (1, 7)
        prototype_size = 65_536
        prototype = self.pricing._operator(op, ranks, prototype_size)
        plan = plan_communication(self.runtime.network, self.runtime.policy, prototype, quote.time, quote.routes)
        if (lane.cards != ("nvidia_h200", "nvidia_h200")
                or not plan.local_runtime or plan.estimate.mode != "explicit_layered"
                or plan.selection["scope"] != "single_su" or plan.selection["algorithm"] != "ring"
                or plan.selection.get("whole_rejection") !=
                    f"{COLLECTIVE_RULES.label} collective selector supports only 2 ranks"
                or len(plan.waves) != wave_count or int(plan.startup_ns) * 10**9 != lane.startup(prototype_size)
                or any(len(wave) != 8 or any(size != prototype_size // divisor for _, size in wave)
                       for wave in plan.waves)):
            raise UnsupportedFormation("missing exact homogeneous TP8 ring proof")
        descriptor = "k3_explicit_tp8_ring", op, lane
        if descriptor not in self.local_classes:
            def evaluate(size, _):
                if size % divisor:
                    return None
                return lane.startup(size) + wave_count * lane.ticks(size // divisor, False)

            self.local_classes[descriptor] = evaluate
        return self.local_classes[descriptor]
