"""Fast scalar service for an unbound, aggregated routed-expert launch.

The native resource model can obtain its byte counts from either a materialized
tile program or the current shape, padded rows and local expert histogram.
Certify the latter per Cell and launch contract before using it. Never cache
the number of active experts, per-rank rows, or the predicted service.
"""
from math import isclose

from src.kernel.memory_routed_moe import has_routed_moe_source
from src.kernel.predictors.fused_moe import FusedMoEPredictor


class _ScalarInput(FusedMoEPredictor):
    # Invoke the native aggregate model directly. Its Mid-Layer prediction
    # still evaluates every source stage and the launch boundary.
    resource_input = FusedMoEPredictor._resource_input
    forward_resource_input = FusedMoEPredictor._resource_input


def _contract(spec, device):
    if (spec.launch is None or spec.anonymous_l2_dirty_bytes
            or spec.l2_execution_context.same_program_operand_replays
            or not has_routed_moe_source(spec, device)):
        return None
    key = (spec.hardware_id, spec.dtype, spec.variant, spec.launch.algorithm,
           tuple((k, v) for k, v in spec.shape.items() if k != "tokens"),
           tuple((k, v) for k, v in spec.attributes.items()
                 if k not in ("tokens_per_expert", "local_tokens_per_expert")),
           spec.l2_execution_context)
    try:
        hash(key)
    except TypeError:
        return None
    return key


class RoutedServices:
    def __init__(self, stats):
        self.stats = stats
        self.certified = {}

    def price(self, spec, device, *, witness=None):
        key = _contract(spec, device)
        if key is None:
            return None
        approved = self.certified.get(key)
        if approved is False or (approved is None and witness is None):
            return None
        try:
            current = _ScalarInput().midlayer(spec, device)
        except (ValueError, NotImplementedError, KeyError):
            self.certified[key] = False
            return None
        if witness is not None:
            match = (isclose(witness.t_total_s, current.t_total_s, rel_tol=1e-10)
                     and isclose(witness.t_launch_s, current.t_launch_s, rel_tol=1e-10))
            self.certified[key] = match
            self.stats["routed_certified" if match else "routed_rejected"] += 1
            return None
        self.stats["routed_scalar_calls"] += 1
        return current
