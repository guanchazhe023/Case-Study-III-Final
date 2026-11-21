"""Price an isolated local plan with the same wave formulas as Comm runtime."""
from astermind.engine.clock import Time
from .intra_wave import local_wave_limits
from .registered_profiles import p2p_duration, route_scope


def local_plan_ticks(plan, routes, capacities, *, include_startup):
    if not plan.local_runtime:
        raise ValueError('local static pricing requires a local runtime plan')
    total = Time.from_ns(plan.startup_ns).ticks
    hardware = plan.selection['hardware_by_gpu']
    for wave in plan.waves:
        limits = local_wave_limits(routes, wave, plan.policy, hardware, capacities)
        durations = []
        for index, (route, size) in enumerate(wave):
            source, target = route['path'][0], route['path'][-1]
            if not size or source == target:
                continue
            scope = route_scope(routes, route, plan.policy.intra_hierarchy)
            if scope == 'inter_satellite' or route.get('unavailable'):
                raise ValueError('static local plan requires available local paths')
            limit = limits.get(index)
            duration, _ = p2p_duration(
                routes, route, size, scope, (hardware[source], hardware[target]),
                plan.policy, include_startup=include_startup,
                wave_rate_limit=limit[1] if limit else None,
            )
            durations.append(Time.from_ns(duration).ticks)
        total += max(durations, default=0)
    return total
