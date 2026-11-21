"""Experiment-only observation boundary adapter; never alters Network sources."""
import math

class ObservationHorizonReached(Exception):
    pass


def wrap_transfer(transfer, *, horizon, route_index_end, network_unavailable):
    if not math.isfinite(horizon) or horizon<=0 or route_index_end!=horizon:
        raise ValueError('RPC and offline route observation boundaries must agree')
    def bounded(source,target,at,size):
        if not math.isfinite(at) or at<0:raise ValueError('invalid transfer start time')
        if at>=horizon:raise ObservationHorizonReached('transfer begins at observation boundary')
        try:
            result=transfer(source,target,at,size)
        except ValueError as error:
            # Exact audited loader guard only. Do not hide other ValueErrors.
            if str(error)!='outside offline hour':raise
            raise ObservationHorizonReached('route lookup exhausted recorded offline frames') from error
        except network_unavailable as error:
            if str(error)!='network_time_outside_trace':raise
            raise ObservationHorizonReached('transfer exhausted recorded Network trace') from error
        end,legs=result
        if not math.isfinite(end) or end<at:raise ValueError('invalid native transfer completion')
        if end>=horizon:
            raise ObservationHorizonReached('native transfer completion is outside observation window')
        return result
    return bounded


def response(error,horizon):
    return dict(ok=True,result=dict(status='observation_horizon_reached',retry_at_s=None,
        observation_end_s=horizon,reason=str(error),completed=False))
