"""Snapshot scalar native Fast step records without recursive object copies."""
from dataclasses import asdict, fields
from operator import attrgetter

from src.serving.kv_cache.kv_cache_events import KVCacheEvent
from src.serving.schedule.schedule_step import BackendStep, ScheduleStep, ScheduledRequest


def _projector(record):
    # Preserve dataclass field order, including init=False fields. vars()
    # would put derived fields last and expose unrelated cached attributes.
    names = tuple(f.name for f in fields(record))
    read = attrgetter(*names)

    def snapshot(row):
        if type(row) is not record:
            return asdict(row)
        return dict(zip(names, read(row)))

    return snapshot


_request = _projector(ScheduledRequest)
_event = _projector(KVCacheEvent)
_schedule = _projector(ScheduleStep)
_step = _projector(BackendStep)


def step_record(step):
    # Native request and KV rows contain only scalars and enum members.
    # Preserve all rows, immutable ID tuples and independent dictionaries.
    # Typed model-source metadata may contain nested records.
    if (type(step) is not BackendStep or type(step.schedule) is not ScheduleStep
            or step.model_source_inputs is not None or type(step.kv_cache_events) is not tuple
            or type(step.generated_tokens) is not dict):
        return asdict(step)
    row = _step(step)
    schedule = _schedule(step.schedule)
    schedule["requests"] = tuple(map(_request, step.schedule.requests))
    row["schedule"] = schedule
    row["kv_cache_events"] = tuple(map(_event, step.kv_cache_events))
    row["generated_tokens"] = step.generated_tokens.copy()
    return row
