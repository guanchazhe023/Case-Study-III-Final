"""Keep production K3 batch semantics while omitting unused replay diagnostics."""

from functools import lru_cache
import inspect
import os
from textwrap import dedent, indent


@lru_cache(maxsize=1)
def _count_only_completion(stock):
    # Bind the stock completion method with only the discarded asdict replaced.
    source = dedent(inspect.getsource(stock))
    record = ('self.steps.append({"start_time_s": start, "end_time_s": end,\n'
              '                       "step": asdict(step)})')
    if source.count(record) != 1:
        raise RuntimeError("Final K3 replay cannot bind the stock completion observation")
    source = source.replace(record, 'self.steps.count += 1')
    active = '    for scheduled in step.schedule.requests:\n        self._progress[scheduled.request_id][f"{scheduled.phase}_active_s"] += end - start'
    if source.count(active) != 1:
        raise RuntimeError("Final K3 replay cannot bind the stock active-time observation")
    source = source.replace(active, '    active_duration = end - start\n'+active.replace('+= end - start', '+= active_duration'))
    first = source.index('            outputs.append(CellTokenOutput(')
    last = source.index('\n    completions = []', first)
    result = ('            if token_start == 0:\n'+ indent(source[first:last], '    '))
    compiled = compile(source[:first]+result+source[last:], "<final K3 count-only completion>", "exec")
    namespace = {}
    exec(compiled, stock.__globals__, namespace)
    return namespace[stock.__name__]


@lru_cache(maxsize=1)
def _prepared_dispatch(stock):
    source = dedent(inspect.getsource(stock))
    count_setup = (
        '    pool = self.execution.deployment.worker_pools[step.schedule.pool_name]\n'
        '    replica_tokens = [0] * pool.parallel_plan.config.data_parallel_size\n'
        '    for row in step.schedule.requests:\n'
        '        replica_tokens[row.data_parallel_rank] += row.scheduled_tokens'
    )
    original_total = 'token_count=step.schedule.token_count'
    if source.count(count_setup) != 1 or source.count(original_total) != 1:
        raise RuntimeError("Final K3 replay cannot reuse its prepared DP1 token counts")
    source = source.replace(count_setup, '    replica_tokens = plan.replica_tokens')
    source = source.replace(original_total, 'token_count=replica_tokens[0]')
    namespace = {}
    exec(compile(source, "<final K3 prepared batch dispatch>", "exec"), stock.__globals__, namespace)
    return namespace[stock.__name__]


def install_count_only_observation(cell):
    """Retain step counters, actual dispatch, KV accounting, and failure records."""
    if cell.steps.file is not None or cell.load_history.file is not None or not cell._native_only_prefix:
        raise ValueError("count-only observation requires native K3 and discarded load/step payloads")

    def record_load():
        cell.load_history.count += 1

    original_kv = cell._apply_kv

    def apply_kv(step, *, releasing):
        # The shared worker may piggyback the same authoritative native snapshot.
        state = getattr(cell.backend._control_plane, "cached_referenced_bytes", None)
        if state is None:
            return original_kv(step, releasing=releasing)
        cell._kv_bytes = state

    cell._record_load = record_load
    cell._apply_kv = apply_kv
    cell._complete_step = _count_only_completion(type(cell)._complete_step).__get__(cell, type(cell))
    if os.environ.get("ORBITServe_K3_PREPARED_COUNTS") == "1":
        from k3_fast import FinalK3Executor

        if not isinstance(cell.batch_executor, FinalK3Executor) or cell.batch_executor.predictor.dp != 1:
            raise ValueError("prepared token counts require Final K3 DP1")
        cell._dispatch = _prepared_dispatch(type(cell)._dispatch).__get__(cell, type(cell))
