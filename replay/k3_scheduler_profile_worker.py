"""cProfile the real command loop inside each independent K3 Cell worker."""

from collections import defaultdict
import cProfile
import json
import os
from pathlib import Path
import sys
from threading import Lock, get_ident
from time import thread_time_ns

sys.path.insert(0, sys.argv[2])

from k3_shared_scheduler import native, worker


def run_profile(fd, output):
    serve = native._serve_scheduler_commands
    profile_once = Lock()

    def profiled(connection, control, baseline):
        times = defaultdict(lambda: [0, 0])

        def instrument(target, names):
            for name in names:
                method = getattr(target, name)

                def timed(*args, _name=name, _method=method, **kwargs):
                    start = thread_time_ns()
                    try:
                        return _method(*args, **kwargs)
                    finally:
                        stat = times[_name]
                        stat[0] += 1
                        stat[1] += thread_time_ns() - start

                setattr(target, name, timed)

        instrument(control, ("plan_step", "complete_step", "storage_snapshot", "add_request"))
        instrument(control.scheduler, ("schedule", "update_from_output"))
        profiler = cProfile.Profile() if profile_once.acquire(blocking=False) else None
        try:
            if profiler is None:
                serve(connection, control, baseline)
            else:
                profiler.runcall(serve, connection, control, baseline)
        finally:
            report = output / f"{os.getpid()}-{get_ident()}"
            if profiler is not None:
                profiler.dump_stats(report.with_suffix(".pstat"))
            report.with_suffix(".json").write_text(json.dumps({
                key: dict(calls=count, thread_cpu_s=ns/1e9) for key, (count, ns) in times.items()
            }, indent=2) + "\n", encoding="utf-8")

    native._serve_scheduler_commands = profiled
    worker(fd)


if __name__ == "__main__":
    run_profile(int(sys.argv[1]), Path(os.environ["K3_PROFILE_WORKER_DIRECTORY"]).resolve())
