"""Sample Linux process-tree memory while a Final replay runs."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter, sleep


def read_memory(root_pid):
    pending, seen = [root_pid], set()
    rss = pss = 0
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        directory = Path(f"/proc/{pid}")
        try:
            rows = (directory / "smaps_rollup").read_text().splitlines()
            pending.extend(int(value) for value in (directory / "task" / str(pid) / "children").read_text().split())
        except OSError:
            continue
        for row in rows:
            if row.startswith("Rss:"):
                rss += int(row.split()[1])
            elif row.startswith("Pss:"):
                pss += int(row.split()[1])
    return rss, pss, len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=2.)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.interval <= 0:
        parser.error("supply a command and positive memory sampling interval")
    started = perf_counter()
    samples = 0
    record = dict(command=command, sample_interval_s=args.interval, peak_rss_kib=0,
                  peak_pss_kib=0, peak_processes=0, samples_path=str(args.receipt)+"l")
    with args.log.open("xb") as log, Path(record["samples_path"]).open("x", encoding="utf-8") as journal:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                rss, pss, processes = read_memory(child.pid)
                samples += 1
                record["peak_rss_kib"] = max(record["peak_rss_kib"], rss)
                record["peak_pss_kib"] = max(record["peak_pss_kib"], pss)
                record["peak_processes"] = max(record["peak_processes"], processes)
                journal.write(json.dumps(dict(sample=samples, elapsed_s=perf_counter()-started,
                                              rss_kib=rss, pss_kib=pss, processes=processes))+'\n')
                journal.flush()
                sleep(args.interval)
        finally:
            if child.poll() is None:
                child.terminate()
            code = child.wait()
            record.update(pid=child.pid, exit_code=code, samples=samples,
                          wall_s=perf_counter()-started, affinity=sorted(os.sched_getaffinity(0)))
            with args.receipt.open("x", encoding="utf-8") as result:
                json.dump(record, result, indent=2)
    raise SystemExit(code if code >= 0 else 128-code)


if __name__ == "__main__":
    main()
