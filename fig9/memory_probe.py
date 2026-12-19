"""Observe only the launched replay's Linux descendants. Memory values in KiB."""
import csv
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

PROC = Path("/proc")
OUTPUT = Path("memory.csv")
PHASE = Path("memory-phase")
PERIOD = max(0.4, int(os.environ.get("RING_CELLS","0")) / 40)


def fields(path, keys):
    result = {}
    for line in path.read_text().splitlines():
        name, _, value = line.partition(":")
        if name in keys:
            result[name] = int(value.split()[0])
    return result


def walk(pid):
    pending, seen = [pid], set()
    while pending:
        item = pending.pop()
        if item in seen:
            continue
        seen.add(item)
        folder = PROC / str(item)
        try:
            for thread in (folder / "task").iterdir():
                try:
                    pending.extend(map(int,(thread / "children").read_text().split()))
                except (FileNotFoundError, ProcessLookupError):
                    continue
            status = fields(folder/"status", {"VmRSS","VmHWM","VmSwap"})
            if not status.get("VmRSS"):
                continue
            info = fields(folder/"smaps_rollup", {"Rss","Pss","Private_Clean","Private_Dirty","SwapPss"})
            if "Pss" not in info:
                raise RuntimeError("smaps_rollup lacks Pss")
            yield item, info["Rss"], info["Pss"], info["Private_Clean"] + info["Private_Dirty"], \
                info.get("SwapPss",status.get("VmSwap",0)), status.get("VmHWM",0)
        except (FileNotFoundError, ProcessLookupError):
            continue


def run():
    begin = monotonic()
    env = dict(os.environ, FIG9_MEMORY_PHASE=str(PHASE.resolve()))
    with OUTPUT.open("w", newline="") as f, subprocess.Popen([sys.executable,*sys.argv[1:]], env=env) as sim:
        out = csv.writer(f)
        out.writerow(("sample","elapsed_s","scan_ms","phase","root_pid","pid","rss_kib","pss_kib","uss_kib",
                      "swap_kib","hwm_kib","wsl_available_kib","wsl_total_kib"))
        index = 0
        while sim.poll() is None:
            tick = monotonic()
            phase = PHASE.read_text().strip() if PHASE.exists() else "config"
            system = fields(PROC/"meminfo", {"MemAvailable","MemTotal"})
            rows = list(walk(sim.pid))
            scan = round((monotonic()-tick)*1000,2)
            for row in rows:
                out.writerow((index, round(tick-begin,4),scan,phase,sim.pid,*row,system["MemAvailable"],system["MemTotal"]))
            f.flush()
            index += 1
            sleep(max(0, PERIOD-(monotonic()-tick)))
    if sim.returncode:
        raise SystemExit(sim.returncode)
    print("Memory samples",index,flush=True)


if __name__ == "__main__":
    run()

