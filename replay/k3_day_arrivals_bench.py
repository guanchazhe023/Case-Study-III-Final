"""Check paged arrival ordering and measure full-day input/heap initialization."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import resource
from time import perf_counter
from types import SimpleNamespace

from astermind.engine.clock import Time
from astermind.engine.events import _EventEngine
from astermind.engine.timeline import GlobalTimeline
from k3_day_arrivals import IndexedArrivalTrace, schedule_arrivals


class DigestLog:
    def __init__(self):
        self.digest = sha256()
        self.count = 0

    def append(self, row):
        record = {key: (value.ticks if isinstance(value, Time) else value) for key, value in row.items()}
        self.digest.update(json.dumps(record, separators=(",", ":"), sort_keys=True).encode("utf-8") + b"\n")
        self.count += 1


def memory_snapshot():
    memory = {}
    with Path("/proc/self/smaps_rollup").open() as stats:
        for line in stats:
            name, sep, value = line.partition(":")
            if sep and name in {"Pss", "Rss"}:
                memory[f"{name.lower()}_kib"] = int(value.split()[0])
    memory["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return memory


def host_and_timeline(end_s):
    environment = SimpleNamespace(network=SimpleNamespace(revision=0), time={"end_s": end_s})
    host = _EventEngine(SimpleNamespace(time_horizon_s=None), environment)
    timeline = GlobalTimeline(host=host)
    host.log = DigestLog()
    timeline.events = DigestLog()
    return host, timeline


def dispatch_arrivals(host, timeline, rows, byid, *, paged):
    decisions = DigestLog()
    seen = []

    def write_actual(label):
        event = timeline.current_event
        decisions.append(dict(event=label, time=host.now, host_sequence=host.sequence,
                              timeline_sequence=event.sequence if event else None, pending=timeline.pending_count))

    def arrived(row):
        rid = row["request_id"]
        assert row == byid[rid]
        write_actual("arrive:" + rid)
        seen.append(rid)
        # Both callback layers can create an event that ties another arrival
        # or outranks it after this callback returns.
        timeline.schedule(timeline.now_s, 0, "retry", lambda: write_actual("retry:" + rid))
        timeline.schedule(timeline.now_s, -1, "urgent", lambda: write_actual("urgent:" + rid))
        host.push(host.now, 30, "external_callback", rid, lambda: write_actual("host:" + rid))
        host.push(host.now + Time.from_ticks(13), 2, "topology_sample")

    timeline.schedule(Time(0), 0, "existing", lambda: write_actual("existing"), metadata={"case": "preexisting"})
    host.push(Time(0), 30, "external_callback", "existing-host", lambda: write_actual("existing-host"))
    started = perf_counter()
    if paged:
        schedule_arrivals(timeline, rows, arrived)
    else:
        for row in rows:
            timeline.schedule(Time(row["arrival_time_s"]), 0, "gateway:request", lambda row=row: arrived(row))
    init_elapsed = perf_counter() - started
    queued = len(host.heap)
    initial_pending = timeline.pending_count
    heap_memory = memory_snapshot()
    timeline.schedule(Time(0), 0, "after_reserve", lambda: write_actual("after_reserve"))
    started = perf_counter()
    host.run()
    elapsed = perf_counter() - started
    result = dict(arrivals=len(seen), trace_ids_sha256=sha256("\n".join(seen).encode("utf-8")).hexdigest(),
                  timeline_sha256=timeline.events.digest.hexdigest(), host_sha256=host.log.digest.hexdigest(),
                  dispatch_sha256=decisions.digest.hexdigest(), host_events=host.log.count,
                  timeline_events=timeline.events.count, initial_pending=initial_pending,
                  final_pending=timeline.pending_count, initial_heap_count=queued, heap_setup_s=init_elapsed,
                  event_wall_s=elapsed, memory_after_heap_init=heap_memory, memory_after_run=memory_snapshot())
    host.close()
    return result


def parity_probe():
    absolute_rows = [
        {"request_id": "a", "arrival_time_s": 0, "gateway_id": "g"},
        {"request_id": "b", "arrival_time_s": 0, "gateway_id": "g"},
        {"request_id": "c", "arrival_time_s": Time.from_ticks(17), "gateway_id": "g"},
        {"request_id": "d", "arrival_time_s": Time.from_ticks(17), "gateway_id": "g"},
        {"request_id": "e", "arrival_time_s": Time.from_ticks(18), "gateway_id": "g"},
        {"request_id": "f", "arrival_time_s": 0.25, "gateway_id": "g"},
        {"request_id": "g", "arrival_time_s": 1.0, "gateway_id": "g"},
    ]
    byid = {row["request_id"]: row for row in absolute_rows}
    retained = {}
    for end in (0., Time.from_ticks(17), 0.5, 1.0):
        before_host, before_timeline = host_and_timeline(end)
        after_host, after_timeline = host_and_timeline(end)
        before = dispatch_arrivals(before_host, before_timeline, absolute_rows, byid, paged=False)
        after = dispatch_arrivals(after_host, after_timeline, absolute_rows, byid, paged=True)
        fields = ("arrivals", "trace_ids_sha256", "timeline_sha256", "host_sha256", "dispatch_sha256", "host_events",
                  "timeline_events", "initial_pending", "final_pending")
        assert all(before[f] == after[f] for f in fields), (end, before, after)
        retained[str(end)] = dict(before_heap=before["initial_heap_count"], after_heap=after["initial_heap_count"],
                                  **{key: before[key] for key in fields})
    return retained


def eager_source(trace, offset, cutoff, gateways):
    rows = []
    with trace.open(encoding="utf-8-sig") as stream:
        for text in stream:
            if not text.strip():
                continue
            row = json.loads(text)
            at = row["arrival_time_s"]
            if offset <= at < offset + cutoff:
                row.update(original_arrival_time_s=at, arrival_time_s=at - offset)
                gateway = row["gateway_id"]
                row.update(original_gateway=gateway, effective_gateway=gateways.get(gateway, gateway))
                rows.append(row)
    rows.sort(key=lambda r: (r["arrival_time_s"], r["request_id"]))
    byid = {row["request_id"]: row for row in rows}
    assert len(rows) == len(byid)
    with trace.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return rows, byid, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--mode", choices=("eager", "paged", "indexed"), default="indexed")
    parser.add_argument("--offset", type=float, default=0)
    parser.add_argument("--cutoff", type=float, default=86400)
    parser.add_argument("--probe-span", type=float, default=120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"parity": parity_probe()}
    if args.trace:
        mappings = {"gw_london": "gw_london_alias"}
        started = perf_counter()
        if args.mode == "indexed":
            rows = IndexedArrivalTrace(args.trace, offset=args.offset, cutoff=args.cutoff, absolute=True,
                                       gateway_mapping=mappings)
            byid, digest = rows.byid, rows.trace_sha256
        else:
            rows, byid, digest = eager_source(args.trace, args.offset, args.cutoff, mappings)
        report.update(mode=args.mode, source_rows=len(rows), trace_sha256=digest,
                      source_init_s=perf_counter() - started, memory_after_source_init=memory_snapshot())
        host, timeline = host_and_timeline(args.probe_span)
        report["full_day"] = dispatch_arrivals(host, timeline, rows, byid, paged=args.mode != "eager")
        if args.mode == "indexed":
            rows.close()
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "parity"}), flush=True)


if __name__ == "__main__":
    main()
