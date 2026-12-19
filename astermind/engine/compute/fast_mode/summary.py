"""Opt-in Fast reporting for long offline jobs. No sampling of simulated work."""

from collections import Counter
from astermind.engine.record_store import CompressedRecords


class _PackedTickTrace(CompressedRecords):
    """Same timestamps as TickTrace, with sealed offline rows stored in chunks."""

    def __init__(self, loop):
        super().__init__(chunk_size=1024)
        self.loop = loop

    def append(self, row):
        self._append_stamped(dict(row, time_ticks=str(self.loop.now_s.ticks)))


class _CountOnly(list):
    """Output-only sink. Expose no fabricated rows in the regular result."""

    def __init__(self, observe=None):
        super().__init__()
        self.count = 0
        self.observe = observe

    def append(self, row):
        self.count += 1
        if self.observe is not None:
            self.observe(row)


def count_step(step, tokens, hits, content, counts):
    for request in step.schedule.requests:
        tokens[request.phase] += request.input_tokens + request.output_tokens
        if request.scheduler_prefix_hit_tokens:
            hits[request.request_id] += request.scheduler_prefix_hit_tokens
        if request.content_prefix_hit_tokens:
            content[request.request_id] += request.content_prefix_hit_tokens
    counts["preemptions"] += len(step.schedule.preempted_request_ids)


class FastSummary:
    """Attach once before Simulation.run(); keep full request and transfer results.

    Per-batch/token histories are omitted. Optional compact_network also
    drops hop observers, retaining end-to-end paths. pair_steps optionally
    shares a transport round trip between adjacent native calls in the same
    callback. Both native snapshots and every scheduled batch still run.
    This result is unsuitable for timeline playback.
    """

    @classmethod
    def for_offline(cls, simulation, *, keep_hops=False, cache_estimates=False,
                    compress_trace=False):
        """Opt into request-level output. Never infer geometry or session semantics.

        Choose safe transport optimizations per Cell. Keep the original
        network path in deployments without an orbital reader. Set keep_hops
        for individual hop observations (still no operator/batch history).
        """
        if simulation.host.controller is not None:
            raise ValueError("offline summaries require no live controller")
        policy = simulation.network.communication_policy
        if compress_trace:
            from astermind.engine.comm.event_runtime import TickTrace
            if type(policy.trace) is not TickTrace or policy.trace:
                raise ValueError("Trace compression requires an empty native TickTrace")
        orbital = (getattr(policy, "static_timing", False)
                   and getattr(policy, "request_routes", None) is not None)
        summary = cls(simulation, compact_network=bool(orbital and not keep_hops),
                      compact_history=True, pair_steps=True, overlap_cells=True)
        if compress_trace:
            policy.trace = _PackedTickTrace(policy.trace.loop)
        if cache_estimates:
            for key, executor in simulation.executors.items():
                if hasattr(executor, "enable_estimate_cache"):
                    executor.enable_estimate_cache()
                    summary._caches[key] = executor._small_batch_cache
        return summary

    def __init__(self, simulation, *, on_step=None, compact_network=False, pair_steps=False, overlap_cells=False,
                 compact_history=False):
        if (simulation.config.compute_mode != "fast_mode" or simulation.config.migrations
                or simulation.loop.now_s or any(cell.deployment != "colocated"
                                               for cell in simulation.config.cells)):
            raise ValueError("summary requires a fresh colocated Fast simulation without migrations")
        if isinstance(simulation.outputs, _CountOnly) or simulation.outputs:
            raise ValueError("summary may only be attached once before execution")
        # Validate optional features before altering the simulation.
        if overlap_cells and (not pair_steps or on_step is not None or simulation.host.controller):
            raise ValueError("Cell overlap requires paired steps without live observers")
        if compact_network:
            policy = simulation.network.communication_policy
            if (simulation.host.controller is not None or not getattr(policy, "static_timing", False)
                    or getattr(policy, "request_routes", None) is None):
                raise ValueError("compact network requires offline orbital Fast transfers without a controller")
        self.compact_network = compact_network
        self.pair_steps = pair_steps
        self.compact_history = compact_history
        self.paired_cells = []
        if compact_history:
            stores = {cell.history_store for cell in simulation.cells.values()}
            if any(s.contexts or s.pending for s in stores):
                raise ValueError("compact histories require fresh stores")
            for store in stores:
                store.compact_history = True
        fence = None
        if overlap_cells:
            from .continuation import AdmissionFence
            physical = getattr(simulation.host.net, "physical", None)
            if (not getattr(simulation.host.net.spec, "faults", ())
                    and not getattr(getattr(physical, "spec", None), "faults", ())):
                fence = AdmissionFence(simulation.config.requests, simulation.host.end)
                simulation._admission_fence = fence
        self.overlap_cells = fence is not None
        if compact_network:
            policy.omit_hop_observers = True
            from astermind.builder.physical.snapshot_store import SnapshotSource
            from astermind.engine.comm.legacy_orbital_routes import OrbitalHopTimes
            reader = policy.request_routes.net
            if (type(reader) is SnapshotSource and reader.physical_attributes is not None
                    and not reader.spec.faults):
                policy.request_routes.hop_times = self.hop_times = OrbitalHopTimes(reader)
        if not simulation.host.controller:
            simulation.host.use_integer_keys()
        self.sinks = {}
        self.hit_tokens = Counter()
        self.content_hits = Counter()
        self.tokens = Counter()
        self.peak_bytes = Counter()
        self._caches = {}
        self._planes = {}
        self.counts = Counter()
        simulation._fast_summary = self
        self.on_step = on_step

        def bind(obj, attr, name, observe=None):
            if getattr(obj, attr):
                raise ValueError(f"cannot drop existing records for {name}")
            sink = _CountOnly(observe)
            self.sinks[name] = sink
            setattr(obj, attr, sink)

        def step(row):
            schedule = row["step"]["schedule"]
            for request in schedule["requests"]:
                self.tokens[request["phase"]] += request["input_tokens"] + request["output_tokens"]
                n = request["scheduler_prefix_hit_tokens"]
                if n:
                    self.hit_tokens[request["request_id"]] += n
                # Grouped / hybrid adapters publish actual content hits
                # separately. Never count a trace hint as a native hit.
                content = request["content_prefix_hit_tokens"]
                if content:
                    self.content_hits[request["request_id"]] += content
            self.counts["preemptions"] += len(schedule["preempted_request_ids"])
            if on_step is not None:
                on_step(row)

        def native_step(step):
            count_step(step, self.tokens, self.hit_tokens, self.content_hits, self.counts)

        def load(row):
            key = row["cell_id"]
            self.peak_bytes[key] = max(self.peak_bytes[key], row["kv_allocated_bytes"])

        def batch(row):
            self.counts["batches"] += 1
            self.counts[row["communication_pricing"]] += 1

        bind(simulation, "outputs", "produced_outputs")
        simulation.outputs.count_only = True
        bind(simulation.host, "log", "host_log")
        bind(simulation.loop, "events", "event_log")
        if overlap_cells and fence is not None:
            simulation.loop.events.count_only = True
            simulation._stream_arrivals = True
        for key, cell in simulation.cells.items():
            bind(cell, "steps", key + ".steps", step)
            bind(cell, "load_history", key + ".load_history", load)
            bind(simulation.executors[key], "records", key + ".batches", batch)
            if on_step is None:
                cell.steps.native_step = native_step
                from astermind.engine.simulation import Simulation
                if (type(simulation) is Simulation and simulation.config.output_delivery == "first_then_rest"
                        and cell._on_output == simulation._output and not simulation.host.controller
                        and cell.batch_executor._on_batch_complete is None):
                    cell._count_output_only = simulation
            cell.load_history.peak_bytes = self.peak_bytes
            plane = getattr(cell.backend, "_control_plane", None)
            if hasattr(plane, "cell_compute_pid"):
                self._planes[key] = plane
            if pair_steps and on_step is None:
                from src.serving.backend.vllm import VLLMBackend
                from src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess
                from astermind.engine.simulation import Simulation
                from .dp_session import SessionDataParallel
                if (type(simulation) is Simulation and cell._fast_session_storage
                        and type(cell.backend) is VLLMBackend
                        and type(plane) in (VLLM030SchedulerProcess, SessionDataParallel)
                        and simulation.config.output_delivery == "first_then_rest"
                        and not simulation.host.controller and cell._on_output == simulation._output
                        and cell.batch_executor._on_batch_complete is None):
                    if plane.enable_fast_transport() is not False:
                        self.paired_cells.append(key)
                        cell._native_fast_plan = True
                        cell._fast_pair = (plane, simulation.executor.boundary_listeners, self.counts)
                        if fence is not None:
                            cell.batch_executor._admission_fence = fence
                            cell.batch_executor._admission_cell = key
            if hasattr(plane, "omit_fast_record_history"):
                plane.omit_fast_record_history()

    def report(self):
        if hasattr(self, "hop_times"):
            self.counts["hop_hits"] = self.hop_times.hits
            self.counts["hop_misses"] = self.hop_times.misses
            self.counts["hop_boundary_fallbacks"] = self.hop_times.crossings
        extra = {}
        workers = {k: {"pid": p.cell_compute_pid, "batches": p.cell_batches,
                       "messages": dict(p.cell_messages)}
                   for k, p in self._planes.items() if p.cell_compute_pid is not None}
        if workers:
            extra["cell_compute"] = workers
        if self._caches:
            extra["estimate_cache"] = {k: c.cache_info()._asdict() for k, c in self._caches.items()}
        return dict(**extra, compact_network=self.compact_network, compact_history=self.compact_history,
                    paired_cells=list(self.paired_cells), overlap_cells=self.overlap_cells,
                    omitted_rows={k: v.count for k,v in self.sinks.items()},
                    counts=dict(self.counts), tokens=dict(self.tokens),
                    scheduler_hit_tokens=dict(self.hit_tokens),
                    content_hit_tokens=dict(self.content_hits), peak_kv_bytes=dict(self.peak_bytes))
