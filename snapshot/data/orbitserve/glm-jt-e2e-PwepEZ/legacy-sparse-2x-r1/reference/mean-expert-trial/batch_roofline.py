"""Experimental GLM-5.2 BF16 / H200 / TP8 PP4 batch predictor."""

from collections import OrderedDict
from dataclasses import dataclass
from math import expm1, log1p
from pathlib import Path
import json
from time import perf_counter
from types import MethodType


TP = 8
BF16 = 2
H200_DENSE_FLOPS = 989.4e12
H200_HBM_BPS = 4.8e12


@dataclass(frozen=True)
class Parameters:
    tensor_efficiency: float = 0.30
    hbm_efficiency: float = 0.75
    residual_layer_s: float = 0.0
    force_sparse_mqa: bool = False


@dataclass(frozen=True)
class Batch:
    tokens: int
    request_count: int
    stage_compute_s: tuple[float, ...]


def causal_pairs(query, history, cap=None):
    """Sum positions seen by each new causal query, optionally after top-k."""
    varying = query if cap is None else min(query, max(0, cap - history))
    total = varying * history + varying * (varying + 1) // 2
    return total if cap is None else total + (query - varying) * cap


class Predictor:
    def __init__(self, model, layer_ranges, parameters=Parameters()):
        self.model = model
        self.ranges = layer_ranges
        self.parameters = parameters
        if not (0 < parameters.tensor_efficiency <= 1 and 0 < parameters.hbm_efficiency <= 1
                and parameters.residual_layer_s >= 0):
            raise ValueError("Invalid effective hardware parameters")
        if (model["model_type"] != "glm_moe_dsa" or model["dtype"] != "bfloat16"
                or len(layer_ranges) != 4 or sum(b - a for a, b in layer_ranges) != 78):
            raise ValueError("Only the audited GLM-5.2 BF16 PP4 configuration is supported")
        self.stage_counts = tuple((sum(model["mlp_layer_types"][i] == "dense" for i in range(a, b)),
                                   sum(model["indexer_types"][i] == "full" for i in range(a, b)))
                                  for a, b in layer_ranges)

    def price_group(self, flops, hbm):
        p = self.parameters
        return max(flops / (H200_DENSE_FLOPS * p.tensor_efficiency),
                   hbm / (H200_HBM_BPS * p.hbm_efficiency))

    def predict(self, schedule):
        m = self.model
        hidden = m["hidden_size"]
        heads = m["num_attention_heads"] // TP
        latent, rope, nope, value = (m[k] for k in
            ("kv_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim"))
        q_rank = m["q_lora_rank"]
        n = schedule.token_count
        requests = schedule.requests
        if (not requests or n <= 0 or n != sum(r.scheduled_tokens for r in requests)
                or any(r.phase not in ("prefill", "decode") or r.scheduled_tokens <= 0
                       or r.computed_tokens < 0 or r.data_parallel_rank != 0 or r.mtp_proposed_tokens
                       for r in requests)):
            raise ValueError("Unsupported or inconsistent Roofline schedule")

        dense_pairs = sparse_pairs = index_pairs = dense_rows = 0
        for row in requests:
            q, h = row.scheduled_tokens, row.computed_tokens
            visible = causal_pairs(q, h)
            index_pairs += visible
            # Source uses fresh dense prefill within top-k and sparse MLA for decode.
            if not self.parameters.force_sparse_mqa and row.phase == "prefill" and h == 0 and q <= m["index_topk"]:
                dense_pairs += visible
                dense_rows += q
            else:
                sparse_pairs += causal_pairs(q, h, m["index_topk"])

        def linear(weight_params, rows, extra_bytes=0, active_params=None):
            if active_params is None:
                active_params = weight_params
            # One projection-group pass over its selected weights. Activation
            # traffic is included separately where explicitly known.
            return self.price_group(2 * active_params * rows, BF16 * weight_params + extra_bytes)

        qkv = hidden * (q_rank + latent + rope) + q_rank * heads * (nope + rope)
        output_projection = heads * value * hidden
        absorb = heads * nope * latent
        value_up = heads * latent * value
        projections = linear(qkv + output_projection + absorb, n, 4 * n * hidden * BF16)
        if n > dense_rows:
            projections += linear(value_up, n - dense_rows)
        if dense_rows:
            projections += linear(heads * latent * (nope + value), dense_rows)
            if n > dense_rows:
                projections += linear(absorb, n - dense_rows)

        sparse_flops = 2 * sparse_pairs * heads * (2 * latent + rope)
        dense_flops = 2 * dense_pairs * heads * (nope + rope + value)
        # Sparse selected latent/rope elements read per query; dense path
        # admits tiled reuse within a request and reads projected K/V once.
        attention = self.price_group(sparse_flops, BF16 * sparse_pairs * (latent + rope))
        attention += self.price_group(dense_flops, BF16 * dense_rows * heads * (nope + rope + value))
        kv_write = self.price_group(0, BF16 * n * (latent + rope))
        index_dim, index_heads = m["index_head_dim"], m["index_n_heads"]
        index_projection = linear(hidden * (index_dim + index_heads) + q_rank * index_heads * index_dim, n)
        # Replicated FP8 key plus one float32 scale; index score creation is
        # represented as q×context work. Scratch/sort is part of the residual.
        index_time = index_projection + self.price_group(2 * index_pairs * index_heads * index_dim,
                                                        index_pairs * (index_dim + 4))
        dense_ffn = linear(3 * hidden * m["intermediate_size"] // TP, n)
        experts, active = m["n_routed_experts"], m["num_experts_per_tok"]
        distinct = -experts * expm1(n * log1p(-active / experts))
        expert_shard = 3 * hidden * m["moe_intermediate_size"] // TP
        shared = m["n_shared_experts"]
        moe = linear(hidden * experts, n) + linear(expert_shard * (shared + distinct), n,
                                                   active_params=expert_shard * (shared + active))
        common = projections + attention + kv_write + self.parameters.residual_layer_s
        times = []
        for (a, b), (dense, full_index) in zip(self.ranges, self.stage_counts, strict=True):
            times.append((b - a) * common + dense * dense_ffn + (b - a - dense) * moe + full_index * index_time)
        vocab_shard = ((m["vocab_size"] + 63) // 64 * 64) // TP
        times[-1] += linear(hidden * vocab_shard, len(requests))
        return Batch(n, len(requests), tuple(times))


class Communication:
    """Priced with the existing Comm planner, in a fixed exclusive Cell."""

    def __init__(self, executor, runtime, predictor, *, reuse_intra=False, verify_intra=False):
        self.executor = executor
        self.runtime = runtime
        self.predictor = predictor
        self.cache = OrderedDict()
        self.reuse_intra = reuse_intra
        self.verify_intra = verify_intra
        self.operation_cache = OrderedDict()
        self.frame = None
        self.policy_snapshot = None
        self.stats = dict(misses=0, reused=0, verified=0)

    def price(self, batch, pool_name):
        from astermind.engine.clock import Time
        from astermind.engine.comm.operator import CommunicationOperator
        from astermind.engine.comm.path_budget import path_budget
        from astermind.engine.comm.planner import plan_communication
        from astermind.engine.comm.intra_topology import p2p_ns
        from astermind.engine.comm.intra_hierarchy import classify_participants
        from astermind.engine.comm.native_intra import native_enabled

        rt, ex = self.runtime, self.executor
        if native_enabled(rt.policy, ex.cell_id):
            raise ValueError("Roofline prototype requires the verified Cell communication surrogate")
        net = rt.network.host.net
        if (net.physical is not None or len(net.environment_times) != 2 or net.calendars
                or net.disabled_device_links or net.failed_device_links or net.active_faults
                or rt.active or rt.tasks):
            raise ValueError("Roofline requires an exclusive, static Cell")
        routes = rt._refresh()
        if self.reuse_intra:
            snapshot = rt.policy.model_dump_json()
            if self.frame is not routes.frame or self.policy_snapshot != snapshot:
                self.cache.clear()
                self.operation_cache.clear()
                self.frame, self.policy_snapshot = routes.frame, snapshot
        groups = tuple(tuple(ex._device(pool_name, stage * TP + r) for r in range(TP)) for stage in range(4))
        key = (routes.frame.revision, groups, batch.tokens, batch.request_count)
        if key in self.cache and not self.verify_intra:
            self.cache.move_to_end(key)
            return self.cache[key]

        def estimate(name, participants, size, semantics, label):
            # The audited runner accepts only the byte-identical static Cell
            # scenario. Leave route feasibility at the trace boundary to Comm.
            eligible = (self.reuse_intra and 0 < size <= 16_384 * 6_144 * 2
                        and float(net.end_s - ex.loop.now_s) > 1.0)
            operation_key = (name, participants, size, semantics, label)
            cached = self.operation_cache.get(operation_key) if eligible else None
            if cached is not None:
                self.stats["reused"] += 1
                self.operation_cache.move_to_end(operation_key)
                if not self.verify_intra:
                    return cached
            task = CommunicationOperator(name, None, participants, size, semantics,
                                         reduction="sum" if name == "all_reduce" else None,
                                         cell_id=ex.cell_id, task_id=f"roofline:{label}")
            plan = plan_communication(rt.network, rt.policy, task, ex.loop.now_s, routes)

            def ticks(route, payload):
                path = route["path"]
                if not payload or path[0] == path[-1]:
                    return 0
                devices = routes.topology.devices
                if len({devices[d].satellite for d in path}) == 1:
                    if all(devices[d].kind == "gpu" for d in (path[0], path[-1])):
                        _, hierarchy, _, _ = classify_participants(routes.frame, (path[0], path[-1]))
                        return Time.from_ns(p2p_ns(routes, route, payload, hierarchy)).ticks
                    return Time.from_ns(8 * payload / route["bandwidth_gbps"] + route["latency_ns"]).ticks
                budget = path_budget(routes, route, payload, rt.policy)
                rate = min(rt.capacities[k] / v for k, v in budget["demand"].items() if v > 0)
                return (Time.from_ns(budget["startup"]).ticks + Time.from_ns(max(payload / rate, 1e-6)).ticks
                        + Time.from_ns(budget["tail"]).ticks)

            # Ring expansion repeats identical directional waves. Price each
            # distinct routed flow once; retain every original round barrier.
            per_flow = {}

            def reused_ticks(route, payload):
                key = (id(route), payload)
                if key not in per_flow:
                    per_flow[key] = ticks(route, payload)
                return per_flow[key]

            if not plan.waves:
                result = Time.from_ns(plan.estimate.duration_ns).ticks
            elif plan.local_runtime:
                from astermind.engine.comm.static_local import local_plan_ticks
                result = local_plan_ticks(plan, routes, rt.capacities,
                                          include_startup=name == 'send_recv')
            else:
                cost_fn = reused_ticks if eligible and not self.verify_intra else ticks
                result = sum(max((cost_fn(route, payload) for route, payload in wave), default=0)
                             for wave in plan.waves)
            if cached is not None:
                if result != cached:
                    raise AssertionError((name, size, participants, cached, result))
                self.stats["verified"] += 1
            elif eligible:
                self.operation_cache[operation_key] = result
                self.stats["misses"] += 1
                if len(self.operation_cache) > 4096:
                    self.operation_cache.popitem(last=False)
            return result

        m = self.predictor.model
        hidden_bytes = m["hidden_size"] * BF16 * batch.tokens
        initial = estimate("broadcast", groups[0], batch.tokens * 8, "payload", "input")
        stages = []
        links = []
        for stage, (a, b) in enumerate(self.predictor.ranges):
            group = groups[stage]
            reduce = estimate("all_reduce", group, hidden_bytes, "per_rank_input", f"tp{stage}")
            # First stage has an embedding reduce instead of its first input
            # reduce; final stage includes the last decoder's final reduce.
            communication = (2 * (b - a) + int(stage == 3)) * reduce
            if stage:
                gather = estimate("all_gather", group, hidden_bytes // TP, "per_rank_input", f"recv{stage}")
                communication += 2 * gather  # hidden_states and residual
            if stage == 3:
                vocab_shard = ((m["vocab_size"] + 63) // 64 * 64) // TP
                communication += estimate("all_gather", group, vocab_shard * BF16 * batch.request_count,
                                          "per_rank_input", "logits")
            stages.append(communication)
            if stage < 3:
                lane_cost = max(estimate("send_recv", (left, right), hidden_bytes // TP,
                                         "payload", f"pp{stage}-{lane}")
                                for lane, (left, right) in enumerate(zip(group, groups[stage + 1], strict=True)))
                links.append(2 * lane_cost)  # two tensor waves; lanes are independent
        cost = initial, tuple(stages), tuple(links)
        self.cache[key] = cost
        if len(self.cache) > 512:
            self.cache.popitem(last=False)
        return cost


def install(cell, runtime, model_path, *, residual_layer_s=None, calibration_path=None,
            reuse_intra=False, verify_intra=False, parameters=None):
    """Replace only local prepare and the experiment's private Cell timing."""
    from dataclasses import replace, asdict
    from types import SimpleNamespace
    from astermind.engine.clock import Time
    from src.serving.parallelism.pp import pipeline_layer_ranges_for_model

    ctx, ex = cell.execution, cell.batch_executor
    pool = ctx.deployment.worker_pools["main"]
    config = pool.parallel_plan.config
    if (pool.hardware_id != "nvidia_h200" or config.tensor_parallel_size != TP
            or config.pipeline_parallel_size != 4 or config.data_parallel_size != 1
            or config.sequence_parallel_size != 1 or config.enable_expert_parallel):
        raise ValueError("Unsupported Roofline deployment")
    model = json.loads(Path(model_path).read_text(encoding="utf-8-sig"))
    ranges = pipeline_layer_ranges_for_model(ctx.model, 4)
    parameters = parameters or Parameters()
    predictor = Predictor(model, ranges, parameters)
    comm = Communication(ex, runtime, predictor, reuse_intra=reuse_intra, verify_intra=verify_intra)
    calibration = None
    if residual_layer_s is None:
        if calibration_path is None:
            raise ValueError("Supply an explicit residual or an independent calibration batch")
        profiles = json.loads(Path(calibration_path).read_text())["profiles"]
        anchor = next(row for row in profiles if row["features"] == [0, 1, 0, 1, 1384.0, 1384, 0.0, 0])
        request = SimpleNamespace(phase="decode", computed_tokens=1384, scheduled_tokens=1,
                                  data_parallel_rank=0, mtp_proposed_tokens=0)
        raw = predictor.predict(SimpleNamespace(token_count=1, requests=(request,)))
        _, stages, _ = comm.price(raw, "main")
        reference = sum(anchor["gaps"])
        model_local = sum(raw.stage_compute_s) + sum(stages) / 1e18
        residual_layer_s = max(0.0, reference - model_local) / model["num_hidden_layers"]
        calibration = dict(path=str(calibration_path), feature_order_value=anchor["features"],
                           native_local_s=reference, uncalibrated_local_s=model_local,
                           scope="stage compute and intra-Cell TP, excluding input broadcast and PP")
    predictor.parameters = replace(parameters, residual_layer_s=residual_layer_s)
    stats = dict(parameters=asdict(predictor.parameters), calibration=calibration, ranges=ranges,
                 predictor_s=0.0, communication_s=0.0, batches=[], intra_reuse=comm.stats)
    cell.batch_roofline_stats = stats

    def prepare(schedule, **_):
        start = perf_counter()
        try:
            return predictor.predict(schedule)
        finally:
            stats["predictor_s"] += perf_counter() - start

    def start(self, cell_id, step_id, components, execution, on_complete, *, token_count,
              pool_name="main", on_next_batch=None, replica_tokens=None, on_failure=None):
        if (execution is not ctx or not isinstance(components, Batch) or pool_name in self._active
                or token_count != components.tokens or replica_tokens != (token_count,)):
            raise ValueError("Invalid batch Roofline dispatch")
        started = perf_counter()
        initial, stages, links = comm.price(components, pool_name)
        stats["communication_s"] += perf_counter() - started
        compute = sum(Time(t).ticks for t in components.stage_compute_s)
        duration = initial + sum(stages) + sum(links) + compute
        if self.loop.now_s + Time.from_ticks(duration) >= runtime.network.host.net.end_s:
            raise ValueError("Roofline duration extends beyond the immutable network trace")
        stats["batches"].append(dict(step_id=step_id, tokens=token_count, requests=components.request_count,
                                    duration_s=duration / 1e18, compute_stage_s=components.stage_compute_s,
                                    tp_stage_s=[value / 1e18 for value in stages],
                                    pp_s=[value / 1e18 for value in links]))
        self._active.add(pool_name)

        def complete():
            self._active.remove(pool_name)
            self.records.append(dict(step_id=step_id, status="completed", calls=[], model="batch_roofline"))
            on_complete(self.loop.now_s)
            if self._on_batch_boundary:
                self._on_batch_boundary()
            if on_next_batch:
                on_next_batch()

        self.loop.schedule(self.loop.now_s + Time.from_ticks(duration), 1, "cell:roofline_complete", complete)

    ctx.prepare_step = prepare
    ex.start_batch = MethodType(start, ex)
    return predictor, comm, stats
