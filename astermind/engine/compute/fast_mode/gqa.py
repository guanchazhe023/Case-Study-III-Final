"""Cell-local Fast service for the packed, causal FA3 GQA main kernel."""
from dataclasses import dataclass, field, replace
from math import isfinite

from src.kernel.kernel_spec import KernelKind
from src.kernel.predictors import flash_attn as fa


@dataclass(slots=True)
class SplitService:
    """Rebuild the native FA3 launch pair without rebuilding transformer layers."""
    spec: object
    page: int | None
    splits: int
    groups: dict
    last: tuple = ()
    prices: tuple = ()
    retained_fill: bool = False
    kv_tile: int = 0
    single_panels: dict = field(default_factory=dict)
    prompt_prices: dict = field(default_factory=dict)

    def _panel(self):
        # Bound the price of a single query by the launch's actual KV
        # partition. Multi-row launches can change their complete schedule
        # when just one request moves and cannot share this table.
        return min(self.kv_tile, 128)

    def remaining(self, inputs):
        """Bound movement from the actual priced rows, never from a hit.

        Changing the panel count of even one concurrent row can reshuffle
        all split CTAs. Keep every row in its measured panel for a multi-row
        Decode, regardless of the coarser program lookup key.
        """
        if not self.last or len(self.last) != len(inputs):
            return -1
        multi = len(inputs) > 1
        if multi and self.kv_tile <= 0:
            return -1
        span = 1023
        for (q, k, prompt), v in zip(inputs, self.last, strict=True):
            if prompt or q != 1:
                return -1
            end = v + min(1023, v//8)
            if multi:
                if k < v:
                    return -1
                end = min(end, v + self.kv_tile-1-v % self.kv_tile, v + min(32, v//32))
            else:
                tile = self._panel()
                if k < v and (not tile or k//tile != v//tile):
                    return -1
                if tile:
                    end = max(end, v + tile-1-v % tile)
            span = min(span, end-k)
        return span

    def evaluate(self, inputs, execution, *, witness=False):
        single = (self.spec.variant == "decode" and len(inputs) == 1
                  and inputs[0][0] == 1 and not inputs[0][2])
        if single and not witness and self.single_panels:
            k = inputs[0][1]
            tile = self._panel()
            item = self.single_panels.get((tile, k//tile)) if tile else None
            if item is not None:
                self.last, self.prices, self.kv_tile = item
                execution.fast_plans.stats["gqa_single_panel_hits"] += 1
                return self.prices
        # Keep a single measured Decode window per Cell template. Refresh
        # after a small KV advance, never slide relative to a projected point.
        if (self.remaining(inputs) >= 0 and all(k-v <= min(32, v//32)
                for (_, k, _), v in zip(inputs, self.last, strict=True))):
            return self.prices
        spec = self.spec
        device = execution.hardware_by_id[spec.hardware_id]
        q = tuple(n for n, _, _ in inputs)
        kv = tuple(n+k for n, k, _ in inputs)
        prompt_key = None
        if spec.variant == "prefill" and not witness and len(inputs) == 1:
            prompt_key = q, kv
            if prompt_key in self.prompt_prices:
                execution.fast_plans.stats["gqa_exact_prompt_hits"] += 1
                return self.prompt_prices[prompt_key]
        if self.retained_fill and _long_prompt(q, kv, spec.launch.tiling.tile_shape):
            # Long prompts need the calibrated panel service. Avoid
            # expanding every CTA of a short-query seed at a new length.
            return None
        attrs = dict(spec.attributes, q_lens=q, kv_lens=kv)
        shape = dict(spec.shape, batch=len(q), q_len=max(q), kv_len=max(kv))
        try:
            parts = device.fa3_gqa_forward_specs(
                shape, spec.dtype, attrs, page_size=self.page, num_splits=self.splits,
                scheduler_metadata_precomputed=True)
            if self.retained_fill:
                # The one-INT32 metadata reset still has its original DAG
                # position and price. It is not a second attention launch.
                if len(parts) != 2 or not _constant_fill(parts[-1]):
                    return None
                parts = parts[:-1]
            if tuple((p.variant, p.launch.algorithm) for p in parts) != tuple(self.groups):
                return None
            predict = fa._fa3_gqa_observed_prediction
            if not witness:
                from .fa3_stages import stages_for
                predict = stages_for(execution).predict
            values = tuple(predict(p, device).t_total_s for p in parts)
        except (NotImplementedError, ValueError):
            return None
        if spec.variant == "decode" and all(not prompt for _, _, prompt in inputs):
            self.last = tuple(k for _, k, _ in inputs)
            self.prices = values
            tiling = parts[0].launch.tiling
            self.kv_tile = int(tiling.tile_shape.get("kv", 0)) if tiling is not None else 0
            if single and self.kv_tile:
                tile = self._panel()
                if len(self.single_panels) >= 256:
                    self.single_panels.pop(next(iter(self.single_panels)))
                self.single_panels[tile, self.last[0]//tile] = self.last, values, self.kv_tile
        if prompt_key is not None:
            if len(self.prompt_prices) >= 64:
                self.prompt_prices.pop(next(iter(self.prompt_prices)))
            self.prompt_prices[prompt_key] = values
        return values


def _constant_fill(spec):
    return (spec.kind is KernelKind.VECTOR and spec.variant == "elementwise"
            and spec.dtype == "int32" and spec.shape.get("element_count") == 1
            and spec.attributes.get("operation") == "fill"
            and spec.attributes.get("reads") == 0 and spec.attributes.get("writes") == 1)


def split_services(execution, calls, predictions, inputs, *, retain_fill=False):
    """Accept a source layout only when every slot agrees at the seed."""
    services = {}
    pending_fill = set()
    for i, call in enumerate(calls):
        spec = call.kernel_spec
        if pending_fill and call.rank in pending_fill:
            if not _constant_fill(spec):
                return ()
            pending_fill.remove(call.rank)
        if spec.kind is not KernelKind.FLASH_ATTN:
            continue
        if (spec.variant not in ("decode", "prefill", "combine") or spec.launch is None
                or call.memory_source is None or spec.anonymous_l2_dirty_bytes
                or spec.launch.algorithm not in (fa._FA3_GQA_OBSERVED_SPLIT_030_ALGORITHM,
                                                 fa._FA3_GQA_OBSERVED_030_ALGORITHM,
                                                 fa._FA3_GQA_COMBINE_030_ALGORITHM)
                or spec.attributes.get("q_lens") != tuple(q for q,_,_ in inputs)
                or spec.attributes.get("kv_lens") != tuple(q+k for q,k,_ in inputs)):
            return ()
        src = call.memory_source.attributes
        if "fa3_gqa_num_splits" not in src or "fa3_gqa_page_size" not in src:
            return ()
        key = (spec.hardware_id, spec.dtype, spec.shape["num_query_heads"], spec.shape["num_kv_heads"],
               spec.shape["head_dim"], src["fa3_gqa_page_size"], src["fa3_gqa_num_splits"])
        if key not in services:
            if spec.variant == "combine":
                return ()
            services[key] = SplitService(spec, *key[-2:], {})
        if (retain_fill and spec.variant == "prefill"
                and spec.launch.algorithm == fa._FA3_GQA_OBSERVED_030_ALGORITHM):
            # TP ranks can be interleaved in the full instruction stream.
            pending_fill.add(call.rank)
            services[key].retained_fill = True
        services[key].groups.setdefault((spec.variant, spec.launch.algorithm), []).append(i)
    if pending_fill:
        return ()
    for service in services.values():
        costs = service.evaluate(inputs, execution, witness=True)
        if costs is None:
            return ()
        for cost, indices in zip(costs, service.groups.values(), strict=True):
            if any(cost != predictions[calls[i].call_id].t_total_s for i in indices):
                return ()
    return tuple(services.values())


@dataclass(frozen=True, slots=True)
class PanelService:
    setup: float
    panel: float
    startup: float
    page_size: int | None
    unique: dict = field(default_factory=dict, compare=False)

    @classmethod
    def calibrate(cls, spec, device, page_size):
        """Measure two single-wave critical paths with the native predictor.

        Vary only prefix length. One wave isolates a CTA's fixed work and
        steady-state panel cost from the scheduling of subsequent waves.
        No request, predicted batch duration or hardware timing is supplied.
        """
        tile = spec.launch.tiling.tile_shape
        bm, bn = tile["q"], tile["kv"]
        heads, kv_heads = spec.shape["num_query_heads"], spec.shape["num_kv_heads"]
        ratio = heads // kv_heads
        workers = min(spec.launch.grid_size, int(device.num_compute_units))
        q = (workers // kv_heads) * bm // ratio
        if q <= 1 or q > 32*bn:
            return None
        first = max(8, (q + bn - 1)//bn + 1)
        samples = []
        for panels in (first, first + 8):
            kv = panels * bn
            shape = dict(spec.shape, batch=1, q_len=q, kv_len=kv)
            attrs = dict(spec.attributes, q_lens=(q,), kv_lens=(kv,))
            main = device.fa3_gqa_forward_specs(
                shape, spec.dtype, attrs, page_size=page_size, num_splits=1,
                scheduler_metadata_precomputed=True)[0]
            if main.launch != spec.launch or main.variant != spec.variant:
                return None
            groups = fa._fa3_gqa_observed_prediction(main, device).t_per_group
            if "fa3_gqa_initial_metadata" not in groups:
                return None
            samples.append(groups["fa3_gqa_stage_chain"])
        panel = (samples[1] - samples[0])/8
        startup = groups["fa3_gqa_initial_metadata"] + (device.dram_latency_ns-device.l2_latency_ns)*1e-9
        setup = samples[0] - first*panel - startup
        if not all(isfinite(v) and v > 0 for v in (panel, setup, startup)):
            return None
        return cls(setup, panel, startup, page_size)

    def _unique_cost(self, spec, device, producers):
        """Calibrate one packed Q tile per row at the current wave occupancy.

        These readers stream KV from DRAM even when a different request
        in the same launch has enough Q tiles to reuse its own KV via L2.
        """
        tile = spec.launch.tiling.tile_shape
        heads = spec.shape["num_kv_heads"]
        q = tile["q"] * heads // spec.shape["num_query_heads"]
        count = max(1, producers // heads)
        if q <= 1:
            return None
        if count not in self.unique:
            samples = []
            try:
                for n in (8, 16):
                    kv = n * tile["kv"]
                    shape = dict(spec.shape, batch=count, q_len=q, kv_len=kv)
                    attrs = dict(spec.attributes, q_lens=(q,)*count, kv_lens=(kv,)*count)
                    main = device.fa3_gqa_forward_specs(
                        shape, spec.dtype, attrs, page_size=self.page_size, num_splits=1,
                        scheduler_metadata_precomputed=True)[0]
                    if main.launch != spec.launch or main.variant != spec.variant:
                        self.unique[count] = None
                        return None
                    groups = fa._fa3_gqa_observed_prediction(main, device).t_per_group
                    samples.append(groups["fa3_gqa_stage_chain"])
            except (ValueError, NotImplementedError):
                self.unique[count] = None
                return None
            panel = (samples[1]-samples[0])/8
            setup = samples[0]-8*panel
            self.unique[count] = ((setup, panel) if isfinite(setup) and setup > 0
                                  and isfinite(panel) and panel > 0 else None)
        return self.unique[count]

    def predict(self, spec, device):
        # Keep actual causal bounds, GQA packing, per-request KV, tile order,
        # launch geometry and memory floors. Only replace the inner pipeline.
        work = fa._fa3_gqa_observed_work(spec, device)
        fa._validate_fa3_gqa_public_operands(spec, device, work)
        active = min(spec.launch.grid_size, int(device.num_compute_units))
        costs = [self.setup + n*self.panel for n in work["blocks"]]
        q, kv = spec.attributes["q_lens"], spec.attributes["kv_lens"]
        heads, kv_heads = spec.shape["num_query_heads"], spec.shape["num_kv_heads"]
        tile = spec.launch.tiling.tile_shape
        single = tuple(n * (heads // kv_heads) <= tile["q"] for n in q)
        prefixes = None
        if any(single):
            service = self._unique_cost(spec, device, sum(n > 0 for n in work["blocks"][:active]))
            if service is not None:
                tasks = fa._fa3_gqa_source_tasks(
                    q, kv, heads=heads, kv_heads=kv_heads, block_m=tile["q"], block_n=tile["kv"],
                    head_dim=spec.shape["head_dim"], splits=work["splits"], causal=max(q) > 1)
                prefixes = [self.startup] * len(costs)
                for i, task in enumerate(tasks):
                    if single[task.batch_index]:
                        costs[i] = service[0] + service[1] * task.panel_count
                        prefixes[i] = 0.
        chain = max(t for t, _ in fa._fa3_list_schedule(costs, active, first_read_prefix_costs=prefixes))
        if prefixes is None:
            chain += self.startup

        def capacity(role):
            return device.resource_by_role(role).effective_capacity(
                active, sm_freq_hz=device.nominal_sm_freq_hz, dram_freq_hz=device.nominal_dram_freq_hz)

        cold = device.dram_latency_ns * 1e-9
        groups = {"fa3_gqa_stage_chain": chain,
                  "fa3_gqa_l2_tile_reads": work["logical_l2_read_bytes"]/capacity("l2_cache"),
                  "fa3_gqa_compulsory_dram": (work["minimum_physical_read_bytes"] +
                                              work["write_bytes"])/capacity("dram")}
        time = max(chain, cold + max(groups["fa3_gqa_l2_tile_reads"], groups["fa3_gqa_compulsory_dram"]))
        parameter = fa._fa3_gqa_parameter_read_service(spec, device, work, active)
        if parameter is not None:
            groups["fa3_gqa_parameter_read_service"] = parameter
            time += parameter
        result = fa._fa3_kernel_prediction(spec, device, time, groups, max(groups, key=groups.get))
        return replace(result, diagnostics=replace(result.diagnostics,
            limitations=result.diagnostics.limitations + ("fast_gqa_calibrated_cta_panel_service",)))


def _long_prompt(q_lens, kv_lens, tile):
    # A long Decode row alongside a short prompt cannot calibrate the
    # startup-dominated, often single-reader Decode tasks as a Prefill.
    return any(q > 1 and kv >= 16*tile["kv"] for q, kv in zip(q_lens, kv_lens, strict=True))


def panel_service(services, stats, spec, device, source):
    """Admit only compatible main launches. Split/combine keep native pricing."""
    if (spec.kind is not KernelKind.FLASH_ATTN or spec.variant != "prefill"
            or spec.launch.algorithm != fa._FA3_GQA_OBSERVED_030_ALGORITHM
            or not spec.attributes.get("causal") or spec.launch.tiling.num_kv_splits != 1
            or spec.anonymous_l2_dirty_bytes or spec.l2_execution_context.same_program_operand_replays
            or source is None):
        return None
    tile = spec.launch.tiling.tile_shape
    if not _long_prompt(spec.attributes["q_lens"], spec.attributes["kv_lens"], tile):
        return None
    page = source.attributes.get("fa3_gqa_page_size")
    key = (device.hardware_id, spec.dtype, spec.shape["num_query_heads"], spec.shape["num_kv_heads"],
           spec.shape["head_dim"], spec.attributes["kv_layout"], page, tile["q"], tile["kv"],
           spec.launch.algorithm, spec.launch.grid, spec.launch.block)
    if key not in services:
        try:
            service = PanelService.calibrate(spec, device, page)
        except (ValueError, NotImplementedError):
            # A valid actual launch need not admit single-wave calibration.
            service = None
        services[key] = service
        stats["gqa_calibrations" if service else "gqa_calibration_fallbacks"] += 1
    return services[key]


@dataclass(slots=True)
class PackedAttention:
    """Rebind an existing unsplit GQA slot to actual per-request lengths."""
    service: PanelService
    spec: object
    page: int | None
    splits: int

    def seconds(self, inputs, device):
        queries = tuple(q for q, _, _ in inputs)
        contexts = tuple(q+k for q, k, _ in inputs)
        spec = self.spec
        if not _long_prompt(queries, contexts, spec.launch.tiling.tile_shape):
            return None
        attrs = dict(spec.attributes, q_lens=queries, kv_lens=contexts)
        shape = dict(spec.shape, batch=len(inputs), q_len=max(queries), kv_len=max(contexts))
        try:
            main = device.fa3_gqa_forward_specs(
                shape, spec.dtype, attrs, page_size=self.page, num_splits=self.splits,
                scheduler_metadata_precomputed=True)[0]
        except (NotImplementedError, ValueError):
            return None
        if main.launch != spec.launch or main.variant != spec.variant:
            return None
        return self.service.predict(main, device).t_total_s
