"""Final's H200 TP8 x PP2 K3 batch executor for a fixed two-satellite Cell."""

from collections import Counter, OrderedDict
from dataclasses import replace
from functools import lru_cache
from math import ceil
import os
from time import perf_counter
from types import SimpleNamespace

from astermind.engine.clock import Time
from astermind.engine.compute.fast_mode.executor import FastModeExecutor
from astermind.engine.compute.fast_mode.predictor import BF16, Row
from src.serving.parallelism.pp import pipeline_layer_ranges_for_model
from src.kernel.kernel_spec import KernelKind
from src.kernel.predictors.common import roofline_ns
from src.kernel.predictors.vector import kimi_k3_attention_residual_logical_work

from k3_tp_quotes import K3TPPPQuotePlan


def residual_groups(ranges, block_size):
    """Use the same per-layer pre/post operands as K3's traced decoder."""
    groups = []
    for start, stop in ranges:
        stage = Counter()
        for layer in range(start, stop):
            blocks = (layer + block_size - 1) // block_size
            boundary = layer % block_size == 0
            stage[blocks, boundary, start == 0 or layer != start, True] += 1
            stage[blocks + int(boundary), False, not boundary, True] += 1
        groups.append(stage)
    total_layers = ranges[-1][1]
    blocks = (total_layers + block_size - 1) // block_size
    groups[-1][blocks, False, True, False] += 1
    return tuple(groups)


class FinalK3Executor(FastModeExecutor):
    """Reuse deterministic quotes without bypassing the native Scheduler."""

    def __init__(self, *args, reuse=True, shared_quotes=None, decode_quotes=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.reuse = reuse
        self.cached_batch = lru_cache(maxsize=1024)(self._compute_batch)
        self.cached_residual = lru_cache(maxsize=256)(self._residual_seconds)
        self.cached_communication = OrderedDict()
        self.shared_quotes = shared_quotes
        self.decode_quotes = decode_quotes
        self.decode_quote_hits = 0
        self.decode_templates = {} if os.environ.get("ORBITServe_K3_DECODE_TEMPLATE") == "1" else None
        self.communication_hits = 0
        self.compute_quote_wall_s = 0.
        self.estimator_wall_s = {"compute": 0.0, "communication": 0.0}
        self.energy_runtime = None
        self.quote_frame = None

    def configure(self, execution, config):
        if (config.hardware_id, config.tensor_parallel_size, config.pipeline_parallel_size,
                config.data_parallel_size, config.enable_expert_parallel,
                config.fast_link_contention) != ("nvidia_h200", 8, 2, 1, False, False):
            raise ValueError("Final K3 requires H200 TP8 x PP2, DP1 and independent links")
        super().configure(execution, config)
        if self.predictor.family != "k3":
            raise ValueError("Final K3 executor requires the Kimi K3 model")
        if not self._fixed_cell():
            raise ValueError("Final K3 executor requires a fixed private Cell")
        self.pricing.program.input_transfers = ()
        if self.reuse:
            self.fixed = K3TPPPQuotePlan(self.pricing, direct_factory=self.fixed.direct_factory,
                                      fixed_cell=self._fixed_cell)
            # The averaged MoE rule and dense FFN depend on row counts here.
            self.predictor._ffn = lru_cache(maxsize=512)(self.predictor._ffn)
        self.initial_quote_frame = self._frame_identity()
        self.hardware_spec = execution.hardware_by_id["nvidia_h200"]
        self.ranges = pipeline_layer_ranges_for_model(execution.model, config.pipeline_parallel_size)
        self.residual_tasks = residual_groups(
            self.ranges, self.predictor.model["attn_res_block_size"])

    def _fixed_cell(self):
        network = self.comm.network.host.net
        return (network.physical is None and len(network.environment_times) == 2
                and not (network.calendars or network.active_faults
                         or network.failed_device_links or network.disabled_device_links
                         or self.comm.active or self.comm.tasks))

    def prepare_batch(self, step, source_prompt_lengths):
        start = perf_counter()
        rows = tuple(
            Row(row.phase, row.scheduled_tokens, row.computed_tokens, row.data_parallel_rank,
                int(row.phase == "decode" or row.computed_tokens + row.scheduled_tokens >= prompt))
            for row, prompt in zip(step.schedule.requests, source_prompt_lengths, strict=True)
        )
        if self.decode_quotes is not None and rows and all(
            row.phase == "decode" and row.query == row.logits == 1
            and row.replica == 0 and row.history >= 0 for row in rows
        ):
            result = self._quote_single_token_decode(rows)
        else:
            result = self.cached_batch(rows) if self.reuse else self._compute_batch(rows)
        self.compute_quote_wall_s = perf_counter() - start
        self.estimator_wall_s["compute"] += self.compute_quote_wall_s
        return result

    def _quote_single_token_decode(self, rows):
        # KDA, FFN, residual and output depend only on the token count. MLA
        # reads sum(history + 1) positions for these single-token queries.
        key = len(rows), sum(row.history for row in rows)
        result = self.decode_quotes.get(key)
        if result is not None:
            self.decode_quote_hits += 1
            self.decode_quotes.move_to_end(key)
            return replace(result, rows=rows)
        result = (self.cached_batch(rows) if self.decode_templates is None
                  else self._render_decode_quote(rows, *key))
        self.decode_quotes[key] = replace(result, rows=())
        if len(self.decode_quotes) > 65536:
            self.decode_quotes.popitem(last=False)
        return result

    def _render_decode_quote(self, rows, tokens, history):
        predictor = self.predictor
        entry = self.decode_templates.get(tokens)
        if entry is None:
            # KDA and the other components only depend on total tokens in a
            # batch of one-token decode rows. Use the current stock quote for
            # those values and keep its order of summation across layer kinds.
            quote = self.cached_batch(rows)
            kda = predictor.layer_formula(tokens, rows, "kda")[1]
            weights = tuple(tuple((predictor.attention_keys[kind] != "kda", count)
                                  for kind, count in stage.items()) for stage in predictor.stage_kinds)
            vocab = ceil(predictor.model["vocab_size"] / 64) * 64 // predictor.tp
            logits = predictor._linear(predictor.hidden * vocab, tokens, dtype=BF16)
            entry = replace(quote, rows=()), kda, weights, logits
            self.decode_templates[tokens] = entry
            return quote

        prototype, kda, weights, logits = entry
        latent = predictor.model["kv_lora_rank"]
        rope = predictor.model["qk_rope_head_dim"]
        visible = history + tokens
        # The MLA term counts the same causal pairs as the stock K3 formula.
        mla = predictor.hardware.roofline(2 * visible * predictor.local_heads * (2 * latent + rope),
                                          BF16 * visible * (latent + rope))
        stages = tuple(
            (projection, sum(count * (mla if is_mla else kda) for is_mla, count in layer_weights), index, ffn)
            for (projection, _, index, ffn), layer_weights in zip(prototype.stage_components, weights, strict=True)
        )
        times = [sum(stage) for stage in stages]
        times[-1] += logits
        return replace(prototype,
                       stage_components=stages, stage_compute_s=tuple(
                           value + residual for value, residual in zip(times, self.cached_residual(tokens), strict=True)),
                       rows=rows)

    def _start_batch(self, cell_id, step_id, components, execution, on_complete, *,
                     token_count, pool_name, on_next_batch, replica_tokens, state):
        super()._start_batch(cell_id, step_id, components, execution, on_complete,
                             token_count=token_count, pool_name=pool_name, on_next_batch=on_next_batch,
                             replica_tokens=replica_tokens, state=state)
        record = state["record"]
        self.estimator_wall_s["communication"] += record["communication_quote_wall_s"]
        if self.energy_runtime is not None:
            self.energy_runtime.launch_batch(cell_id, float(self.loop.now_s), components, record, self)

    def _publish_completed_batch(self, record, on_complete):
        record["compute_quote_wall_s"] = self.compute_quote_wall_s
        super()._publish_completed_batch(record, on_complete)

    def _compute_batch(self, rows):
        batch = self.predictor.estimate(rows)
        tokens = batch.replica_tokens[0]
        residual = self.cached_residual(tokens) if self.reuse else self._residual_seconds(tokens)
        return replace(batch, stage_compute_s=tuple(
            original + extra for original, extra in zip(batch.stage_compute_s, residual, strict=True)
        ))

    def _residual_seconds(self, tokens):
        shape = dict(rows=tokens, hidden=self.predictor.hidden)
        kernel = SimpleNamespace(
            kind=KernelKind.VECTOR, variant="kimi_k3_attn_res",
            execution_support="unsupported", launch=None, shape=shape, attributes=None,
        )
        seconds = {}
        totals = []
        for tasks in self.residual_tasks:
            total = 0.
            for key, occurrences in tasks.items():
                if key not in seconds:
                    blocks, write, delta, norm = key
                    kernel.attributes = dict(num_blocks=blocks, block_write_idx=0 if write else -1,
                                             has_delta=delta, apply_output_norm=norm)
                    work = kimi_k3_attention_residual_logical_work(kernel)
                    memory = sum(operand["bytes"] for operand in work["operands"])
                    seconds[key] = roofline_ns(work["demand"], self.hardware_spec, memory) / 1e9
                total += occurrences * seconds[key]
            totals.append(total)
        return tuple(totals)

    def _frame_identity(self):
        net = self.comm.network.host.net
        return net.revision, id(net.edges), id(net.link_frames), self.comm.policy

    def _price(self, components):
        net = self.comm.network.host.net
        if not self.reuse or not self._fixed_cell() or net.end_s - self.loop.now_s <= Time(1):
            return super()._price(components)
        frame = self._frame_identity()
        if self.quote_frame != frame:
            self.cached_communication.clear()
            self.quote_frame = frame
        # Fast Cells in one replay clone the same devices, directed links,
        # horizons and rank map. A topology or policy change disables sharing.
        selected = (self.shared_quotes if self.shared_quotes is not None
                    and frame == self.initial_quote_frame else self.cached_communication)
        key = components.replica_tokens, components.replica_logits
        if key in selected:
            self.communication_hits += 1
            selected.move_to_end(key)
            return selected[key]
        result = super()._price(components)
        selected[key] = result
        if len(selected) > 512:
            selected.popitem(last=False)
        return result
