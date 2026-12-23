"""Prompt-length projections inside a single Fast worker.

A sample describes a row layout, not a request or a completed batch.
Remote resizing normally requires two independent graphs. A validated
ring dominated by ISL processing can reuse one native local sample.
Logits keep their own row count. No route, rate or link completion time is retained.
"""
from collections import OrderedDict
from dataclasses import dataclass, replace
from hashlib import blake2b

from src.kernel.kernel_spec import KernelKind
from astermind.engine.clock import ticks
from .decode_widths import _local_price, _per_row, _resize, _row_service
from .geometry import _response, attention_pairs, row_region


def prompt_shape(step, key, execution):
    pool, rows, _, ids = key
    if ids is not None or not any(row[0] == "prefill" for row in rows):
        return None
    emitted = getattr(step, "generated_tokens", None)
    layout = []
    for request, (phase, rank, q, tile) in zip(step.schedule.requests, rows, strict=True):
        if phase == "prefill":
            if (request.computed_tokens or q < 2 or request.input_tokens != q or
                    emitted is None or emitted.get(request.request_id) != 1):
                return None
            # Group long inputs on 64-row boundaries or a quarter power-of-two interval,
            # whichever is larger. Preserve alignment and the per-query
            # ratio guard below, even for two rows in the same bucket.
            size = 1 << max(6, q.bit_length()-3)
            bucket = q.bit_length() if q < 128 else (q//size, size, q % 16 == 0)
        else:
            if phase != "decode" or q != 1:
                return None
            # Long contexts require a separate, verified MLA Decode formula.
            # Its physical KV length is bound on every lookup, not bucketed.
            if tile > 128 and not getattr(execution.model, "kv_lora_rank", None):
                return None
            bucket = 128 if tile <= 128 else "mla"
        layout.append((phase, rank, bucket))
    return pool, tuple(layout)


def _family(shape):
    """Collapse one homogeneous prompt run, preserving both decode flanks."""
    pool, layout = shape
    indices = [i for i, row in enumerate(layout) if row[0] == "prefill"]
    start, stop = indices[0], indices[-1]+1
    if any(row != layout[start] for row in layout[start:stop]):
        return None
    return pool, layout[:start+1] + layout[stop:]


def _nearby(a, b):
    # Above the first 128 rows a tile change can materially alter GEMM
    # occupancy. Limit even same-bucket projections to 12.5% there.
    lo, hi = sorted((a, b))
    return 8*hi <= 9*lo if hi >= 128 else 3*hi <= 4*lo


def _decode_lengths(schedule):
    return tuple(r.computed_tokens + 1 for r in schedule.requests if r.phase == "decode")


def _split_attention(schedule, calls, predictions, execution, contexts=()):
    """Validate both sides of an MLA mixed batch against its native calls."""
    from .decode_costs import DecodeMLA

    lengths = _decode_lengths(schedule)
    queries = tuple(r.scheduled_tokens for r in schedule.requests if r.phase == "prefill")
    groups = {}
    prefill = prefix = False
    for i, call in enumerate(calls):
        spec = call.kernel_spec
        if spec.kind is not KernelKind.FLASH_ATTN:
            if "kv_lens" in spec.attributes or "kv_len" in spec.shape:
                return ()
            continue
        kv = tuple(spec.attributes.get("kv_lens", ()))
        if spec.variant in ("combine", "split_combine") and contexts:
            # A split context launch has a separate reduction over the
            # output rows. The attention itself must still match below.
            if (tuple(spec.attributes.get("q_lens", ())) != queries or
                    kv != contexts or spec.attributes.get("causal", True)):
                return ()
            continue
        if spec.variant == "mla_prefill":
            if tuple(spec.attributes.get("q_lens", ())) != queries:
                return ()
            if spec.attributes.get("causal", True) and kv == queries:
                prefill = True
            elif not spec.attributes.get("causal", True) and any(contexts) and kv == contexts:
                prefix = True
            else:
                return ()
            continue
        if (spec.variant != "mla_decode" or kv != lengths or spec.anonymous_l2_dirty_bytes
                or execution.prediction_method not in ("midlayer", "roofline")):
            return ()
        native = predictions[call.call_id].t_total_s
        formula = DecodeMLA.build(spec, execution.hardware_by_id[spec.hardware_id], lengths, native)
        if formula is None:
            return ()
        key = spec.hardware_id, formula.heads, formula.qk, formula.width
        groups.setdefault(key, (formula, []))[1].append(i)
    if not prefill or prefix != any(contexts):
        return ()
    return tuple((formula, tuple(indices)) for formula, indices in groups.values())


def _work(schedule):
    """One (new tokens, locally computed tokens) pair per Prefill row."""
    return tuple((r.scheduled_tokens, r.computed_tokens)
                 for r in schedule.requests if r.phase == "prefill")


def _attention_work(rows):
    """Preserve the correlation of each query with its own prefix."""
    return (sum(q for q, _ in rows), sum(k for _, k in rows),
            sum(q*k for q, k in rows), sum(q*(q+1)//2 for q, _ in rows))


def _prefix_term(spec, rows, prompts, outputs, hardware, context):
    # A fused causal operator consumes Q*(Q+1)/2 + Q*K. Split attention
    # charges these two terms separately. Cached K expansion is linear in K.
    if spec.kind is KernelKind.FLASH_ATTN and spec.variant == "mla_prefill":
        return ("suffix_pairs" if spec.attributes.get("causal", True) else "prefix_pairs"), None
    if spec.kind is KernelKind.FLASH_ATTN and spec.variant in ("combine", "split_combine"):
        return "prompt", None
    if context:
        if spec.kind is KernelKind.GEMM and spec.shape.get("m") == context:
            term = _term(spec, context, context, outputs, hardware)
            return None if term is None else ("context", term[1])
        if spec.kind is KernelKind.VECTOR and spec.shape.get("rows") == context:
            return "context", None
    return _term(spec, rows, prompts, outputs, hardware)


def _payload(op, name, tokens, outputs):
    if op.operation == "all_gather":
        # The final vocabulary projection selects one row per request.
        # A pipeline receiver instead joins activation shards per token.
        if op.partition_bytes or op.traffic_matrix_bytes:
            return None
        if ":lm-head:" in name:
            unit = _per_row(op, outputs)
            return None if unit is None else (False, unit)
        if ":receive:" not in name:
            return None
    unit = _per_row(op, tokens)
    return None if unit is None else (True, unit)


def _term(spec, rows, prompts, outputs, hardware):
    if spec.kind is KernelKind.GEMM:
        m = spec.shape.get("m")
        # The single-output GEMV is independent of prompt length. It
        # cannot match a multi-output GEMM in the width signature.
        if m == rows-prompts:
            return "decode", None
        if m == outputs == 1 and spec.variant == "gemv":
            return "fixed", None
        if m not in (rows, prompts, outputs):
            return None
        response = _response(spec, hardware, m)
        if response is None:
            k, n = spec.shape.get("k"), spec.shape.get("n")
            if not k or not n or spec.variant not in ("gemm", "batched_gemm"):
                return None
            response = 0, n*k, k+n
        axis = "output" if m == outputs else ("total" if m == rows else "prompt")
        return axis, response
    if spec.kind is KernelKind.FLASH_ATTN:
        if spec.variant in ("decode", "mla_decode", "combine", "split_combine"):
            return "fixed", None
        if spec.variant not in ("prefill", "mla_prefill"):
            return None
        return "pairs", None
    if spec.kind in (KernelKind.KV_CACHE, KernelKind.VECTOR):
        if (spec.variant or "").startswith("vllm_"):
            return "fixed", None
        if spec.launch is not None and rows <= 128:
            return "fixed", None
        if spec.shape.get("batch") == outputs:
            return "output", None
        return "total", None
    return None


@dataclass(slots=True)
class PromptSample:
    graph: object
    prices: tuple
    rows: int
    prompts: int
    queries: tuple
    pairs: int
    terms: tuple
    experts: tuple
    local: tuple
    wire: tuple
    signature: bytes
    decode: tuple = ()
    work: tuple = ()

    def compatible(self, other):
        return (self.rows != other.rows and self.signature == other.signature
                and self.wire == other.wire and self.local == other.local
                and self.graph.remote == other.graph.remote and self.graph.edges == other.graph.edges)

    def project(self, execution, schedule, counts, *, unchanged=False, template=None, resize_decode=False):
        total = schedule.token_count
        decode_rows = self.rows - self.prompts
        if not self.work and not decode_rows and row_region(total) != row_region(self.rows):
            return None
        outputs = len(schedule.requests)
        lengths = _decode_lengths(schedule) if self.decode else ()
        if self.decode and len(lengths) != decode_rows and template is None and not resize_decode:
            return None
        if not self.decode and any(r.phase == "decode" and r.computed_tokens >= 128 for r in schedule.requests):
            return None
        current_decode = len(lengths) if self.decode else decode_rows
        axes = {"total": (self.rows, total), "prompt": (self.prompts, total-current_decode),
                "decode": (decode_rows, current_decode),
                "output": (len(self.queries)+decode_rows, outputs),
                "pairs": (self.pairs, attention_pairs(schedule) - sum(lengths))}
        if self.work:
            old = _attention_work(self.work)
            new = _attention_work(_work(schedule))
            axes.update(context=(old[1], new[1]), prefix_pairs=(old[2], new[2]),
                        suffix_pairs=(old[3], new[3]))
        graph = self.graph
        clock = ticks if graph.remote else float
        prices = list(self.prices)
        for formula, positions in self.decode:
            if current_decode != decode_rows:
                formula = replace(formula, queries=current_decode)
            service = clock(formula.seconds(lengths))
            for i in positions:
                prices[i] = service
        if template is not None:
            template.bind(axes, prices)
        for (axis, response, launch, service), positions in (() if unchanged or template else self.terms):
            old, new = axes[axis]
            if old == new:
                continue
            if response:
                compute, weights, activation = response
                old = max(old*compute, weights+old*activation)
                new = max(new*compute, weights+new*activation)
            value = clock(launch + service * new / old)
            for i in positions:
                prices[i] = value
        for stage, formula, positions in self.experts:
            # Reuse current native routing draws, including empty experts.
            resized = formula if total == self.rows else _resize(formula, total, self.rows)
            if stage >= len(counts) or sum(counts[stage]) != resized.rows:
                return None
            value = clock(resized.seconds(counts[stage]))
            for i in positions:
                prices[i] = value
        if unchanged:
            return graph, tuple(prices)
        for hw, unit, variable, positions in self.local:
            value = _local_price(execution, hw, unit, total if variable else outputs, graph.remote)
            if value is None:
                return None
            for i in positions:
                prices[i] = value
        if graph.remote:
            wire = tuple((*fields, replace(unit, bytes=unit.bytes*(total if variable else outputs)))
                         for *fields, variable, unit in self.wire)
            graph = replace(graph, wire=wire, wire_template=graph)
        return graph, tuple(prices)


@dataclass(slots=True)
class PromptTemplate:
    """Two native plans with the same DAG and a variable prompt dimension.

    Keep operator slots, never batch times. Use the nearest native plan as
    the anchor. Communication, routed experts and Decode MLA have separate
    binders in PromptSample.project and must not be interpolated here.
    """
    terms: tuple

    @staticmethod
    def _axes(sample):
        return {i: axis for (axis, *_), indices in sample.terms for i in indices}

    @classmethod
    def compile(cls, anchor, other):
        if (not anchor.compatible(other) or len(anchor.prices) != len(other.prices)
                or tuple((s, p) for s, _, p in anchor.experts) !=
                   tuple((s, p) for s, _, p in other.experts)
                or tuple(p for _, p in anchor.decode) != tuple(p for _, p in other.decode)):
            return None
        groups = {}
        if cls._axes(anchor) != cls._axes(other):
            return None
        sizes = dict(total=other.rows, prompt=other.prompts, pairs=other.pairs,
                     decode=other.rows-other.prompts, output=len(other.queries)+other.rows-other.prompts)
        for (axis, *_), indices in anchor.terms:
            old = sizes[axis]
            for i in indices:
                a, b = anchor.prices[i], other.prices[i]
                if a != b:
                    groups.setdefault((axis, old, a, b), []).append(i)
        return cls(tuple(groups.items()))

    def bind(self, axes, prices):
        for (axis, other, a, b), indices in self.terms:
            old, new = axes[axis]
            if old == other or old == new:
                continue
            value = _row_service(a, b, old, other, new)
            for i in indices:
                prices[i] = value


class PromptPrograms:
    def __init__(self, execution):
        self.execution = execution
        self.samples = OrderedDict()
        self.anchors = OrderedDict()
        self.templates = OrderedDict()
        self.mixed = OrderedDict()
        self.prefixes = OrderedDict()
        self.policy = self.cell_id = None

    @staticmethod
    def _layout(shape):
        pool, rows = shape
        # The common mixed layout is a Decode prefix and one full prompt.
        # Keep all other arrangements on the existing projection paths.
        if (rows[-1][0] != "prefill" or any(p != "decode" or rank != rows[-1][1]
                                           for p, rank, _ in rows[:-1])):
            return None
        return pool, rows[-1][1], len(rows) > 1

    def learn_mixed(self, shape, schedule, graph, calls, predictions, prices, counts):
        """Compile only measured phase hits. Never fit to another projection."""
        family = self._layout(shape)
        if not family or not family[2]:
            return
        q = schedule.requests[-1].scheduled_tokens
        if q < 8:
            return
        sample = self._measured(schedule, graph, calls, predictions, prices, counts)
        if sample is None:
            return
        key = family, q, len(schedule.requests)-1
        self.mixed[key] = sample
        self.mixed.move_to_end(key)
        if len(self.mixed) > 24:
            self.mixed.popitem(last=False)
        self.execution.fast_plans.stats["mixed_input_samples"] += 1

    def _measured(self, schedule, graph, calls, predictions, prices, counts, work=()):
        # Each logical layer can point to the same representative. Validate
        # the expert formula on the original prediction before resizing it.
        from .decode_costs import ExpertFP8
        execution = self.execution
        pool = execution.deployment.worker_pools[schedule.pool_name]
        stages = {r: s for s in range(pool.parallel_plan.config.pipeline_parallel_size)
                  for r in pool.physical_ranks_for_pipeline_stage(s)}
        groups = {}
        for i, call in enumerate(calls):
            spec = call.kernel_spec
            if spec.kind is not KernelKind.FUSED_MOE:
                continue
            stage = stages[call.rank]
            if (stage >= len(counts) or spec.anonymous_l2_dirty_bytes or call.memory_bindings is not None
                    or call.source_launches is not None or spec.variant != "routed_experts"
                    or tuple(spec.attributes.get("tokens_per_expert", ())) != tuple(counts[stage])):
                return
            ref = predictions[call.call_id].t_total_s
            key = stage, spec.hardware_id, ref
            if key not in groups:
                formula = ExpertFP8.build(spec, execution.hardware_by_id[spec.hardware_id], ref)
                if formula is None:
                    return
                groups[key] = (stage, formula, [])
            groups[key][2].append(i)
        if bool(counts) != bool(groups):
            return
        split = any(c.kernel_spec.variant == "mla_decode" for c in calls)
        if work and not split and any(r.phase == "decode" and r.computed_tokens >= 128
                                      for r in schedule.requests):
            return
        return self._compile(schedule, graph, calls, predictions, prices, groups.values(), split, work)

    def bind_mixed(self, shape, schedule, counts):
        """Update row counts, causal work, expert loads and per-link bytes."""
        family = self._layout(shape)
        if not family or not family[2]:
            return
        q = schedule.requests[-1].scheduled_tokens
        width = len(schedule.requests)-1
        best = None
        distance = float("inf")
        for (layout, prompt, old_width), sample in self.mixed.items():
            lo, hi = sorted((q, prompt))
            if layout != family or lo < 8 or hi > 2.0*lo or abs(width-old_width) > 5:
                continue
            if not sample.decode and (width != old_width or hi > 1.125*lo
                                      or row_region(schedule.token_count) != row_region(sample.rows)):
                continue
            if (width == 1) != (old_width == 1):
                continue
            delta = (hi-lo)/lo + .05*abs(width-old_width)
            if delta < distance:
                best, distance = sample, delta
        if best is not None:
            return best.project(self.execution, schedule, counts, resize_decode=True)

    @staticmethod
    def prefix_key(step):
        """Only after phase admission checked actual prompt lengths and emissions."""
        schedule = step.schedule
        work = _work(schedule)
        if not work or any(q < 2 for q, _ in work):
            return None
        width = len(schedule.requests)-len(work)
        if any(r.phase != "decode" for r in schedule.requests[:width]):
            return None
        ranks = {r.data_parallel_rank for r in schedule.requests}
        if len(ranks) != 1:
            return None
        layout = tuple((bool(r.computed_tokens), step.generated_tokens[r.request_id])
                       for r in schedule.requests[width:])
        return (schedule.pool_name, ranks.pop(), layout), width, work

    def learn_prefix(self, key, schedule, graph, calls, predictions, prices, counts):
        if key is None:
            return
        sample = self._measured(schedule, graph, calls, predictions, prices, counts, key[2])
        if sample is None:
            return
        self.prefixes[key] = sample
        self.prefixes.move_to_end(key)
        if len(self.prefixes) > 24:
            self.prefixes.popitem(last=False)
        self.execution.fast_plans.stats["prefix_input_samples"] += 1

    def bind_prefix(self, key, schedule, counts):
        if key is None:
            return None
        family, width, work = key
        target = _attention_work(work)
        best, distance = None, float("inf")
        for (layout, old_width, prior), sample in self.prefixes.items():
            if layout[:2] != family[:2] or min(width, 2) != min(old_width, 2):
                continue
            # A tiny prompt can move the split/combine boundary even
            # though total Q*K is nearby. Let the row-aware path select
            # its actual launch instead of rescaling the previous one.
            if work != prior and any(q < 64 for q, _ in work + prior):
                continue
            if sample.decode and target[1]:
                # Validated split attention has independent Q, K, Q*K and
                # causal work axes. The row order and a chunk's terminal
                # flag need not agree: logits and transfers use current rows.
                if not any(k for _, k in prior) or abs(width-old_width) > 6:
                    continue
                if (len(work) == 1) != (len(prior) == 1):
                    continue
                q, k, pairs, causal = (abs(a-b)/min(a, b)
                                        for a, b in zip(target, _attention_work(prior), strict=True))
                # Similar total prompt lengths can hide a very different
                # distribution of prefix reads across heterogeneous rows.
                if len(work) > 1 and (pairs > 1 or causal > .6 or k > 1.5 or
                        sum(bool(x) for _, x in work) != sum(bool(x) for _, x in prior)):
                    continue
                if q > 1.0 or k > 5 or pairs > 6:
                    continue
                delta = q + .4*k + .2*(pairs+causal) + .05*abs(width-old_width)
            else:
                if layout != family or abs(width-old_width) > 3:
                    continue
                if not sample.decode and (width != old_width or
                        row_region(schedule.token_count) != row_region(sample.rows)):
                    continue
                dq = max(abs(q-x)/min(q, x) for (q, _), (x, _) in zip(work, prior, strict=True))
                dk = max((abs(k-y)/min(k, y) for (_, k), (_, y) in zip(work, prior, strict=True)
                          if k), default=0.)
                if dq > (0.6 if sample.decode else 0.125) or dk > (1. if sample.decode else 0.25):
                    continue
                delta = dq + dk + .05*abs(width-old_width)
            if delta < distance:
                best, distance = sample, delta
        if best is not None:
            return best.project(self.execution, schedule, counts, resize_decode=True)

    def bind_template(self, shape, schedule, counts):
        """Try after the existing exact, local and ISL-specific paths."""
        family = self._layout(shape)
        if family is None:
            return None
        q = schedule.requests[-1].scheduled_tokens
        width = len(schedule.requests)-1
        # Never extrapolate the Decode width. The native pair must span
        # the new width, or both must have that exact width.
        samples = [(key, s) for key, s in self.anchors.items() if key[0] == family]
        if len(samples) < 2:
            return None
        samples.sort(key=lambda item: abs(item[1].prompts-q) + abs(item[0][2]-width))
        first, anchor = samples[0]
        lo, hi = sorted((anchor.prompts, q))
        if (lo < 8 or 4*hi > 5*lo or abs(first[2]-width) > 1
                or (lo < 32 and 8*hi > 9*lo)):
            return None
        if not getattr(self.execution.model, "kv_lora_rank", None):
            if not _nearby(lo, hi) or (lo % 16 == 0) != (hi % 16 == 0):
                return None
        second, other = samples[1]
        if ((first[2]-width)*(second[2]-width) > 0 or abs(second[2]-width) > 2
                or (anchor.prompts == other.prompts and q != anchor.prompts)
                or max(anchor.prompts, other.prompts) > 3*min(anchor.prompts, other.prompts)):
            return None
        key = first, second
        if key not in self.templates:
            self.templates[key] = PromptTemplate.compile(anchor, other)
            if len(self.templates) > 8:
                self.templates.popitem(last=False)
        template = self.templates[key]
        if template is None:
            return None
        self.templates.move_to_end(key)
        result = anchor.project(self.execution, schedule, counts, template=template)
        if result is not None and first[2] != width:
            self.execution.fast_plans.stats["prompt_width_rebinds"] += 1
        return result

    def lookup(self, shape, schedule, counts):
        samples = self.samples.get(shape, ())
        queries = tuple(r.scheduled_tokens for r in schedule.requests if r.phase == "prefill")
        if samples:
            self.samples.move_to_end(shape)
            # A new routing seed alone cannot change the payload of a
            # validated, non-EP mathematical MoE. Reprice only the experts.
            for sample in samples:
                if sample.experts and sample.queries == queries:
                    return sample.project(self.execution, schedule, counts, unchanged=True)
            if not samples[0].graph.remote or (len(samples) == 2 and samples[0].compatible(samples[1])):
                sample = self._nearest(samples, queries, schedule.token_count)
                if sample is not None:
                    return sample.project(self.execution, schedule, counts)
        return self._resize_run(shape, schedule, counts, queries)

    def project_isl(self, shape, schedule, counts):
        """Coarsen only when an ordered ISL chain dominates local compute.

        The processing-time screen is a proxy for deciding whether to
        recompute local services. It supplies no timing to the simulator.
        """
        from astermind.builder.config.communication import DEFAULT_ALGORITHMS

        # Preserve the decode flank. A verified split MLA graph can resize
        # the final prefill group independently from the decode requests.
        pool, layout = shape
        phases = tuple(row[:2] for row in layout)
        def matches(rows, sample):
            source = tuple(row[:2] for row in rows)
            if len(source) == len(phases):
                return source == phases
            if not sample.decode:
                return False
            n = sample.rows - sample.prompts
            return (len(phases) > n and source[:n] == phases[:n]
                    and all(phase == "decode" for phase, _ in phases[:n])
                    and all(row == ("prefill", 0) for row in source[n:] + phases[n:]))

        candidates = (sample for (name, rows), group in self.samples.items()
                      if name == pool for sample in group
                      if sample.graph.remote and not sample.local and matches(rows, sample))
        total = schedule.token_count
        seed = min(candidates, key=lambda s: abs(s.rows-total), default=None)
        if seed is None or not seed.graph.ordered_transfers():
            return None

        policy = self.policy
        if (policy is None or policy.runtime_protocol != "inter_reference"
                or policy.resource_profiles):
            return None
        model = self.execution.model
        if model.compute_dtype not in ("bf16", "fp16"):
            return None
        # Do not extrapolate beyond two doublings in token work, or its
        # quadratic equivalent for attention. The Decode flank is unchanged.
        pairs = attention_pairs(schedule) - (sum(_decode_lengths(schedule)) if seed.decode else 0)
        if (max(total, seed.rows) > 4*min(total, seed.rows)
                or max(pairs, seed.pairs) > 16*min(pairs, seed.pairs)):
            return None
        override = policy.cell_policies.get(self.cell_id)
        algorithms = override.algorithms.get("inter_satellite", {}) if override else {}
        rounds = 0
        for *_, by_token, unit in seed.wire:
            if not by_token:
                # Vocabulary gather scales with output rows, not prompt
                # tokens. Its delay is excluded from the screening budget.
                continue
            # Require an explicit full hidden vector for each activation
            # row. Never extrapolate a guessed partition or a traffic matrix.
            if unit.operation != "all_reduce" or unit.bytes != 2 * model.hidden_size:
                return None
            algorithm = algorithms.get(unit.operation, DEFAULT_ALGORITHMS[unit.operation])
            if algorithm != "ring" or unit.bytes * total < len(unit.participants):
                return None
            rounds += 2 * (len(unit.participants)-1)
        # One inter-satellite hop per ring wave. Exclude serialization,
        # propagation, queuing, optical framing and any extra hops.
        budget = ticks(rounds * policy.inter_parameters.hop_processing_us * 1e-6) // 20
        if not budget or not _within_budget(seed.graph, seed.prices, budget):
            return None
        result = seed.project(self.execution, schedule, counts)
        if result is None or not _within_budget(seed.graph, result[1], budget):
            return None
        return result

    @staticmethod
    def _nearest(samples, queries, total):
        # Bound the change in each causal attention triangle to less than
        # (4/3)^2. A bound on total rows could hide opposite length changes.
        eligible = (s for s in samples if len(s.queries) == len(queries) and
                    all(_nearby(a, b) for a, b in zip(s.queries, queries)))
        return min(eligible, key=lambda s: abs(total-s.rows), default=None)

    def _resize_run(self, shape, schedule, counts, queries):
        family = _family(shape)
        if family is None:
            return None
        candidates = [(key, sample) for key, group in self.samples.items()
                      if _family(key) == family for sample in group]
        if len(candidates) < 2:
            return None
        # Verify row units using two native graphs with different output
        # counts. Never learn from projections or resize a decode flank.
        total, prompts, pairs = schedule.token_count, sum(queries), attention_pairs(schedule)
        for key, sample in sorted(candidates, key=lambda item: abs(item[1].rows-total)):
            if (not _nearby(min(min(queries), min(sample.queries)), max(max(queries), max(sample.queries)))
                    or any(max(x, y) > 2*min(x, y) for x, y in (
                        (prompts, sample.prompts), (pairs, sample.pairs),
                        (len(queries), len(sample.queries))))):
                continue
            if any(len(other.queries) != len(sample.queries) and sample.compatible(other)
                   for _, other in candidates):
                self.samples.move_to_end(key)
                return sample.project(self.execution, schedule, counts)
        return None

    def _compile(self, schedule, graph, calls, predictions, prices, experts, split, work=()):
        rows = schedule.token_count
        outputs = len(schedule.requests)
        queries = tuple(r.scheduled_tokens for r in schedule.requests if r.phase == "prefill")
        prompts = sum(queries)
        contexts = tuple(k for _, k in work)
        context = sum(contexts)
        if context and context in (rows, prompts, rows-prompts, outputs):
            # A measured matrix dimension cannot identify its axis here.
            return
        if prompts in (outputs, rows-prompts):
            # Cannot disambiguate a prompt GEMM from logits or decode rows.
            return
        terms, local, remote = {}, {}, {}
        signature = blake2b(digest_size=20)
        routed = {pos for _, _, positions in experts for pos in positions}
        for i, call in enumerate(calls):
            spec = call.kernel_spec
            name = call.call_id[len(schedule.step_id):]
            signature.update(repr((name, call.rank, spec.hardware_id, spec.kind.value, spec.variant,
                                   spec.dtype, getattr(spec.launch, "algorithm", None))).encode())
            if spec.kind is KernelKind.FUSED_MOE:
                if i not in routed:
                    return
                continue
            if spec.kind is KernelKind.COMMUNICATION:
                op = spec.transfer
                payload = _payload(op, name, rows, outputs)
                if payload is None:
                    return
                if i in graph.remote:
                    remote[i] = payload
                else:
                    if (op.backend != "analytical_roofline_v1" or op.link != "nvlink"
                            or op.implementation or op.destination_hardware_id or op.participant_nic_ids
                            or spec.launch is not None):
                        return
                    variable, unit = payload
                    local.setdefault((spec.hardware_id, unit, variable), []).append(i)
                continue
            hardware = self.execution.hardware_by_id[spec.hardware_id]
            term = (_prefix_term(spec, rows, prompts, outputs, hardware, context) if work else
                    _term(spec, rows, prompts, outputs, hardware))
            if term is None:
                return
            if term[0] != "fixed":
                prediction = predictions[call.call_id]
                launch = min(prediction.t_launch_s, prediction.t_total_s)
                terms.setdefault((*term, launch, prediction.t_total_s-launch), []).append(i)
        if remote.keys() != graph.remote:
            return
        wire = tuple((*entry[:-1], *remote[entry[0]]) for entry in graph.wire)
        comm = tuple((*key, tuple(indices)) for key, indices in local.items())
        for hw, unit, variable, indices in comm:
            value = _local_price(self.execution, hw, unit, rows if variable else outputs, graph.remote)
            if value is None or any(prices[i] != value for i in indices):
                return
        decode = ()
        pairs = attention_pairs(schedule)
        if split:
            decode = _split_attention(schedule, calls, predictions, self.execution, contexts)
            if not decode:
                return
            pairs -= sum(_decode_lengths(schedule))
        return PromptSample(graph, prices, rows, prompts, queries, pairs,
                            tuple(terms.items()), tuple(experts), comm, wire, signature.digest(), decode, work)

    def observe(self, shape, schedule, graph, calls, predictions, prices, experts):
        sample = self._compile(schedule, graph, calls, predictions, prices, experts,
                               any(bucket == "mla" for _, _, bucket in shape[1]))
        if sample is None:
            return
        rows, prompts, pairs, decode = sample.rows, sample.prompts, sample.pairs, sample.decode
        # A short Decode context normally needs no formula in a single
        # bucket. A template spanning buckets must rebind the actual KV.
        family = self._layout(shape)
        if family is not None and prompts >= 8:
            seed = sample
            if rows != prompts and not decode:
                formulas = _split_attention(schedule, calls, predictions, self.execution)
                seed = (replace(sample, decode=formulas, pairs=pairs-sum(_decode_lengths(schedule)))
                        if formulas else None)
            if seed is not None:
                key = family, prompts, rows-prompts
                if key in self.anchors:
                    self.templates.clear()
                self.anchors[key] = seed
                self.anchors.move_to_end(key)
                if len(self.anchors) > 16:
                    self.anchors.popitem(last=False)
                    self.templates.clear()
        previous = self.samples.get(shape, ())
        self.samples[shape] = (sample, *previous[:1]) if graph.remote else (sample,)
        self.samples.move_to_end(shape)
        if len(self.samples) > 8:
            self.samples.popitem(last=False)
        self.execution.fast_plans.stats["prefill_samples"] += 1


def _within_budget(graph, prices, budget):
    """Longest local dependency path with every remote service set to zero."""
    end = [0] * (len(graph.edges)+1)
    for i, (op, a, b, rest, _, _) in enumerate(graph.edges):
        value = max(end[a], end[b])
        for parent in rest:
            value = max(value, end[parent])
        if op not in graph.remote:
            value += prices[op]
            if value > budget:
                return False
        end[i] = value
    return True
