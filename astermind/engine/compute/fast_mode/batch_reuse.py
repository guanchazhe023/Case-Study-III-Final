"""Bounded duration reuse after native scheduling, never scheduler state reuse."""
from collections import OrderedDict
from dataclasses import dataclass

from astermind.engine.clock import Time
from ..cell_compute import TimedPlan


def _signature(step, prefill):
    if step is None:
        return None
    schedule = step.schedule
    if (not schedule.requests or schedule.preempted_request_ids
            or step.model_source_inputs is not None
            or step.embedding_token_source not in (None, "vllm_length_only_simulation")
            or (step.embedding_token_source is None and step.embedding_token_ids is not None)
            or any(e.action.value not in ("allocate", "release")
                   and not (prefill and e.action.value in ("hit", "miss") and e.tier == "hbm")
                   for e in step.kv_cache_events)):
        return None
    ids, lengths, prompt_rows = [], [], []
    for row in schedule.requests:
        if (row.data_parallel_rank or row.resumed_from_preemption or row.recomputed_tokens
                or row.prefix_replay_tokens or row.mtp_proposer_mode != "disabled"
                or row.mtp_proposed_tokens or row.mtp_proposer_tokens or row.mtp_verified_tokens
                or row.mtp_padding_tokens or row.mtp_next_proposed_tokens):
            return None
        emitted = step.generated_tokens.get(row.request_id)
        if row.phase == "prefill":
            if not prefill or row.scheduled_tokens <= 1 or emitted not in (0, 1):
                return None
            # Anonymous prompt rows can recur in different requests. Preserve
            # their positions, prior context and partial vs terminal chunk.
            prompt_rows.append((len(ids), row.input_tokens, row.output_tokens, row.computed_tokens,
                                row.scheduler_prefix_hit_tokens, row.trace_prefix_hit_tokens,
                                row.content_prefix_hit_tokens, emitted, row.raw_model_output_tokens))
            continue
        if row.phase != "decode" or row.scheduled_tokens != 1 or not row.computed_tokens or emitted != 1:
            return None
        ids.append(row.request_id)
        lengths.append(row.computed_tokens)
    common = schedule.pool_name, schedule.attention_kv_layout, step.embedding_token_source
    if prompt_rows:
        kind = "mixed" if ids else "prefill"
        return kind, (common, tuple(prompt_rows), len(ids)), tuple(lengths)
    if any(e.action.value in ("hit", "miss") for e in step.kv_cache_events):
        return None
    return "decode", (common, tuple(ids)), tuple(lengths)


@dataclass(slots=True)
class Anchor:
    key: tuple
    lengths: tuple
    frame: int
    duration: int
    operators: int
    window: int
    age: int = 0


@dataclass(slots=True)
class Measurement:
    step: object
    kind: str
    prior: Anchor | None
    key: tuple
    lengths: tuple
    start: int
    frame: int
    solves: int
    operators: int


class BatchReuse:
    """One Decode run and a small set of recurring prompt shapes per worker."""

    PROMPT_CAPACITY = 64
    MIXED_KV_DELTA = 32

    def __init__(self, maximum, private, stats, *, prefill=False):
        self.maximum = maximum
        self.prompts = OrderedDict() if prefill else None
        self.private = private
        self.stats = stats
        self.anchor = self.pending = self.replayed = None

    def _frame(self):
        net = self.private
        if net is None:
            return 0
        if net.runtime.tasks or net.runtime.active:
            return None
        return net.state_version()

    def lookup(self, step, now):
        anchor, self.anchor = self.anchor, None
        self.pending = self.replayed = None
        signature = _signature(step, self.prompts is not None)
        frame = self._frame()
        if signature is None or frame is None:
            return None
        kind, key, lengths = signature
        net = self.private
        if kind == "decode":
            if self.maximum <= 1:
                return None
            matches = (anchor is not None and anchor.key == key
                       and all(k == base + anchor.age + 1
                               for k, base in zip(lengths, anchor.lengths, strict=True)))
        else:
            # Pop until successful completion. A failed or interrupted hit
            # must not leave an entry for this shape behind.
            anchor = self.prompts.pop(key, None)
            matches = (anchor is not None and all(abs(k - base) <= self.MIXED_KV_DELTA
                       for k, base in zip(lengths, anchor.lengths, strict=True)))
        if matches and anchor.frame == frame:
            if anchor.age + 1 < anchor.window:
                finish = now.ticks + anchor.duration
                if net is None or all(fence is None or finish < fence.ticks
                                      for fence in (net.until, net.end)):
                    self.replayed = step, kind, anchor
                    return TimedPlan({}, (), None, dict(duration=Time.from_ticks(anchor.duration),
                                                         offsets={}, whole_cell=True))
                self.stats[kind + "_reuse_fences"] += 1
                return None
            self.stats[kind + "_reuse_checks"] += 1
        else:
            anchor = None
        # Record only a successful, uninterrupted real prediction. In a
        # multi-satellite Cell require the idle-frame ISL solver's proof.
        self.pending = Measurement(step, kind, anchor, key, lengths, now.ticks, frame,
                                   net.reuses if net else 0, net.operators if net else 0)
        self.stats[kind + "_reuse_predictions"] += 1
        return None

    def _remember(self, kind, anchor):
        if kind == "decode":
            self.anchor = anchor
        else:
            self.prompts[anchor.key] = anchor
            if len(self.prompts) > self.PROMPT_CAPACITY:
                self.prompts.popitem(last=False)

    def completed(self, step, end):
        replayed, self.replayed = self.replayed, None
        if replayed is not None:
            source, kind, anchor = replayed
            if source is step:
                self.stats[kind + "_reuse_hits"] += 1
                self.stats[kind + "_reuse_isl_operators"] += anchor.operators
                anchor.age += 1
                self._remember(kind, anchor)
            return
        pending, self.pending = self.pending, None
        if pending is None or pending.step is not step:
            return
        net = self.private
        elapsed = end.ticks - pending.start
        if (elapsed <= 0 or self._frame() != pending.frame
                or (net is not None and net.reuses != pending.solves + 1)):
            return
        maximum = self.maximum if pending.kind == "decode" else 32
        window = min(32, maximum)
        prior = pending.prior
        if prior is not None:
            # Compare independently measured endpoints, never cached values.
            # Drift is a warning signal, not a bound on intermediate errors.
            drift = abs(elapsed - prior.duration)
            if drift * 200 <= elapsed:
                window = min(maximum, 2 * prior.window)
            elif drift * 50 <= elapsed:
                window = max(2, prior.window // 2)
            else:
                window = 1
                self.stats[pending.kind + "_reuse_resets"] += 1
        self._remember(pending.kind, Anchor(pending.key, pending.lengths, pending.frame, elapsed,
                                          net.operators - pending.operators if net else 0, window))
