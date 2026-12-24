"""The four ASPLOS selection terms, with explicit per-decision SOC evidence."""

from dataclasses import dataclass
from math import isclose, isfinite
import json
from pathlib import Path


TERMS = ("forwarding", "load", "energy", "continuity")
MIN_DELAY = 2.220446049250313e-16


@dataclass(frozen=True, slots=True)
class Candidate:
    cell_id: str
    forwarding_s: float
    outstanding: int
    concurrency: int
    min_soc: float | None
    local_prefix_tokens: int


class SelectionPolicy:
    """Reuse a validated score configuration across replay decisions."""

    def __init__(self, weights, threshold):
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError("positive prompt length and valid SOC threshold required")
        if (
            set(weights) != set(TERMS)
            or any(not isfinite(value) or value < 0 for value in weights.values())
            or not isclose(sum(weights.values()), 1, rel_tol=0.0, abs_tol=1e-12)
        ):
            raise ValueError("supply four nonnegative weights with sum 1")
        if threshold is None and weights["energy"]:
            raise ValueError(
                "a positive energy weight requires a SOC forecast and threshold"
            )
        self.threshold = threshold
        self.audit_weights = tuple((key, weights[key]) for key in TERMS if weights[key])
        self.enabled = tuple(
            (i, weights[key]) for i, key in enumerate(TERMS) if weights[key]
        )
        self.needs_forwarding = bool(weights["forwarding"])

    def select(self, candidates, prompt_tokens, *, audit=True):
        """Return the winner and either its decision audit or the eligible count."""
        if prompt_tokens <= 0:
            raise ValueError("positive prompt length and valid SOC threshold required")
        threshold = self.threshold
        eligible = []
        for item in candidates:
            if (
                not isfinite(item.forwarding_s)
                or item.forwarding_s < 0
                or (
                    threshold is not None
                    and (item.min_soc is None or not 0 <= item.min_soc <= 1)
                )
                or item.outstanding < 0
                or item.concurrency < 1
                or not 0 <= item.local_prefix_tokens <= prompt_tokens
            ):
                raise ValueError(f"invalid selection inputs for {item.cell_id}")
            if threshold is None or item.min_soc > threshold:
                eligible.append(item)
        if not eligible:
            return None, [] if audit else 0
        include_forwarding = audit or self.needs_forwarding
        best_forward = (
            max(MIN_DELAY, min(item.forwarding_s for item in eligible))
            if include_forwarding
            else 0.0
        )
        ranked = None
        scored = []
        for item in eligible:
            forwarding = (
                best_forward / max(MIN_DELAY, item.forwarding_s)
                if include_forwarding
                else 0.0
            )
            load = 1 / (1 + item.outstanding / item.concurrency)
            continuity = item.local_prefix_tokens / prompt_tokens
            if audit:
                terms = dict(
                    forwarding=forwarding,
                    load=load,
                    energy=item.min_soc,
                    continuity=continuity,
                )
                score = sum(weight * terms[key] for key, weight in self.audit_weights)
                scored.append(
                    dict(
                        cell_id=item.cell_id,
                        forwarding_s=item.forwarding_s,
                        outstanding=item.outstanding,
                        concurrency=item.concurrency,
                        min_soc=item.min_soc,
                        local_prefix_tokens=item.local_prefix_tokens,
                        terms=terms,
                        score=score,
                    )
                )
            else:
                values = (forwarding, load, item.min_soc, continuity)
                score = sum(weight * values[index] for index, weight in self.enabled)
                rank = (-score, item.forwarding_s, item.cell_id)
                if ranked is None or rank < ranked:
                    ranked = rank
        if audit:
            winner = min(
                scored,
                key=lambda item: (
                    -item["score"],
                    item["forwarding_s"],
                    item["cell_id"],
                ),
            )
            return winner["cell_id"], scored
        return ranked[2], len(eligible)


def select_cell(candidates, prompt_tokens, weights, threshold):
    if prompt_tokens <= 0:
        raise ValueError("positive prompt length and valid SOC threshold required")
    return SelectionPolicy(weights, threshold).select(candidates, prompt_tokens)


def has_pending_session(store, session_id):
    indexed = getattr(store, "pending_sessions", None)
    if indexed is not None:
        return session_id in indexed
    return any(key[0] == session_id for key in store.pending)


def local_prefix(cell, row, byid):
    tip = cell.history_store.tips.get(row["session_id"])
    if tip is None or has_pending_session(cell.history_store, row["session_id"]):
        return 0
    previous = byid[tip]
    if (
        previous["turn_index"] + 1 != row["turn_index"]
        or previous["prompt_tokens"] + previous["output_tokens"]
        != row["context_tokens_before_turn"]
    ):
        return 0
    status = cell.inspect_prefix(
        row["session_id"], tip, input_tokens=row["prompt_tokens"]
    )
    return status["effective_prefix_hit_tokens"]


class PredictedSoc:
    """Consume forecasts produced for each request/candidate before selection.

    Decision timestamps use the absolute offline clock, including the replay
    offset. The producer owns battery state, expected start/end, solar input
    and execution demand. A missing forecast is an input error.
    """

    def __init__(self, path):
        document = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if (
            not isinstance(document.get("provenance"), str)
            or not document["provenance"]
        ):
            raise ValueError("forecast requires provenance")
        self.provenance = document["provenance"]
        self.values = {}
        for row in document["forecasts"]:
            key = row["request_id"], row["cell_id"], float(row["decision_s"])
            soc = float(row["predicted_min_soc"])
            if key in self.values or not isfinite(key[2]) or not 0 <= soc <= 1:
                raise ValueError(f"invalid or duplicate predicted SOC: {key}")
            self.values[key] = soc

    def lookup(self, request_id, cell_id, decision_s):
        key = request_id, cell_id, float(decision_s)
        if key not in self.values:
            raise ValueError(f"missing predicted SOC for decision {key}")
        return self.values[key]
