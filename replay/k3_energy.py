"""Per-satellite ASPLOS battery projection and accounting on the Final event clock."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
import json
from math import isfinite
from pathlib import Path


@dataclass(frozen=True, slots=True)
class PowerSpan:
    """An interval of constant bus-side demand, excluding standby power."""

    satellite_id: str
    start_s: float
    end_s: float
    compute_j: float = 0.0
    link_j: float = 0.0

    def __post_init__(self):
        values = self.start_s, self.end_s, self.compute_j, self.link_j
        if (not all(isfinite(value) and value >= 0.0 for value in values)
                or self.end_s <= self.start_s):
            raise ValueError(f"invalid demand span: {self}")


@dataclass(frozen=True, slots=True)
class PowerProfile:
    battery_capacity_j: float
    solar_array_w: float
    standby_w: float
    initial_soc: float
    charge_efficiency: float
    discharge_efficiency: float
    compute_j_per_flop: float
    link_j_per_byte: float

    def __post_init__(self):
        if not all(isfinite(value) and value >= 0.0 for value in (
            self.battery_capacity_j, self.solar_array_w, self.standby_w,
            self.compute_j_per_flop, self.link_j_per_byte,
        )) or self.battery_capacity_j == 0.0:
            raise ValueError("power, per-unit energy, and capacity must be finite and nonnegative with positive capacity")
        if (not 0.0 <= self.initial_soc <= 1.0 or not 0.0 < self.charge_efficiency <= 1.0
                or not 0.0 < self.discharge_efficiency <= 1.0):
            raise ValueError("initial SOC must be in [0, 1] and efficiencies in (0, 1]")


@dataclass(slots=True)
class Battery:
    profile: PowerProfile
    sun_changes: tuple[tuple[float, bool], ...]
    now_s: float
    energy_j: float
    demand_w: float = 0.0
    changes: dict[float, float] = field(default_factory=dict)
    sun_times: tuple[float, ...] = field(init=False)
    minimum_observed_j: float = field(init=False)

    def __post_init__(self):
        self.sun_times = tuple(time_s for time_s, _ in self.sun_changes)
        self.minimum_observed_j = self.energy_j

    def project(self, begin_s, end_s, extra_changes, *, advance=False):
        """Sweep real and hypothetical demand, clipping at every physical boundary."""
        energy_j, demand_w = self.energy_j, self.demand_w
        profile = self.profile
        solar_index = bisect_right(self.sun_times, self.now_s) - 1
        points = {self.now_s, begin_s, end_s}
        points.update(time_s for time_s in self.changes if time_s <= end_s)
        points.update(time_s for time_s in extra_changes if time_s <= end_s)
        points.update(self.sun_times[solar_index + 1:bisect_right(self.sun_times, end_s)])
        last_s = self.now_s
        minimum_j = profile.battery_capacity_j
        observed_j = self.minimum_observed_j
        for time_s in sorted(points):
            sunlit = self.sun_changes[solar_index][1]
            baseline_w = (profile.solar_array_w if sunlit else 0.0) - profile.standby_w
            stored_w = (baseline_w * profile.charge_efficiency if baseline_w >= 0
                        else baseline_w / profile.discharge_efficiency)
            rate_w = stored_w - demand_w / profile.discharge_efficiency
            energy_j = min(profile.battery_capacity_j, max(0.0, energy_j + rate_w * (time_s - last_s)))
            observed_j = min(observed_j, energy_j)
            if time_s >= begin_s:
                minimum_j = min(minimum_j, energy_j)
            if solar_index + 1 < len(self.sun_times) and self.sun_times[solar_index + 1] == time_s:
                solar_index += 1
            demand_w += self.changes.get(time_s, 0.0) + extra_changes.get(time_s, 0.0)
            demand_w = max(0.0, demand_w)
            last_s = time_s
        if advance:
            self.now_s = end_s
            self.energy_j = energy_j
            self.demand_w = demand_w
            self.minimum_observed_j = observed_j
            self.changes = {time_s: value for time_s, value in self.changes.items() if time_s > end_s}
        return minimum_j / profile.battery_capacity_j


class EnergyLedger:
    """Battery state updated only by launched work; candidate forecasts are isolated."""

    @classmethod
    def from_file(cls, path, *, coverage_start_s, coverage_end_s):
        return cls(json.loads(Path(path).read_text(encoding="utf-8-sig")),
                   coverage_start_s=coverage_start_s, coverage_end_s=coverage_end_s)

    def __init__(self, document, *, coverage_start_s, coverage_end_s):
        if document["schema"] != "final-k3-energy-v1" or not document["provenance"]:
            raise ValueError("a versioned energy input with provenance is required")
        self.provenance = document["provenance"]
        self.epoch_utc = document["epoch_utc"]
        self.start_s = float(document["start_s"])
        self.end_s = float(document["end_s"])
        bounds = self.start_s, coverage_start_s, coverage_end_s, self.end_s
        if not all(isfinite(t) for t in bounds) or not (
            0.0 <= self.start_s <= coverage_start_s < coverage_end_s <= self.end_s
        ):
            raise ValueError("energy horizon must cover the simulated window")
        self.cells = {cid: tuple(satellites) for cid, satellites in document["cells"].items()}
        identities = [sat_id for members in self.cells.values() for sat_id in members]
        if (not identities or any(len(members) != 2 for members in self.cells.values())
                or len(identities) != len(set(identities))
                or set(identities) != set(document["satellites"])):
            raise ValueError("energy input must specify two unique satellite profiles per Cell")
        profiles = {name: PowerProfile(**row) for name, row in document["profiles"].items()}
        self.batteries = {}
        for sat_id, satellite in document["satellites"].items():
            profile = profiles[satellite["profile"]]
            sun = tuple((float(when), lit) for when, lit in satellite["sun_changes"])
            if (not sun or sun[0][0] != self.start_s
                or any(not isfinite(t) or t >= self.end_s or type(lit) is not bool for t, lit in sun)
                or any(right[0] <= left[0] or right[1] == left[1] for left, right in zip(sun, sun[1:]))):
                raise ValueError(f"malformed illumination for {sat_id}")
            self.batteries[sat_id] = Battery(profile, sun, self.start_s,
                                            profile.initial_soc * profile.battery_capacity_j)
        demand = document["k3_demand"]
        self.linear_flops = float(demand["linear_flops_per_token"])
        self.quadratic_flops = float(demand["quadratic_flops_coefficient"])
        self.stage_flop_shares = tuple(demand["stage_flop_shares"])
        if (not all(isfinite(value) and value > 0.0 for value in (
            self.linear_flops, self.quadratic_flops, *self.stage_flop_shares,
        )) or len(self.stage_flop_shares) != 2 or abs(sum(self.stage_flop_shares) - 1.0) > 1e-9):
            raise ValueError("energy input requires positive K3 FLOP coefficients and two stage shares summing to one")
        self.committed_compute_j = 0.0
        self.committed_link_j = 0.0

    def _check_clock(self, decision_s, end_s):
        if not self.start_s <= decision_s <= end_s <= self.end_s:
            raise ValueError(f"energy time interval [{decision_s}, {end_s}] is outside coverage")

    def _changes(self, decision_s, spans):
        changes = defaultdict(lambda: defaultdict(float))
        for span in spans:
            battery = self.batteries[span.satellite_id]
            if not battery.now_s <= decision_s <= span.start_s < span.end_s <= self.end_s:
                raise ValueError(f"noncausal or out-of-horizon energy demand: {span}")
            watts = (span.compute_j + span.link_j) / (span.end_s - span.start_s)
            changes[span.satellite_id][span.start_s] += watts
            changes[span.satellite_id][span.end_s] -= watts
        return changes

    def commit(self, decision_s, spans):
        """Record only accepted transfers or actually launched batches."""
        self._check_clock(decision_s, decision_s)
        spans = tuple(spans)
        for sat_id, changes in self._changes(decision_s, spans).items():
            battery = self.batteries[sat_id]
            battery.project(decision_s, decision_s, {}, advance=True)
            for time_s, delta_w in changes.items():
                battery.changes[time_s] = battery.changes.get(time_s, 0.0) + delta_w
        self.committed_compute_j += sum(span.compute_j for span in spans)
        self.committed_link_j += sum(span.link_j for span in spans)

    def min_soc(self, cell_id, decision_s, start_s, end_s, candidate_spans):
        """Weakest member SOC during execution, after any modeled ingress work."""
        self._check_clock(decision_s, end_s)
        if not decision_s <= start_s <= end_s:
            raise ValueError("energy decision time must not follow execution start")
        changes = self._changes(decision_s, candidate_spans)
        result = 1.0
        for sat_id in self.cells[cell_id]:
            battery = self.batteries[sat_id]
            if battery.now_s > decision_s:
                raise ValueError(f"energy prediction would use future state for {sat_id}")
            battery.project(decision_s, decision_s, {}, advance=True)
            result = min(result, battery.project(start_s, end_s, changes.get(sat_id, {})))
        return result

    def compute_spans(self, cell_id, token_work, stages):
        """Price actual (context, scheduled-token count) or forecast token work."""
        flops = 0.0
        for history, tokens in token_work:
            if history < 0 or tokens < 0:
                raise ValueError("K3 energy token counts must be nonnegative")
            flops += tokens * (self.linear_flops + (2 * history + tokens) * self.quadratic_flops)
        return tuple(
            PowerSpan(sat_id, start_s, end_s, compute_j=flops * share * self.batteries[sat_id].profile.compute_j_per_flop)
            for sat_id, share, (start_s, end_s) in zip(
                self.cells[cell_id], self.stage_flop_shares, stages, strict=True,
            ) if flops
        )

    def link_spans(self, hops):
        """Charge each modeled physical endpoint once for the bytes on its hop."""
        spans = []
        for hop in hops:
            satellites = {hop["source_node_id"], hop["target_node_id"]} & self.batteries.keys()
            for sat_id in sorted(satellites):
                byte_count = hop["payload_bytes"]
                if byte_count:
                    spans.append(PowerSpan(
                        sat_id, hop["start_s"], hop["finish_s"],
                        link_j=byte_count * self.batteries[sat_id].profile.link_j_per_byte,
                    ))
        return tuple(spans)

    def pp_spans(self, cell_id, start_s, end_s, byte_count):
        """Charge the two satellites for a physical PP message on their link."""
        if not byte_count:
            return ()
        return tuple(
            PowerSpan(sat_id, start_s, end_s,
                      link_j=byte_count * self.batteries[sat_id].profile.link_j_per_byte)
            for sat_id in self.cells[cell_id]
        )

    def snapshot(self, at_s):
        """Report per-member committed SOC without including speculative work."""
        self._check_clock(at_s, at_s)
        if any(battery.now_s > at_s for battery in self.batteries.values()):
            raise ValueError("cannot read SOC before existing battery state")
        return {sat_id: battery.project(at_s, at_s, {}, advance=True)
                for sat_id, battery in self.batteries.items()}

    def begin_observation(self, at_s):
        values = self.snapshot(at_s)
        for battery in self.batteries.values():
            battery.minimum_observed_j = battery.energy_j
        return values
