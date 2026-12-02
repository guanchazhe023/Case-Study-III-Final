"""Bind projected and actual Final K3 work to the per-satellite energy model."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from k3_energy import EnergyLedger


@dataclass(frozen=True, slots=True)
class Reservation:
    arrival_s: float
    finish_s: float


class K3EnergyRuntime:
    def __init__(self, ledger: EnergyLedger, offset_s):
        self.ledger = ledger
        self.offset_s = offset_s
        self.reservations = defaultdict(dict)
        self.active_until = {}
        self.executor = None
        self.pp_bytes_per_row = None
        self._quote_service = lru_cache(maxsize=4096)(self._quote_service)
        self.preview_count = 0
        self.accept_count = 0
        self.actual_batches = 0
        self.initial_soc = self.ledger.begin_observation(self.offset_s)

    def _quote(self, row):
        batch = self.executor.cached_batch((row,))
        # Private Cell hosts sync on Scheduler steps. Admission can quote one
        # before its next step, using the current shared simulation clock.
        host = self.executor.comm.network.host
        previous = host.now
        host.now = self.executor.loop.now_s
        try:
            seconds, _, _ = self.executor._price(batch)
        finally:
            host.now = previous
        return batch.stage_compute_s, seconds

    def _quote_service(self, prompt, output, prefix, batch_tokens):
        """Price a request with Final Fast, using middle contexts for repeated shapes."""
        from astermind.engine.compute.fast_mode.predictor import Row

        stage = [0., 0.]
        communication = 0.
        prefill = prompt - prefix
        chunks, tail = divmod(prefill - 1, batch_tokens)
        tail += 1
        groups = []
        if chunks:
            groups.append((Row("prefill", batch_tokens, prefix + ((chunks - 1) * batch_tokens) // 2,
                               0, 0), chunks))
        groups.append((Row("prefill", tail, prompt - tail, 0, 1), 1))
        if output > 1:
            groups.append((Row("decode", 1, prompt + (output - 2) // 2), output - 1))
        for row, repetitions in groups:
            computation, comm = self._quote(row)
            for index, seconds in enumerate(computation):
                stage[index] += seconds * repetitions
            communication += comm * repetitions
        return tuple(stage), communication

    def _spans(self, cell_id, at_s, work, stage_compute_s, communication_s, executor):
        if self.pp_bytes_per_row is None:
            program = executor.pricing.program
            self.pp_bytes_per_row = sum(
                transfer.per_row_bytes for boundary in program.boundaries
                for phase in boundary for transfer in phase if transfer.operation == "send_recv"
            )
        first_end = at_s + stage_compute_s[0]
        link_end = first_end + communication_s
        done = link_end + stage_compute_s[1]
        spans = self.ledger.compute_spans(cell_id, work, ((at_s, first_end), (link_end, done)))
        pp_bytes = self.pp_bytes_per_row * sum(tokens for _, tokens in work)
        if pp_bytes:
            spans += self.ledger.pp_spans(cell_id, first_end, link_end, pp_bytes)
        return done, spans

    def preview(self, cell_id, request_row, route, *, now_s, prefix_tokens, concurrency, batch_tokens, executor):
        """Combine actual committed demand with one speculative candidate request."""
        if self.executor is None:
            if not executor._fixed_cell():
                raise ValueError("energy service quote requires the fixed Final K3 Cell")
            self.executor = executor
        prompt, output = request_row["prompt_tokens"], request_row["output_tokens"]
        prefix = min(prefix_tokens, prompt - 1)
        stage, communication = self._quote_service(prompt, output, prefix, batch_tokens)
        absolute_now = now_s + self.offset_s
        ready = route["absolute_end_s"]
        starts = max(ready, self.active_until.get(cell_id, absolute_now))
        releases = sorted(
            reservation.finish_s for reservation in self.reservations[cell_id].values()
            if reservation.arrival_s <= ready and reservation.finish_s > ready
        )
        if len(releases) >= concurrency:
            starts = max(starts, releases[len(releases) - concurrency])
        token_work = ((prefix, prompt - prefix + max(0, output - 1)),)
        done, spans = self._spans(cell_id, starts, token_work, stage, communication, executor)
        spans += self.ledger.link_spans(route["hops"])
        prediction = self.ledger.min_soc(cell_id, absolute_now, starts, done, spans)
        self.preview_count += 1
        return prediction, Reservation(ready, done)

    def accept(self, cell_id, request_id, reservation, now_s, route):
        self.transmit(now_s, route)
        self.reservations[cell_id][request_id] = reservation
        self.accept_count += 1

    def transmit(self, now_s, route):
        self.ledger.commit(now_s + self.offset_s, self.ledger.link_spans(route["hops"]))

    def complete(self, cell_id, request_id):
        self.reservations[cell_id].pop(request_id, None)

    def launch_batch(self, cell_id, now_s, components, record, executor):
        """Commit energy from actual scheduled rows before later arrivals are scored."""
        if record["communication_pricing"] == "runtime":
            raise ValueError("energy accounting requires Final's fixed-cell communication quote")
        at_s = now_s + self.offset_s
        token_work = tuple((row.history, row.query) for row in components.rows)
        done, spans = self._spans(
            cell_id, at_s, token_work, components.stage_compute_s, record["communication_s"], executor,
        )
        self.ledger.commit(at_s, spans)
        self.active_until[cell_id] = done
        self.actual_batches += 1

    def result(self, sim_end_s):
        values = self.ledger.snapshot(self.offset_s + sim_end_s)
        minima = {sat_id: battery.minimum_observed_j / battery.profile.battery_capacity_j
                  for sat_id, battery in self.ledger.batteries.items()}
        return dict(provenance=self.ledger.provenance, previews=self.preview_count,
                    accepted=self.accept_count, actual_batches=self.actual_batches,
                    committed_compute_j=self.ledger.committed_compute_j,
                    committed_link_j=self.ledger.committed_link_j,
                    minimum_observed_soc=min(minima.values()), observed_minima=minima,
                    at_replay_start_soc=self.initial_soc,
                    minimum_final_soc=min(values.values()), final_soc=values,
                    service_quote_cache=self._quote_service.cache_info()._asdict())
