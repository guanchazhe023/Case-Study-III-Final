"""Conservative lookahead for private offline Scheduler processes."""


class AdmissionFence:
    def __init__(self, requests, horizon):
        # A global retry or not-yet-selected arrival can target any Cell.
        # Once selection is final, a pending upload or unmet parent can
        # only change the chosen Scheduler. No live steering or migration.
        self.arrivals = sorted(r.arrival_ns * 10**9 for r in requests)
        self.selected = 0
        self.pending = {}
        self.horizon = horizon

    def select(self, cell):
        self.selected += 1
        self.pending[cell] = self.pending.get(cell, 0) + 1

    def admit(self, cell):
        self.pending[cell] -= 1

    def permits(self, cell, end):
        # Selection happens at most once per request and never before
        # arrival. Thus no undecided input can join by end if the next
        # earliest possible arrival is later. Failed uploads conservatively
        # inhibit this Cell, including any delayed failure notifications.
        return (not self.pending.get(cell)
                and (self.horizon is None or end <= self.horizon)
                and (self.selected == len(self.arrivals)
                     or self.arrivals[self.selected] > end.ticks))
