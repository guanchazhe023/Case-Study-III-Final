"""Reuse the integer max-plus expressions between live ISL operations."""
from operator import itemgetter


class TransferCosts:
    """Compile one graph's local costs, without observing any link rates.

    Equal input prices in the seed are just a proposed partition. Re-expand
    the current representatives and check every input before using the tape.
    Every dominance decision that changed the dependency graph is guarded.
    All other maxima remain dynamic, including changes of critical path.
    """
    def __init__(self, prices):
        # Slot 0 is a constant zero, even when a sampled service was zero.
        reps = {}
        for i, price in enumerate(prices):
            reps.setdefault(price, i)
        self.inputs = tuple(reps.values())
        self.size = len(prices)
        self.remote = reps.get(None)
        self.expand = itemgetter(*(reps[x] for x in prices))
        self.values = [0, *reps]
        slots = {v: i+1 for i, v in enumerate(reps)}
        self.indices = tuple(slots[x] for x in prices)
        self.instructions = []
        self.guards = {}
        self.registers = {}

    def combine(self, a, b, maximum=False):
        if not a or not b:
            return a or b  # nonnegative services
        if maximum and a == b:
            return a
        if a > b:
            a, b = b, a
        key = a, b, maximum
        slot = self.registers.get(key)
        if slot is None:
            slot = self.registers[key] = len(self.values)
            left, right = self.values[a], self.values[b]
            self.values.append(max(left, right) if maximum else left + right)
            self.instructions.append(key)
        return slot

    def dominates(self, bound, delay, other):
        a = self.combine(bound, delay)
        decision = self.values[a] >= self.values[other]
        if a != other:
            self.guards[a, other] = decision
        return decision

    @classmethod
    def learn(cls, plan_type, graph, prices, descriptors):
        if (type(prices) is not tuple or len(prices) < 2
                or any(x is not None and (type(x) is not int or x < 0) for x in prices)):
            return None
        tape = cls(prices)
        tape.plan = plan_type.compile(graph, tape.indices, descriptors, tape=tape)
        if tape.plan is None:
            return None
        del tape.values, tape.indices, tape.registers
        return tape

    def evaluate(self, prices):
        if type(prices) is not tuple or len(prices) != self.size or self.expand(prices) != prices:
            return None
        values = [0]
        for index in self.inputs:
            value = prices[index]
            if (value is None) != (index == self.remote):
                return None
            if value is not None and (type(value) is not int or value < 0):
                return None
            values.append(value)
        for a, b, maximum in self.instructions:
            x, y = values[a], values[b]
            values.append((x if x >= y else y) if maximum else x + y)
        if any((values[a] >= values[b]) != expected for (a, b), expected in self.guards.items()):
            return None
        plan = self.plan
        edges = tuple(tuple((slot, values[i]) for slot, i in row) for row in plan.successors)
        return type(plan)(plan.descriptors, edges, plan.counts, tuple(values[i] for i in plan.tails))
