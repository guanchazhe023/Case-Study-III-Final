"""Bind the preceding step's static slots to the current native workload."""
from contextlib import contextmanager

from src.serving.kernel_lowering.lower_workload import KernelLoweringMemo, WorkloadNode


class SlotLoweringMemo(KernelLoweringMemo):
    """One bounded positional index in front of Uni3Sim's native LRU.

    Slot numbers are hints. Only the original exact contract and hardware
    authorize spec reuse. Graph edges, sources and memory are bound anew.
    """
    def __init__(self, counters):
        super().__init__()
        self.counters = counters
        self.spec_slots = self.call_slots = ()
        self.next_specs = self.next_calls = None

    @contextmanager
    def step(self):
        self.next_specs, self.next_calls = [], []
        try:
            yield
            self.spec_slots, self.call_slots = self.next_specs, self.next_calls
        finally:
            self.next_specs = self.next_calls = None

    def lower(self, node, logical_node_contract, hardware, build_specs):
        slots = self.next_specs
        if slots is None or len(slots) >= self._max_entries:
            return super().lower(node, logical_node_contract, hardware, build_specs)
        if len(slots) < len(self.spec_slots):
            entry = self.spec_slots[len(slots)]
            contract, device, specs = entry
            if (device is hardware and isinstance(node, WorkloadNode)
                    and type(logical_node_contract) is tuple and contract == logical_node_contract):
                slots.append(entry)
                self._hit_count += 1
                self.counters["spec_hits"] += 1
                return specs
        specs = super().lower(node, logical_node_contract, hardware, build_specs)
        slots.append((logical_node_contract, hardware, specs))
        return specs

    def bind_call(self, call_id, spec, pool, rank, resource, source, dependencies):
        slots = self.next_calls
        if slots is not None and len(slots) < len(self.call_slots):
            entry = self.call_slots[len(slots)]
            template, old_pool, old_rank, old_resource = entry
            if (template.kernel_spec is spec and old_pool == pool
                    and old_rank == rank and old_resource == resource):
                slots.append(entry)
                self.call_template_hits += 1
                self.counters["call_hits"] += 1
                return template.bind_source_call(call_id, source, dependencies)
        call = super().bind_call(call_id, spec, pool, rank, resource, source, dependencies)
        if slots is not None and len(slots) < self._max_entries:
            slots.append((call, pool, rank, resource))
        return call
