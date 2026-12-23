"""Physical events and callbacks on the authoritative integer clock.

Communication progress, retry and completion belong solely to Comm.
"""
import heapq
from astermind.engine.clock import Time, ClockLog


class _EventEngine:
    def __init__(self, spec, environment):
        from astermind.engine.control import current_controller
        self.controller = current_controller()
        self.spec, self.env, self.net = spec, environment, environment.network
        end = environment.time['end_s']
        self.end = Time(end) if end is not None else None
        if spec.time_horizon_s is not None:
            limit = Time(spec.time_horizon_s)
            self.end = limit if self.end is None else min(self.end, limit)
        self.heap, self.log = [], ClockLog()
        self.request_driver = None
        self.sequence, self.now = 0, Time()
        self._integer_keys = False

    def use_integer_keys(self):
        """The same total order on the private heap, without float dispatch."""
        if self.controller or self.now or self._integer_keys:
            raise ValueError("integer event keys require a fresh offline host")
        self.heap[:] = [(event[0].ticks, *event[1:]) for event in self.heap]
        self._integer_keys = True

    def push(self, time, priority, kind, request_id=None, payload=None):
        time = time if isinstance(time, Time) else Time(time)
        if time < self.now:
            raise RuntimeError("event scheduled in the past")
        self.sequence += 1
        heapq.heappush(self.heap, (time.ticks if self._integer_keys else time, priority, self.sequence, kind, request_id, payload))

    def run(self, *, stop_when=None):
        integer = self._integer_keys
        driver = self.request_driver
        while True:
            queue = self.heap
            if driver is not None:
                if driver.heap and (not queue or driver.heap[0][:3] < queue[0][:3]):
                    queue = driver.heap
                # Drain all ties (including uploads and network completions)
                # before authorizing any new local scheduler decision.
                if not queue or queue[0][0] > (self.now.ticks if integer else self.now):
                    boundary = queue[0][0] if queue else None
                    if integer and boundary is not None:
                        boundary = Time.from_ticks(boundary)
                    if driver.advance(boundary):
                        continue
            if not queue:
                break
            # Drain callbacks at the last request's tick before ending the run.
            if stop_when is not None and queue[0][0] > (self.now.ticks if integer else self.now) and stop_when():
                break
            if self.controller and hasattr(self.controller, 'poll'):
                self.controller.poll(self)
            time, priority, sequence, kind, request_id, payload = heapq.heappop(queue)
            if integer:
                time = Time.from_ticks(time)
            if self.end is not None and time > self.end:
                break
            self.now = time
            if kind in {'link_state', 'network_update'} and (payload or {}).get('revision', 0) != self.net.revision:
                continue
            self.log.append(dict(time_s=time, kind=kind, request_id=request_id))
            if kind in {'link_state', 'topology_sample', 'network_update'}:
                policy = getattr(self, 'communication_policy', None)
                if policy is not None:
                    policy.network_changed()
                for runtime in getattr(self, "inference_networks", {}).values():
                    if runtime.tasks:
                        runtime.network_changed()
                continue
            getattr(self, 'on_' + kind)(None, payload)
        if self.end is not None and (stop_when is None or not stop_when()):
            self.now = self.end
        if self.controller:
            self.controller.finished(self)

    def close(self):
        self.heap.clear()

    def on_control_boundary(self, unused, payload):
        self.controller.checkpoint(self)

    def on_external_callback(self, unused, callback):
        callback()

    def on_fault_start(self, unused, payload):
        index, fault = payload
        self.on_fault_batch(unused, ((index, fault, False),))

    def on_fault_end(self, unused, payload):
        index, fault = payload
        self.on_fault_batch(unused, ((index, fault, True),))

    def on_fault_batch(self, unused, observations):
        from astermind.engine.setup.faults import fault_step_details
        self.net.observe_faults(observations, self.now)
        self.schedule_reallocation()
        for index, fault, restored in observations:
            self.log.append(dict(time_s=self.now, kind='fault_restored' if restored else 'fault_injected',
                                 **fault, **fault_step_details(fault, self.net.environment_times)))

    def schedule_reallocation(self):
        # Replaced graph versions must not accumulate future events or wake
        # route waiters after they have become obsolete.
        def keep(e):
            return e[3] not in {'link_state', 'network_update'} or (e[5] or {}).get('revision', 0) == self.net.revision
        self.heap[:] = [e for e in self.heap if keep(e)]
        heapq.heapify(self.heap)
        for event in self.net.events:
            if event['time_s'] >= self.now:
                self.push(event['time_s'], 0, 'link_state', None,
                          {**event, 'revision': self.net.revision})
        for frame in self.net.frames:
            if frame['time_s'] > self.now:
                self.push(frame['time_s'], 0, 'network_update', None, {'revision': self.net.revision})
