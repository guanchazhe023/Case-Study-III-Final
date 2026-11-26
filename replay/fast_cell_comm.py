"""Short-circuit proven hits in the archived fixed-Cell communication estimator."""

from collections import OrderedDict
from pickle import dumps


def install(communication, *, verify=False):
    original_price = communication.price
    cache_limit = 512
    equivalent_layouts = {}

    def shared_layout_cache(runtime, executor, routes, predictor):
        # The archived replay constructs every isolated Cell from the same
        # hash-verified static scenario. Compare the instantiated directional
        # topology and rank placement before allowing reuse between Cells.
        if runtime.policy.cell_policies:
            return None
        frame = routes.frame
        placements = sorted((pool, rank, placement.gpu_device_id)
                            for (_, pool, rank), placement in executor.placements.items())
        signature = dumps((predictor.model['hidden_size'], predictor.model['vocab_size'],
                           predictor.ranges, placements, frame.node_states,
                           frame.established_topology_graph, frame.shared_capacity_pools_bps,
                           runtime.capacities, runtime.policy.model_dump_json(),
                           runtime.policy.intra_hierarchy), protocol=5)
        return equivalent_layouts.setdefault(signature, OrderedDict())

    def price(self, batch, pool_name):
        runtime, executor = self.runtime, self.executor
        network = runtime.network.host.net
        if (not self.reuse_intra or self.verify_intra or network.physical is not None
                or len(network.environment_times) != 2 or network.calendars
                or network.disabled_device_links or network.failed_device_links or network.active_faults
                or runtime.active or runtime.tasks):
            return original_price(self, batch, pool_name)

        routes = runtime._refresh()
        if (self._fast_frame is not routes.frame or self._fast_policy is not runtime.policy
                or self._fast_placements is not executor.placements
                or self._fast_revision != network.revision):
            self._fast_batches.clear()
            self._shared_batches = shared_layout_cache(runtime, executor, routes, self.predictor)
            self._fast_frame, self._fast_policy = routes.frame, runtime.policy
            self._fast_placements, self._fast_revision = executor.placements, network.revision

        key = pool_name, batch.tokens, batch.request_count
        # Leave terminal timing and unusually large requests to the old local
        # path, which applies payload and horizon eligibility per operation.
        cache = self._fast_batches
        if self._shared_batches is not None and 0 < batch.tokens <= 16384:
            if network.end_s.ticks - executor.loop.now_s.ticks > 10**18:
                cache = self._shared_batches
        cached = cache.get(key)
        if cached is not None:
            self.stats['fast_batch_hits'] += 1
            cache.move_to_end(key)
            if verify and original_price(self, batch, pool_name) != cached:
                raise AssertionError(f'Fixed Cell communication changed for {key}')
            return cached

        # Use the exact original algorithm, placement, route, wave and byte rules.
        result = original_price(self, batch, pool_name)
        self.stats['fast_batch_misses'] += 1
        cache[key] = result
        if len(cache) > cache_limit:
            cache.popitem(last=False)
        return result

    original_init = communication.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._fast_batches = OrderedDict()
        self._shared_batches = None
        self._fast_frame = self._fast_policy = self._fast_placements = None
        self._fast_revision = None
        self.stats.update(fast_batch_hits=0, fast_batch_misses=0)

    communication.__init__ = init
    communication.price = price
