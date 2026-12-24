"""Bind eligible Fast communication paths before pricing the current batch."""

from collections import Counter
from copy import deepcopy
from itertools import permutations
from time import perf_counter

from astermind.builder.config.communication import DEFAULT_ALGORITHMS
from astermind.engine.clock import Time
from astermind.engine.comm import registered_profiles as profiles
from astermind.engine.comm._vendor.inter_mean.mean import mean_frame_budget
from astermind.engine.comm.frame_surrogate import NoRouteError
from astermind.engine.comm.intra_hierarchy import classify_participants
from astermind.engine.comm.path_budget import _capacity_contract, path_budget
from astermind.engine.comm.planner import plan_communication
from .quote import BatchCommunication
from .frame_quote import FrameQuoteMemo


class UnsupportedFormation(ValueError):
    pass


class LocalLane:
    """Bind one homogeneous SU lane, including its byte-dependent protocol."""

    def __init__(self, route, policy, card, port):
        self.bandwidth_gbps = route['bandwidth_gbps']
        self.latency_ns = route['latency_ns']
        self.bandwidth = route['bandwidth_gbps'] * 125
        self.latency = route['latency_ns'] / 1000
        self.policy = policy
        self.cards = (card, card)
        self.port = port
        self.select = profiles.registered(card, 'send_recv', 'send_recv', profiles.LINKS[card]).protocol_policy.select
        self.protocols = {}

    def _entry(self, size):
        protocol, _ = self.select(size)
        if protocol not in self.protocols:
            timing, = profiles.p2p_timing(size, 'single_su', self.cards, self.policy)
            bandwidth = min(self.bandwidth, self.port, timing['rate'] or self.bandwidth)
            parameters = dict(timing['parameters'], ring_bw_bytes_per_us=bandwidth,
                              packet_bw_bytes_per_us=bandwidth,
                              link_latency_us=max(self.latency, timing['phase_fixed_us']),
                              wire_efficiency=timing['wire_efficiency'])
            model = profiles.upstream_theory().TheoryDerivedSurrogate(**parameters)
            self.protocols[protocol] = model, timing['credits'], timing['startup_us']
        return self.protocols[protocol]

    def startup(self, size):
        return profiles.elapsed_ns(self._entry(size)[2]) * 10**9

    def ticks(self, size, include_startup):
        model, credits, startup = self._entry(size)
        duration = model.predict(size, 2, 'ring', credits,
                                 startup_us=startup if include_startup else 0., collective='sendrecv')
        return profiles.elapsed_ns(duration) * 10**9


class InterLane:
    """Freeze directed path constants while applying COMM_Backend framing to each payload."""

    def __init__(self, quote, route):
        routes, policy = quote.routes, quote.runtime.policy
        self.settings = policy.inter_parameters
        links = []
        for edge in routes.route_resources(route):
            if edge['source_owner'] == edge['target_owner']:
                continue
            if edge['shared_pools'] or {edge['source_owner'], edge['target_owner']} & routes.ground_owners:
                raise UnsupportedFormation('shared or ground path needs the general communication estimator')
            key = edge['resource_key']
            attrs = {**edge['attributes'], **policy.resource_profiles.get(key[0], {})}
            _, applied = _capacity_contract(attrs, policy.runtime_capacity_basis)
            links.append((quote.capacities[key], applied))
        if not links:
            raise UnsupportedFormation('missing directed ISL route')
        budget = path_budget(routes, route, 1, policy)
        self.fixed_ticks = Time.from_ns(budget['startup']).ticks + Time.from_ns(budget['tail']).ticks
        by_contract = {}
        for capacity, applied in links:
            by_contract[applied] = min(capacity, by_contract.get(applied, capacity))
        self.links = tuple(sorted((capacity, applied) for applied, capacity in by_contract.items()))
        self.signature = self.fixed_ticks, self.links

    def ticks(self, size, frames):
        settings = self.settings
        wire_bytes = frames.get(size)
        if wire_bytes is None:
            wire_bytes = mean_frame_budget(size, settings).ethernet_time_bytes
            frames[size] = wire_bytes
        rates = []
        for capacity, applied in self.links:
            demand = 1.
            if 'framing' not in applied:
                demand *= wire_bytes / size
            if 'mapping' not in applied:
                demand /= settings.mapping_efficiency
            if settings.fec.enabled and 'fec' not in applied:
                demand *= settings.fec.n / settings.fec.k
            rates.append(capacity / demand)
        return self.fixed_ticks + Time.from_ns(max(size / min(rates), 1e-6)).ticks


class BoundCommunicationPlan:
    """Bind lane costs to one frame and price the current batch by exact payload."""

    def __init__(self, pricing, *, direct_factory=None):
        self.pricing = pricing
        self.direct_factory = direct_factory
        self.runtime = pricing.runtime
        self.policy = self.runtime.policy.model_dump_json()
        # Pydantic freezes assignment, but dictionaries remain mutable.
        # Keep an independent snapshot, including nested cell policies.
        self._policy_fields = deepcopy(vars(self.runtime.policy))
        self._hierarchy = self.runtime.policy.intra_hierarchy
        self.templates = getattr(self.runtime, 'fast_lane_templates', {})
        self.stats = Counter()
        self.local = {}
        self.inter = {}
        self.pairs = {}
        self.programs = {}
        self.send_prices = {}
        self.groups = {}
        self.local_classes = {}
        self.routes = None
        self.capacities = None
        self.prepare_ms = 0.
        self._shape_prices = {}
        self._binding = None
        self._partial = FrameQuoteMemo()
        self._requires_quote = set()
        self._cacheable = False

    def _isolated(self):
        # The regular fixed-topology host uses RuntimeCommunication with
        # shared_bandwidth=False. Active work is checked separately.
        return (getattr(self.runtime, "static_timing", False)
                or getattr(self.runtime, "shared_bandwidth", True) is False)

    def resources_available(self):
        # StaticCommunication schedules independent completions. Pending
        # deliveries have no bandwidth reservations and cannot affect a quote.
        return not self.runtime.active and (not self.runtime.tasks or
                                            getattr(self.runtime, "static_timing", False))

    def _template(self, key, create):
        # Share immutable formulas. Route discovery still runs on each frame.
        key = self.policy, key
        template = self.templates.get(key)
        if template is None:
            template = create()
            if len(self.templates) < 512:
                self.templates[key] = template
        return template

    def _initialize(self, quote):
        runtime = self.runtime
        from astermind.engine.comm.target_network import TargetRoutes
        from astermind.engine.state.device_network import DeviceNetworkState

        net = getattr(getattr(runtime.network, 'host', None), 'net', None)
        target_routes = (type(quote.routes) is TargetRoutes and type(net) is DeviceNetworkState
                         and quote.routes.routing_policy in ('min_hops', 'min_propagation'))
        fixed_network = (target_routes
                and net.physical is None and len(net.environment_times) == 2
                and not (net.calendars or net.disabled_device_links or net.failed_device_links or net.active_faults))
        frame_bound = ((target_routes or getattr(quote.routes, "frame_bound_paths", False)) and
                       quote.routes.frame.valid_until_s is not None and
                       quote.time < quote.routes.frame.valid_until_s)
        if not (fixed_network or frame_bound):
            raise UnsupportedFormation('timing reuse requires a fixed network or frame-bound paths')
        policy = runtime.policy
        expected = type(policy)(ep_strategy=policy.ep_strategy, default_hardware_id=policy.default_hardware_id,
                                cell_policies=policy.cell_policies, gpu_hardware=policy.gpu_hardware,
                                gpu_port_gbps=policy.gpu_port_gbps, link_bandwidth_factors=policy.link_bandwidth_factors)
        # ISL processing is a scenario coefficient in each bound directed lane.
        expected = expected.model_copy(update={'inter_parameters': expected.inter_parameters.model_copy(
            update={'hop_processing_us': policy.inter_parameters.hop_processing_us})})
        if policy != expected or policy.runtime_protocol != 'inter_reference':
            raise UnsupportedFormation('communication policy requires the general estimator')
        cell_policy = policy.cell_policies.get(self.pricing.cell_id)
        # A UI preset may spell out the built-in algorithms. Explicit defaults
        # resolve to the same operations; preserve custom algorithm fallback.
        inter = cell_policy.algorithms.get("inter_satellite", {}) if cell_policy else {}
        self.explicit_defaults = bool(inter)
        if inter and (not getattr(runtime, "static_timing", False)
                      or self.pricing.program.dp != 1 or any(self.pricing.program.experts)
                      or cell_policy.intra_mode not in (None, "surrogate")
                      or any(DEFAULT_ALGORITHMS.get(op) != alg for op, alg in inter.items())):
            raise UnsupportedFormation('custom inter-satellite algorithms require the general estimator')
        self.default_card = ((cell_policy.hardware_id if cell_policy else None)
                             or policy.default_hardware_id)
        if inter and (self.default_card != "nvidia_h200" or
                      any(card != self.default_card for card in policy.gpu_hardware.values())):
            raise UnsupportedFormation("explicit defaults require a homogeneous H200 deployment")
        self.fixed_device_network = fixed_network
        self.static_direct_network = fixed_network or getattr(quote.routes, 'frame_bound_paths', False)
        self.routes = quote.routes
        # Runtime replaces the entire mapping when it replaces the Frame.
        self.capacities = quote.capacities
        self.revision = quote.routes.frame.revision
        self.deadline = quote.routes.frame.valid_until_s
        self.hierarchical_owners = frozenset(
            node.satellite_id for node in quote.routes.frame.node_states.values()
            if node.attributes.get('intra_hierarchy'))
        self.cell_owners = {quote.routes.topology.devices[rank].satellite for rank in self.pricing.devices}
        self.local.clear()
        self.inter.clear()
        self.pairs.clear()
        self.programs.clear()
        self.send_prices.clear()
        self.groups.clear()
        self.local_classes.clear()
        # Bound operators are pure functions of payload for this admitted
        # frame. Invalidate on every rebind, including a failed rebind.
        self._lane_ticks = {}

    def lanes(self, quote, source, target):
        pair = source, target
        if pair in self.pairs:
            return self.pairs[pair]
        route = quote.routes.route(source, target, 1)
        devices = quote.routes.topology.devices
        path = route['path']
        if len({devices[node].satellite for node in path}) == 1:
            policy = quote.runtime.policy
            cards = {policy.gpu_hardware.get(rank, self.default_card) for rank in (source, target)}
            if len(cards) != 1:
                raise UnsupportedFormation('heterogeneous GPU links require the general estimator')
            card, = cards
            edges = tuple(quote.routes.route_resources(route))
            if (len(path) not in (2, 3)
                    or (len(path) == 3 and devices[path[1]].kind != 'switch')
                    or any(devices[node].kind != 'gpu' for node in (source, target))
                    or card not in profiles.LINKS
                    or any(edge['shared_pools'] or
                           edge['attributes'].get('comm_technology') not in (None, profiles.LINKS[card])
                           for edge in edges)
                    or (devices[source].satellite in self.hierarchical_owners
                        and classify_participants(quote.routes.frame, (source, target))[0] != 'single_su')):
                raise UnsupportedFormation('requires one homogeneous scale-up fabric without shared pools')
            port = min(profiles.gpu_port_bandwidth(rank, card, policy) for rank in (source, target))
            key = card, route['bandwidth_gbps'], route['latency_ns'], port
            if key not in self.local:
                self.local[key] = self._template(('local', *key),
                    lambda: LocalLane(route, policy, card, port))
            price = self.local[key], False
        else:
            if any(devices[node].satellite not in self.cell_owners for node in path):
                raise UnsupportedFormation('path leaves the deployed Cell')
            lane = InterLane(quote, route)
            lane = self._template(('inter', lane.signature), lambda: lane)
            price = self.inter.setdefault(lane.signature, lane), True
        self.pairs[pair] = price
        return price

    def _local_group(self, quote, ranks):
        if ranks not in self.groups:
            lanes = {self.lanes(quote, a, b) for a, b in permutations(ranks, 2)}
            if len(lanes) != 1 or next(iter(lanes))[1]:
                raise UnsupportedFormation('TP group is not one homogeneous direct fabric')
            self.groups[ranks] = next(iter(lanes))[0]
        return self.groups[ranks]

    def _operation(self, quote, transfer):
        op = transfer.operation
        key = op, transfer.ranks
        if key in self.programs:
            return self.programs[key]
        ranks = tuple(self.pricing.devices[rank] for rank in transfer.ranks)
        size = len(ranks)
        if op == 'send_recv' and size == 2:
            lane, cross = self.lanes(quote, *ranks)
            # Equal InterLane signatures have the same physical parameters.
            # Count every transfer, but evaluate each payload only once in
            # this batch, including equivalent rank pairs on a PP boundary.
            if (lane, cross) not in self.send_prices:
                self.send_prices[lane, cross] = lambda n, frames: lane.ticks(n, frames if cross else True)
            program = self.send_prices[lane, cross]
        elif op in ('broadcast', 'all_reduce', 'all_gather', 'reduce_scatterv') and size in (2, 4, 8):
            lane = self._local_group(quote, ranks)
            descriptor = op, size, lane
            if descriptor not in self.local_classes:
                registered_ring = op in ('all_reduce', 'all_gather')
                # A collective can move from explicit waves to the registered
                # profile as its payload grows. Only bind the registered rule;
                # byte sizes it does not accept keep the ordinary quote.
                probe_bytes = 65536 if registered_ring else size
                prototype = self.pricing._operator(op, transfer.ranks, probe_bytes)
                plan = plan_communication(self.runtime.network, self.runtime.policy, prototype, quote.time, quote.routes)
                if (registered_ring and not plan.waves and
                        plan.estimate.mode == 'intra_ring' and plan.selection['scope'] == 'single_su'
                        and plan.selection['algorithm'] == 'ring'):
                    program = self._template(('whole_ring', *descriptor),
                        lambda: profiles.bind_registered_ring(prototype, plan.policy, lane.cards[0],
                                                              lane.bandwidth_gbps, lane.latency_ns, lane.port))
                    self.local_classes[descriptor] = self.programs[key] = program
                    return program
                if registered_ring:
                    # For widths absent from the pinned H200 whole-collective
                    # selector, Comm uses a ring of explicit equal P2P waves
                    # for every evenly partitioned payload. Verify that plan
                    # before binding. Never extrapolate a two-GPU prediction.
                    from src.kernel.launch_config.nvidia_h200.collective_rules import COLLECTIVE_RULES
                    # A private fixed DeviceNetwork also uses the same explicit
                    # waves in Fast Mode. Keep checks for active tasks, frame
                    # revision, policy and topology on every quote.
                    if (not (getattr(self.runtime, "static_timing", False)
                             or (self.fixed_device_network and self._isolated()))
                            or lane.cards[0] != 'nvidia_h200' or size in COLLECTIVE_RULES.participant_counts
                            or plan.estimate.mode != 'explicit_layered' or not plan.local_runtime):
                        raise UnsupportedFormation('collective uses payload-dependent planning')
                divisor = size if op in ('all_reduce', 'reduce_scatterv') else 1
                expected = {'broadcast': 1, 'all_reduce': 2 * (size - 1),
                            'all_gather': size - 1, 'reduce_scatterv': size - 1}[op]
                if (not plan.local_runtime or len(plan.waves) != expected
                        or plan.selection['scope'] != 'single_su'
                        or plan.selection['algorithm'] != ('direct' if op == 'broadcast' else 'ring')
                        or any(not wave or any(amount != probe_bytes // divisor for _, amount in wave) for wave in plan.waves)):
                    raise UnsupportedFormation('unrecognized local collective waves')

                # This trial replaces the verified single-SU H200 eight-rank
                # ring only. Broadcast, PP sends and other formations keep
                # their original paths. ProtoBridge prices the whole call.
                if (registered_ring and size == 8 and lane.cards[0] == 'nvidia_h200'
                        and lane.latency_ns == 0 and lane.bandwidth_gbps == 900
                        and lane.port == 450000):
                    model = profiles.upstream_theory().make_h200_ring_theory()
                    credits = profiles.registered('nvidia_h200', op, 'ring', 'nvlink').credits
                    collective = {'all_reduce': 'allreduce', 'all_gather': 'allgather'}[op]
                    # AllGather payload is the input shard per rank. AllReduce
                    # payload is already the entire input tensor per rank.
                    scale = size if op == 'all_gather' else 1
                    def whole_tp8(n, frames):
                        us = model.predict(n * scale, size, 'ring', credits,
                                           collective=collective)
                        return profiles.elapsed_ns(us) * 10**9
                    self.local_classes[descriptor] = self.programs[key] = whole_tp8
                    return whole_tp8

                def uniform(n, frames):
                    if n % divisor:
                        return None
                    return lane.startup(n) + expected * lane.ticks(n // divisor, False)

                self.local_classes[descriptor] = uniform
            program = self.local_classes[descriptor]
        else:
            raise UnsupportedFormation(f'{op} at width {size} needs the general communication estimator')
        self.programs[key] = program
        return program

    def prepare(self):
        self._partial = FrameQuoteMemo()
        self._requires_quote = set()
        self._cacheable = False
        stamp = perf_counter()
        quote = BatchCommunication(self.runtime)
        self._initialize(quote)

        def bind(transfer):
            try:
                return transfer, self._operation(quote, transfer)
            except (UnsupportedFormation, NoRouteError):
                if self.explicit_defaults:
                    raise UnsupportedFormation("explicit defaults need a fully bound formation")
                return transfer, None

        self.inputs = tuple(map(bind, self.pricing.program.input_transfers))
        self.stages = tuple(tuple((bind(t), count) for t, count in stage) for stage in self.pricing.stages)
        self.boundaries = tuple(tuple(tuple(map(bind, phase)) for phase in boundary)
                                for boundary in self.pricing.program.boundaries)
        # A PP wave is timed by its slowest rank. Different rank pairs
        # may share one physical cost function. Discard duplicate terms
        # only within this max, keeping every phase and payload rule.
        self.maxima = tuple(tuple(self._distinct_terms(phase) for phase in boundary)
                            for boundary in self.boundaries)
        self.direct = None
        policy = self.runtime.policy
        if (self.direct_factory is not None and self.static_direct_network and self.default_card == 'nvidia_h200'
                and not (policy.cell_policies or policy.gpu_hardware or policy.gpu_port_gbps
                         or self.cell_owners & self.hierarchical_owners)):
            try:
                self.direct = self.direct_factory(self, quote)
            except (UnsupportedFormation, NoRouteError):
                self.stats['direct_fallback'] += 1
        # Never cache a price produced by a generic estimator or a partial
        # binding. RankProgram and placement belong to this executor. Every
        # directed edge is rebound before comparing actual cost functions,
        # including each EP peer. Equal deadlines or satellite IDs alone
        # are insufficient. Retain objects rather than recyclable id()s.
        self._cacheable = (
            self._isolated()
            and (not any(self.pricing.program.experts) or self.direct is not None)
            and all(f is not None for _, f in self.inputs)
            and all(f is not None for stage in self.stages for (_, f), _ in stage)
            and all(f is not None for b in self.boundaries for wave in b for _, f in wave)
        )
        binding = (self.pricing.program, tuple(self.pairs.items()),
                   tuple(self.local_classes.items()), type(self.direct))
        if not self._cacheable or binding != self._binding:
            self._shape_prices.clear()
        self._binding = binding
        self.prepare_ms = (perf_counter() - stamp) * 1000

    @staticmethod
    def _distinct_terms(phase):
        seen = set()
        terms = []
        for transfer, evaluate in phase:
            key = (evaluate, transfer.replica, transfer.per_row_bytes, transfer.logits,
                   transfer.split_rows, transfer.requires_multirow)
            if evaluate is None or key not in seen:
                terms.append((transfer, evaluate))
                seen.add(key)
        return tuple(terms)

    def price(self, batch, observe=None):
        runtime = self.runtime
        routes = runtime._refresh()
        if (routes is not self.routes or routes.frame.revision != self.revision or not self.resources_available()
                or vars(runtime.policy) != self._policy_fields
                or runtime.policy.intra_hierarchy is not self._hierarchy
                or runtime.capacities is not self.capacities):
            raise UnsupportedFormation('prepared communication paths require the admitted frame and private resources')
        # These are the complete variable inputs to Transfer.payload and
        # DirectGroups._histograms. DP totals alone would alias distinct
        # replica distributions. Observers require all original calls.
        shape = None
        if self._cacheable and observe is None:
            shape = tuple(batch.replica_tokens), tuple(batch.replica_logits)
            cached = self._shape_prices.get(shape)
            if cached is not None:
                self.stats["shape_hits"] += 1
                return cached, self.deadline
        if (observe is None and (not self._cacheable or shape in self._requires_quote)
                and self._isolated()):
            # Even one non-bindable transfer requires the original Comm
            # planner. Keep its route witnesses and replay its LRU touches
            # on every hit. This table is never carried across frames.
            key = tuple(batch.replica_tokens), tuple(batch.replica_logits)
            hits = self._partial.hits
            def build(quote):
                before = self.stats["ordinary_fallback"]
                result = self._evaluate(batch, None, None, quote)
                return result, self.stats["ordinary_fallback"] - before
            result, fallback = self._partial.price(BatchCommunication(runtime), key, build)
            if self._partial.hits != hits:
                self.stats["partial_hits"] += 1
                if fallback:
                    self.stats["partial_cached_ordinary"] += 1
            return result
        return self._evaluate(batch, observe, shape, None)

    def _evaluate(self, batch, observe, shape, reference):
        runtime = self.runtime
        prices, frames = {}, {}
        program = self.pricing.program

        def duration(bound):
            nonlocal reference
            transfer, evaluate = bound
            payload = transfer.payload(batch, program.tp)
            if not payload:
                return 0.
            key = evaluate or (transfer.operation, transfer.ranks), payload
            if key not in prices:
                ticks = None
                if evaluate is not None:
                    ticks = self._lane_ticks.get(key)
                    if ticks is None:
                        ticks = evaluate(payload, frames)
                        if ticks is not None and len(self._lane_ticks) < 256:
                            self._lane_ticks[key] = ticks
                if ticks is None:
                    if reference is None:
                        reference = BatchCommunication(runtime)
                    ticks = reference(self.pricing._operator(transfer.operation, transfer.ranks, payload)).ticks
                    self.stats['ordinary_fallback'] += 1
                prices[key] = ticks
            if observe is not None:
                observe(transfer, payload, prices[key])
            return prices[key] / 10**18

        total = max(map(duration, self.inputs), default=0.)
        for stage, (ordinary, boundary, groups) in enumerate(zip(
                self.stages, self.boundaries if observe is not None else self.maxima, program.experts, strict=True)):
            per_replica = [0.] * program.dp
            for bound, count in ordinary:
                per_replica[bound[0].replica] += count * duration(bound)
            total += max(per_replica)
            if groups:
                if self.direct is not None:
                    total += self.direct.price(stage, batch, prices, frames)
                else:
                    if reference is None:
                        reference = BatchCommunication(runtime)
                    total += max(self.pricing._expert_seconds(reference, group, batch) for group in groups)
            total += sum(max(map(duration, phase), default=0.) for phase in boundary)
        if shape is not None and reference is not None:
            # A registered profile can decline a particular payload.
            if len(self._requires_quote) < 1024:
                self._requires_quote.add(shape)
        if shape is not None and reference is None:
            if len(self._shape_prices) >= 1024:
                self._shape_prices.clear()
            self._shape_prices[shape] = total
            self.stats["shape_inserts"] += 1
        return total, self.deadline
