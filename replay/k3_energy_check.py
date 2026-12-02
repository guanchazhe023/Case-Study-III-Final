"""Fast checks for the energy ledger's physical boundaries and causality."""

from copy import deepcopy
import unittest

from k3_energy import EnergyLedger, PowerSpan
from k3_energy_profile import change_points


def control():
    return dict(
        schema="final-k3-energy-v1", epoch_utc="2026-08-12T15:30:00Z", start_s=0, end_s=8,
        provenance="analytic control", cells={"c": ["a", "b"]},
        profiles={"control": dict(battery_capacity_j=1_000, solar_array_w=200, standby_w=100,
                                  initial_soc=.5, charge_efficiency=.8, discharge_efficiency=.5,
                                  compute_j_per_flop=1e-6, link_j_per_byte=1.)},
        satellites={"a": dict(profile="control", sun_changes=[[0, True], [2, False], [4, True]]),
                    "b": dict(profile="control", sun_changes=[[0, True]])},
        k3_demand=dict(linear_flops_per_token=2, quadratic_flops_coefficient=1, stage_flop_shares=[.5, .5]),
    )


class EnergyChecks(unittest.TestCase):
    def setUp(self):
        self.ledger = EnergyLedger(control(), coverage_start_s=0., coverage_end_s=8.)

    def test_shadow_dynamic_demand_and_later_recovery(self):
        ledger = self.ledger
        ledger.commit(1., [PowerSpan("a", 2., 4., compute_j=40., link_j=80.)])
        self.assertAlmostEqual(ledger.min_soc("c", 1., 2., 7., ()), .02)
        self.assertAlmostEqual(ledger.snapshot(6.)["a"], .18)
        self.assertAlmostEqual(ledger.snapshot(8.)["b"], 1.)
        self.assertAlmostEqual(ledger.batteries["a"].minimum_observed_j, 20.)
        self.assertEqual((ledger.committed_compute_j, ledger.committed_link_j), (40., 80.))

    def test_rejected_candidate_leaves_only_actual_energy(self):
        ledger = self.ledger
        rejected = PowerSpan("a", 1., 2., compute_j=700.)
        self.assertAlmostEqual(ledger.min_soc("c", 1., 1., 4., (rejected,)), 0.)
        self.assertAlmostEqual(ledger.min_soc("c", 1., 2., 4., ()), .26)
        self.assertAlmostEqual(ledger.snapshot(2.)["a"], .66)
        self.assertAlmostEqual(ledger.batteries["a"].minimum_observed_j, 500.)

    def test_route_charges_modeled_satellite_at_each_hop(self):
        ledger = self.ledger
        hops = [{"source_node_id": "relay", "target_node_id": "a", "payload_bytes": 25,
                 "start_s": 2., "finish_s": 3.},
                {"source_node_id": "a", "target_node_id": "b", "payload_bytes": 25,
                 "start_s": 3., "finish_s": 4.}]
        ledger.commit(1., ledger.link_spans(hops))
        end = ledger.snapshot(4.)
        self.assertAlmostEqual(end["a"], .16)
        self.assertAlmostEqual(end["b"], .77)

    def test_missing_horizon_and_past_activity_are_rejected(self):
        malformed = deepcopy(control())
        malformed["satellites"]["a"]["sun_changes"] = []
        with self.assertRaises(ValueError):
            EnergyLedger(malformed, coverage_start_s=0., coverage_end_s=8.)
        with self.assertRaises(ValueError):
            self.ledger.min_soc("c", 7., 8., 9., ())
        self.ledger.snapshot(3.)
        with self.assertRaises(ValueError):
            self.ledger.commit(3., [PowerSpan("a", 2., 4., compute_j=10.)])

    def test_sunlight_calendar_handles_adjacent_and_empty_intervals(self):
        self.assertEqual(change_points([[2, 3], [3, 4], [6, 8]], 0, 8),
                         [(0, False), (2, True), (4, False), (6, True)])
        self.assertEqual(change_points([], 0, 8), [(0, False)])
        with self.assertRaises(ValueError):
            change_points([[1, 4], [3, 8]], 0, 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
