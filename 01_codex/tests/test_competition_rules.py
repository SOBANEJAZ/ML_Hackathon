import unittest
from datetime import date

import numpy as np

from src.inputs import history
from src.planner import plan_station, replay


class MeterTests(unittest.TestCase):
    def test_loader_preserves_trip_causes_and_the_midnight_cutoff(self):
        catalog = {"feeders": [{"feeder_id": "X", "capacity_mw": "5"}]}
        def trip(time, cause):
            return dict(feeder_id="X", trip_time=time, restored_time="", cause=cause)
        events = [trip("2026-07-07 22:15", "weather"), trip("2026-07-07 22:15", "weather"),
                  trip("2026-07-07 22:35", "unknown"), trip("2026-07-08 00:01", "overload")]
        files = dict(weather=[], meter_readings=[], shedding_log=[], trip_log=events)
        first, target = date(2026, 7, 7), date(2026, 7, 8)
        full = history(catalog, first, target, files)
        snapshot = history(catalog, first, target, files, cutoff=target)
        np.testing.assert_array_equal(full.trip_causes[22, 0], [0, 0, 1, 1])
        self.assertEqual(full.trips[22, 0], 2)
        self.assertEqual(full.trip_causes[24, 0, 0], 1)
        self.assertEqual(snapshot.trip_causes[24:].sum(), 0)

    def test_units_utc_midnight_duplicate_and_overlapping_outages(self):
        catalog = {"feeders": [{"feeder_id": "X", "capacity_mw": "5"}]}
        readings = [
            ("2026-07-06 19:00:00", "2500"),
            ("2026-07-06 19:00:00", "2700"),
            ("2026-07-07 17:00:00", "1.5"),
            ("2026-07-07 19:00:00", "4.0"),
            ("2026-07-07 20:00:00", "4.5"),
            ("2026-07-07 21:00:00", "3.5"),
        ]
        files = {
            "weather": [], "meter_readings": [dict(feeder_id="X", ts=t, load=v, voltage_kv="10.9")
                                              for t, v in readings],
            "shedding_log": [dict(feeder_id="X", date="07/07/2026", start_time="22:30", end_time="00:30")],
            "trip_log": [dict(feeder_id="X", trip_time="2026-07-07 23:40", restored_time="2026-07-08 01:00")],
        }
        first, last = date(2026, 7, 7), date(2026, 7, 8)
        observed = history(catalog, first, last, files)
        self.assertAlmostEqual(observed.load[0, 0], 2.6)
        self.assertEqual(observed.audit["duplicate_rows"], 1)
        np.testing.assert_allclose(observed.outage[22:26, 0], [0.5, 1, 1, 0])
        self.assertTrue(np.isnan(observed.clean_load()[25, 0]))
        self.assertEqual(observed.clean_load()[26, 0], 3.5)
        at_midnight = history(catalog, first, last, files, cutoff=last)
        self.assertTrue(np.isnan(at_midnight.load[24:]).all())
        self.assertEqual(at_midnight.outage[24:].sum(), 0)


class PlannerTests(unittest.TestCase):
    def test_pickup_critical_and_overlapping_penalties(self):
        critical = np.array([True, False])
        weight = np.array([10.0, 1.0])
        demand = np.tile([3.0, 4.0], (9, 1))
        shed = np.array([[1, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 0], [0, 0]])
        cost, breaker, online = replay(demand, np.full(9, 20.0), critical, weight, shed)
        np.testing.assert_allclose(cost, [34, 4, 19, 19, 19, 19, 34, 0, 0])
        np.testing.assert_allclose(online[-2:], [8.44, 7])
        self.assertFalse(breaker.any())

    def test_breaker_loss_does_not_extend_pickup(self):
        demand = np.tile([3.0, 4.0], (3, 1))
        cost, breaker, _ = replay(demand, [4.0, 7.3, 7.3], [True, False], np.array([10.0, 1.0]),
                                  np.array([[0, 1], [0, 0], [0, 0]]))
        np.testing.assert_array_equal(breaker, [False, True, False])
        np.testing.assert_allclose(cost, [4, 34, 0])

    def test_planner_changes_with_supply_and_protects_critical(self):
        demand = np.tile([3.0, 4.0], (9, 1))
        args = (np.array([1, 0]), np.array([10.0, 1.0]), np.array([0.04, 0.04]), 0.02, 0.01)
        self.assertFalse(plan_station(demand, np.full(9, 100.0), *args).any())
        restricted = plan_station(demand, np.full(9, 4.0), *args)
        self.assertFalse(restricted[:, 0].any())
        self.assertTrue(restricted[:, 1].any())


if __name__ == "__main__":
    unittest.main()
