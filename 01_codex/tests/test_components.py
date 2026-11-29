import itertools
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from src.demand import base_forecast
from src.inputs import History
from src.planner import feeder_pass, refined_plan
from src.refinements import adaptive_forecast, anchored_features, enriched_trip_features, event_features, event_targets
from src.risk import risk_features
from src.selection import qualifies
from src.training import load_model


class ComponentTests(unittest.TestCase):
    def test_all_features_match_the_seven_day_midnight_snapshot(self):
        meta, coefficients, curves = load_model(Path(__file__).resolve().parents[1] / "artifacts/feeder24.npz")
        cat = meta["catalog"]
        n = len(cat["feeders"])
        rng = np.random.default_rng(129)
        days = [date(2025, 5, 1) + timedelta(days=i) for i in range(10)]
        shape = (24 * len(days), n)
        causes = rng.binomial(1, .01, (*shape, 4)).astype(np.uint8)
        data = History(days, rng.uniform(0, 30, (shape[0], 5)), rng.uniform(.5, 5, shape),
                       rng.uniform(10.5, 10.9, shape), np.zeros(shape), causes.sum(2), {}, causes)
        data.outage[23] = 1
        target = 8
        window = History(days[1:9], *(getattr(data, k)[24:216].copy()
                         for k in ("weather", "load", "voltage", "outage", "trips")), {}, causes[24:216].copy())
        for key in ("load", "voltage", "outage", "trips", "trip_causes"):
            getattr(window, key)[-24:] = 0

        def values(history, d):
            base = base_forecast(history, cat, coefficients)
            old = risk_features(history, cat, base, curves, [d])
            rich = enriched_trip_features(history, cat, base, curves, old, [d])
            return [adaptive_forecast(history, base, [d]), *anchored_features(history, cat, [d]),
                    *(event_features(method, rich, history, cat, base, [d]) for method in ("direct", "causes", "hourly"))]

        for full, clipped in zip(values(data, target), values(window, 7)):
            np.testing.assert_allclose(full, clipped, rtol=1e-7, atol=1e-7)
            self.assertTrue(np.isfinite(full).all())

    def test_event_targets_use_log_hours_and_handle_missing_labels(self):
        shape = (24, 2)
        c = np.zeros((*shape, 4), dtype=np.uint8)
        c[1, 0, 0] = c[2, 0, 2] = c[7, 1, 1] = 1
        data = History([date(2025, 5, 1)], np.zeros((24, 5)), np.ones(shape), np.ones(shape),
                       np.zeros(shape), c.sum(2), {}, c)
        labels = np.zeros((1, 4, 2))
        labels[0, 0, 0] = labels[0, 1, 1] = labels[0, 2, 0] = 1
        labels[0, 3, 0] = np.nan
        observed = event_targets("causes", data, labels)
        np.testing.assert_array_equal(observed[0, 0, 0], [1, 0, 1, 0])
        np.testing.assert_array_equal(observed[0, 2, 0], [0, 0, 0, 1])
        self.assertTrue(np.isnan(observed[0, 3, 0]).all())
        hourly = event_targets("hourly", data, labels)
        np.testing.assert_array_equal(hourly[0, 0, 0], [0, 1, 1, 0, 0, 0])
        self.assertTrue(np.isnan(hourly[0, 2, 0]).all())

    def test_conditional_schedule_attains_brute_force_expected_cost(self):
        rng = np.random.default_rng(902)
        demand = rng.uniform(2, 5, (9, 3))
        supply = demand.sum(1) * .73
        w, spread, common, margin = np.array([3., 1.3, .6]), np.array([.08, .05, .1]), .04, .01
        fixed = np.zeros_like(demand, dtype=np.int8)
        fixed[2:6, 1] = 1

        def objective(schedule):
            count, streak = np.zeros(3), np.zeros(3)
            result = 0.
            for h, off in enumerate(schedule):
                mw = demand[h]
                draw = mw * (1 + .12 * np.minimum(streak, 3)) * (1 - off)
                served = draw.sum()
                sd = np.sqrt(((draw * spread) ** 2).sum() + (served * common) ** 2)
                risk = 1 / (1 + np.exp(-np.clip(1.7 * ((1 + margin) * served - supply[h]) / max(.01, sd), -35, 35)))
                lost = np.sum(mw * w * off)
                count += off
                streak = (streak + 1) * off
                result += lost + risk * ((mw * w).sum() - lost) + 15 * (((count > 6) * off).sum() + (streak > 2).sum())
            return result

        values = []
        for choices in itertools.product((0, 1), repeat=9):
            candidate = fixed.copy()
            candidate[:, 2] = choices
            values.append(objective(candidate))
        improved = feeder_pass(demand, supply, w, spread, common, margin, fixed.copy(), [2])
        self.assertAlmostEqual(objective(improved), min(values))
        proposed = refined_plan(demand, supply, [True, False, False], w, spread, common, margin, width=8, sweeps=2)
        self.assertFalse(proposed[:, 0].any())

    def test_an_improvement_must_survive_both_confirmation_months(self):
        def r(error):
            return {"demand": {"baseline": {"rmse_mw": 1.}, "new": {"rmse_mw": error}}}
        self.assertFalse(qualifies("demand", [r(.5), r(1.01)], "new", 2))
        self.assertTrue(qualifies("demand", [r(.95), r(.99)], "new", 2))
