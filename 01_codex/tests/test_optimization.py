import contextlib
import importlib.util
import io
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.challengers import demand_features, trip_features
from src.demand import recent_corrections
from src.evaluation import FRACTIONS, evaluate_plan, station_days
from src.inputs import History
from src.operation import predict
from src.optimization import BASELINE, fit_tree, month_split, pool_for, select_recipe
from src.planner import beam_indices, subsets
from src.portable import export_checked, pack_trees, raw_predict
from src.risk import risk_features
from src.training import load_model, save_model


ROOT = Path(__file__).resolve().parents[1]


class OptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.coeff, cls.curves = load_model(ROOT / "artifacts/feeder24.npz")

    def test_calendar_splits(self):
        days = [date(2025, 3, 1) + timedelta(days=i) for i in range(490)]
        for name in ("2025-08", "2025-10", "2026-03", "2026-06"):
            fit, cal, test = month_split(days, name)
            self.assertEqual(fit, cal[0])
            self.assertEqual(test[0], cal[-1] + 1)
            self.assertEqual(len(cal), 31 if name == "2026-06" else 28)
            self.assertEqual(days[test[0]].strftime("%Y-%m-%d"), name + "-01")

    def test_one_month_cannot_promote_a_losing_recipe(self):
        class Scores:
            costs = {("trip", 0): 1, ("trip", 4): 2, ("demand", 0): 0, ("plan", (0, 0.0, 36, None)): 1}
            sizes = {("trip", 0): 5, ("trip", 4): 6, ("demand", 0): 0}

            def __init__(self, change):
                self.change = change

            def metrics(self, recipe):
                score = .5 + (self.change if recipe["trip_depth"] else 0)
                return {"trip": {"auc": score, "f1": score}, "demand": {"rmse_mw": 1}, "plan": {"plan_cost": 10}}
        with patch("src.optimization.DEPTHS", (4,)), patch("src.optimization.PLANNERS", [(36, None)]):
            bad = [Scores(.3), Scores(-.01), Scores(-.01)]
            self.assertEqual(select_recipe(bad, [(0, 0.0)])[0], BASELINE)
            good = [Scores(.08), Scores(.05), Scores(-.01)]
            recipe, gains = select_recipe(good, [(0, 0.0)])
            self.assertEqual(recipe["trip_depth"], 4)
            self.assertAlmostEqual(gains[0], .16 / 3)

    def test_future_observations_cannot_change_features(self):
        cat = self.meta["catalog"]
        n = len(cat["feeders"])
        days = [date(2026, 5, 1) + timedelta(days=i) for i in range(10)]
        shape = (len(days) * 24, n)
        rng = np.random.default_rng(123)
        data = History(days, rng.normal(22, 2, (shape[0], 5)), rng.uniform(1, 4, shape),
                       rng.uniform(10, 11, shape), np.zeros(shape), np.zeros(shape), {})
        base = np.full((len(days), 24, n), 3.0)
        def features():
            old = risk_features(data, cat, base, self.curves, [7])
            return demand_features(data, cat, [7]), trip_features(data, cat, self.curves, old, [7])
        before = features()
        for array in (data.load, data.voltage, data.trips, data.outage):
            array[7 * 24:] = 90
        data.weather[8 * 24:] += 150
        for original, after in zip(before, features()):
            np.testing.assert_array_equal(original, after)
        data.weather[7 * 24] += 15
        for original, after in zip(before, features()):
            self.assertFalse(np.array_equal(original, after))

    def test_budget_and_coverage_are_independent_of_candidate(self):
        cat = {"feeders": [dict(grid_station="GS", critical="0", priority_weight="1", commissioned=c)
                           for c in ("2020-02-01", "2026-02-01")]}
        errors = {"independent": [.05, .05], "common": {"GS": .02}, "margin": {"GS": .01}}
        actual = np.full((2, 24, 2), 4.0)
        actual[0, :, 1] = np.nan
        actual[1, 12, 1] = np.nan
        forecast = np.full_like(actual, 4.0)
        cases = station_days(cat, [date(2026, 1, 31), date(2026, 2, 1)], actual, forecast)
        np.testing.assert_allclose(cases[0].supply, FRACTIONS * 4)
        np.testing.assert_allclose(cases[1].supply, FRACTIONS * 8)
        self.assertFalse(cases[0].supply.flags.writeable)
        low = evaluate_plan(cases, forecast * .6, errors)
        high = evaluate_plan(cases, forecast * 1.4, errors)
        self.assertEqual(low["complete_station_hours"], 47)
        self.assertEqual(low["no_shed_cost"], high["no_shed_cost"])
        self.assertEqual(low["no_shed_breaker_hours"], high["no_shed_breaker_hours"])

    def test_eighth_day_outage_is_outside_seven_day_snapshot(self):
        cat = self.meta["catalog"]
        n = len(cat["feeders"])
        days = [date(2026, 4, 1) + timedelta(days=i) for i in range(9)]
        shape = (9 * 24, n)
        data = History(days, np.full((9 * 24, 5), 20.), np.full(shape, np.nan), np.full(shape, 10.8),
                       np.zeros(shape), np.zeros(shape), {})
        data.outage[23] = 1
        data.load[24] = 2
        base = np.ones((9, 24, n))
        window = History(days[1:], data.weather[24:], data.load[24:], data.voltage[24:],
                         data.outage[24:], data.trips[24:], {})
        def views(history, curve, day):
            old = risk_features(history, cat, curve, self.curves, [day])
            return (old, recent_corrections(history, curve, [day]), demand_features(history, cat, [day]),
                    trip_features(history, cat, self.curves, old, [day]))
        for full, clipped in zip(views(data, base, 8), views(window, base[1:], 7)):
            np.testing.assert_array_equal(full, clipped)

    def test_vectorized_beam_keeps_first_unique_state_in_original_order(self):
        rng = np.random.default_rng(221)
        masks = subsets((False, False, True))
        for size in (1, 8, 36, 72):
            for repeated in (False, True):
                counts = rng.integers(0, 5, (size, 3), dtype=np.int16)
                streak = np.minimum(3, counts)
                if repeated:
                    counts[:] = streak[:] = 0
                rank = rng.integers(0, 3, (size, len(masks)))
                expected, seen = [], set()
                for index in np.argsort(rank, axis=None):
                    p, a = divmod(int(index), len(masks))
                    key = ((counts[p] + masks[a]).tobytes(), (np.minimum(streak[p] + 1, 3) * masks[a]).tobytes())
                    if key not in seen:
                        seen.add(key)
                        expected.append((p, a))
                        if len(expected) == size:
                            break
                parents, actions = beam_indices(rank, counts, streak, masks, size)
                self.assertEqual(list(zip(parents, actions)), expected)

    def test_split_order_and_exact_borders(self):
        def split(i, border):
            return {"split_type": "FloatFeature", "float_feature_index": i, "border": border}
        forest = pack_trees({
            "features_info": {"float_features": [{"feature_index": 0, "flat_feature_index": 2},
                                                 {"feature_index": 1, "flat_feature_index": 0}]},
            "oblivious_trees": [
                {"splits": [split(0, 2), split(1, 4)], "leaf_values": [0, 1, 2, 3]},
                {"splits": [], "leaf_values": [2]}], "scale_and_bias": [2, [0.5]]})
        rows = [[4, 99, 2], [4, 0, 3], [5, 0, 2], [5, 0, 3]]
        np.testing.assert_array_equal(raw_predict(forest, rows), [4.5, 6.5, 8.5, 10.5])

    def test_v2_artifact_runs_through_forecast_cli(self):
        cat = self.meta["catalog"]
        n = len(cat["feeders"])
        day = date(2027, 1, 1)
        days = [day - timedelta(days=7 - i) for i in range(8)]
        shape = (8 * 24, n)
        data = History(days, np.tile([24, 50, 10, 0, 20], (8 * 24, 1)), np.full(shape, np.nan),
                       np.full(shape, np.nan), np.zeros(shape), np.zeros(shape), {})
        forest = pack_trees({"features_info": {"float_features": []}, "oblivious_trees": [
            {"splits": [], "leaf_values": [0.5]}], "scale_and_bias": [1, [0]]})
        rows = [f for f in cat["feeders"] if f["grid_station"] == "GS1"]
        def grid(key, count):
            return [{"row_id": f"{f['feeder_id']}/{h}", "feeder_id": f["feeder_id"], key: h, "_order": i * count + h}
                    for i, f in enumerate(rows) for h in range(count)]
        groups = {"task_a_rows": grid("block", 4), "task_b_rows": grid("hour", 24), "station_supply": [
            {"grid_station": "GS1", "hour": h, "available_mw": 1000} for h in range(24)]}
        recipe = dict(trip_depth=4, demand_depth=4, blend=1.0, width=72, margin=.02)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out / "model.npz"
            save_model(path, cat, None, self.coeff, self.curves, 1.0, .6, self.meta["errors"], recipe,
                       {"trip": forest, "demand": forest})
            with patch("src.operation.test_windows", return_value=[("new", day, data, groups)]):
                with contextlib.redirect_stdout(io.StringIO()):
                    predict(out, path, out)
            first = (out / "submission_b.csv").read_text().splitlines()[1]
            self.assertEqual(first, f"{rows[0]['feeder_id']}/0,{float(rows[0]['capacity_mw']) * .5:.6f}")
            self.assertIn(",0.62245933,1", (out / "submission_a.csv").read_text())

    @unittest.skipUnless(importlib.util.find_spec("catboost"), "CatBoost training dependency")
    def test_native_regression_and_classification_match_numpy(self):
        x = np.random.default_rng(539).normal(size=(25, 4, 2, 4)).astype(np.float32)
        for task, y, cap in (("trip", (x[..., 1] > .3).astype(float), None),
                             ("demand", x[..., 1] * 2, np.array([3., 6.]))):
            train = pool_for(x, y, np.arange(20), cap)
            valid = pool_for(x, y, np.arange(20, 25), cap)
            model = fit_tree(task, 4, "CPU", train, valid, iterations=5)
            forest = export_checked(model, x)
            native = model.predict(x.reshape(-1, 4), prediction_type="RawFormulaVal")
            np.testing.assert_allclose(raw_predict(forest, x).ravel(), native, rtol=2e-6, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
