import contextlib
import csv
import io
import tempfile
import unittest
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

from src.operation import predict
from src.training import load_model


class FreshWindowTests(unittest.TestCase):
    def test_saved_model_handles_new_window_weather_supply_and_row_ids(self):
        model = Path(__file__).resolve().parents[1] / "artifacts" / "feeder24.npz"
        meta, _, _ = load_model(model)
        names = [f["feeder_id"] for f in meta["catalog"]["feeders"] if f["grid_station"] == "GS1"]
        critical = {f["feeder_id"] for f in meta["catalog"]["feeders"] if f["critical"] == "1"}
        key, target = "future-morning", datetime(2028, 5, 10)
        day = target.date().isoformat()
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp), Path(tmp) / "result"

            def write(name, fields, records):
                with (root / f"{name}.csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(("window_id", *fields.split()))
                    writer.writerows((key, *r) for r in records)

            hourly = [(f"h/{h}/{f}", f, day, h) for h in reversed(range(24)) for f in reversed(names)]
            blocks = [(f"b/{b}/{f}", f, day, b, 2) for b in reversed(range(4)) for f in names]
            write("task_b_rows", "row_id feeder_id date hour", hourly)
            write("task_a_rows", "row_id feeder_id date block complaints_24h", blocks)
            write("meter_readings", "feeder_id ts load voltage_kv", [])
            write("trip_log", "feeder_id trip_time restored_time cause", [])
            write("shedding_log", "feeder_id date start_time end_time type", [])

            def run(temp, wind, budgets):
                weather = []
                for h in range(-168, 24):
                    ts = target + timedelta(hours=h)
                    weather.append((ts.isoformat(" "), 24 if h < 0 else temp, 50,
                                    8 if h < 0 else wind, 0, 20, "observed" if h < 0 else "forecast"))
                write("weather", "ts_local temp_c humidity wind_kmh rain_mm cloud_pct source", weather)
                write("station_supply", "grid_station date hour available_mw",
                      [("GS1", day, h, mw) for h, mw in enumerate(budgets)])
                with contextlib.redirect_stdout(io.StringIO()):
                    predict(root, model, out, "GS1", day, key)
                result = {}
                with zipfile.ZipFile(out / "predictions.zip") as bundle:
                    for task in "abc":
                        path = out / f"submission_{task}.csv"
                        self.assertEqual(bundle.read(path.name), path.read_bytes())
                        with path.open() as f:
                            result[task] = list(csv.DictReader(f))
                return result

            first = run(23, 8, [1000] * 24)
            self.assertEqual([r["row_id"] for r in first["b"]], [r[0] for r in hourly])
            self.assertEqual([r["row_id"] for r in first["a"]], [r[0] for r in blocks])
            self.assertTrue(all(r["shed"] == "0" for r in first["c"]))
            totals = [0.0] * 24
            for row, (_, _, _, h) in zip(first["b"], hourly):
                totals[h] += float(row["demand_mw"])
            changed = run(35, 40, [0.80 * s for s in totals])
            self.assertNotEqual(first["a"], changed["a"])
            self.assertNotEqual(first["b"], changed["b"])
            self.assertTrue(any(r["shed"] == "1" for r in changed["c"]))
            self.assertTrue(all(r["shed"] == "0" for r, (_, f, _, _) in zip(changed["c"], hourly)
                                if f in critical))


if __name__ == "__main__":
    unittest.main()
