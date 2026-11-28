"""Assemble station-day views from a completed AGY forecast."""
from pathlib import Path

import numpy as np

from src.clean import load_static_tables, read_forecast_csv

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def load_station_views(input_dir, output_dir):
    static = next(folder for folder in (input_dir, input_dir.parent, MODEL_DIR)
                  if all((folder / name).is_file() for name in ("feeders.csv", "calendar.csv")))
    feeders, _ = load_static_tables(static)
    catalog = feeders[["feeder_id", "grid_station", "critical"]]
    trips = read_forecast_csv(input_dir / "task_a_rows.csv").merge(
        read_forecast_csv(output_dir / "submission_a.csv"), on="row_id", validate="one_to_one")
    hourly = read_forecast_csv(input_dir / "task_b_rows.csv").merge(
        catalog, on="feeder_id", validate="many_to_one")
    for task in ("b", "c"):
        hourly = hourly.merge(read_forecast_csv(output_dir / f"submission_{task}.csv"),
                              on="row_id", validate="one_to_one")
    supply = read_forecast_csv(input_dir / "station_supply.csv").set_index(
        ["window_id", "grid_station", "hour"])["available_mw"]
    risk = trips.set_index(["window_id", "feeder_id"]).sort_index()
    views = {}
    for (window, station), group in hourly.groupby(["window_id", "grid_station"]):
        demand = np.zeros(24)
        online = np.zeros(24)
        station_feeders = []
        for feeder, hours in group.groupby("feeder_id"):
            hours = hours.sort_values("hour")
            mw = hours["demand_mw"].to_numpy()
            critical = int(hours["critical"].iloc[0])
            shed = hours["shed"].to_numpy(dtype=int)
            demand += mw
            streak = 0
            for hour, (load, command) in enumerate(zip(mw, shed, strict=True)):
                if command and not critical:
                    streak += 1
                else:
                    online[hour] += load * (1 + .12 * min(streak, 3))
                    streak = 0
            blocks = risk.loc[(window, feeder)].sort_values("block")
            station_feeders.append({"feeder_id": feeder, "critical": critical, "shed_h": shed.tolist(),
                                    "blocks": blocks[["block", "trip_prob", "trip_flag"]].to_dict("records")})
        available = supply.loc[(window, station)].reindex(range(24)).to_numpy(dtype=float)
        views[f"{window}:{station}"] = {"hours": list(range(24)), "uncontrolled_mw": demand.tolist(),
                                        "available_mw": available.tolist(), "net_load_mw": online.tolist(),
                                        "headroom_mw": (available - online).tolist(), "feeders": station_feeders}
    windows = hourly[["window_id", "date"]].drop_duplicates().sort_values(["date", "window_id"])
    return {"windows": windows.to_dict("records"), "stations": sorted(hourly["grid_station"].unique()),
            "station_views": views}
