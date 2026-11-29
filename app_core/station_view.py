"""Build station-day telemetry views from completed FEEDER-24 CSV outputs."""
from __future__ import annotations

import csv
import io
from collections import defaultdict
from pathlib import Path

import numpy as np


def _read_csv(source: Path | bytes) -> list[dict]:
    if isinstance(source, bytes):
        stream = io.TextIOWrapper(io.BytesIO(source), encoding="utf-8-sig", newline="")
        return list(csv.DictReader(stream))
    with Path(source).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_station_views(
    *,
    task_a_rows: list[dict],
    task_b_rows: list[dict],
    station_supply: list[dict],
    feeders: list[dict],
    files: dict[str, bytes],
) -> dict:
    """Join model predictions with physical feeders and station supply into 24-hour station views."""
    catalog = {
        str(r["feeder_id"]): {
            "grid_station": str(r["grid_station"]),
            "category": str(r.get("category", "")),
            "critical": int(float(r["critical"])),
            "capacity_mw": float(r.get("capacity_mw", 0.0)),
            "priority_weight": float(r.get("priority_weight", 1.0)),
        }
        for r in feeders
    }
    pred_a = {str(r["row_id"]): r for r in _read_csv(files["submission_a.csv"])}
    pred_b = {str(r["row_id"]): float(r["demand_mw"]) for r in _read_csv(files["submission_b.csv"])}
    pred_c = {str(r["row_id"]): int(float(r["shed"])) for r in _read_csv(files["submission_c.csv"])}

    supply_map: dict[tuple[str, str], np.ndarray] = {}
    for r in station_supply:
        key = (str(r["window_id"]), str(r["grid_station"]))
        arr = supply_map.setdefault(key, np.zeros(24, dtype=float))
        arr[int(float(r["hour"]))] = float(r["available_mw"])

    trip_lookup: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in task_a_rows:
        rid = str(r["row_id"])
        p = pred_a[rid]
        trip_lookup[(str(r["window_id"]), str(r["feeder_id"]))].append({
            "block": int(float(r["block"])),
            "trip_prob": float(p["trip_prob"]),
            "trip_flag": int(float(p["trip_flag"])),
        })

    grouped: dict[tuple[str, str], dict[str, dict[int, tuple[float, int]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    window_dates: dict[str, str] = {}
    for r in task_b_rows:
        rid = str(r["row_id"])
        wid = str(r["window_id"])
        fid = str(r["feeder_id"])
        hr = int(float(r["hour"]))
        window_dates[wid] = str(r["date"])[:10]
        gs = catalog[fid]["grid_station"]
        grouped[(wid, gs)][fid][hr] = (pred_b[rid], pred_c[rid])

    views = {}
    for (wid, gs), feeders_map in sorted(grouped.items()):
        demand = np.zeros(24, dtype=float)
        online = np.zeros(24, dtype=float)
        station_feeders = []
        for fid in sorted(feeders_map):
            meta = catalog[fid]
            mw = np.array([feeders_map[fid][h][0] for h in range(24)], dtype=float)
            shed = np.array([feeders_map[fid][h][1] for h in range(24)], dtype=int)
            demand += mw
            streak = 0
            pickup_load = np.zeros(24, dtype=float)
            for h in range(24):
                if shed[h] == 1 and not meta["critical"]:
                    streak += 1
                else:
                    pickup_load[h] = mw[h] * (1.0 + 0.12 * min(streak, 3))
                    streak = 0
            online += pickup_load
            blocks = sorted(trip_lookup[(wid, fid)], key=lambda x: x["block"])
            station_feeders.append({
                "feeder_id": fid,
                "category": meta["category"],
                "critical": meta["critical"],
                "priority_weight": meta["priority_weight"],
                "capacity_mw": meta["capacity_mw"],
                "demand_h": mw.tolist(),
                "shed_h": shed.tolist(),
                "blocks": blocks,
            })

        avail = supply_map.get((wid, gs), np.zeros(24, dtype=float))
        headroom = avail - online
        views[f"{wid}:{gs}"] = {
            "window_id": wid,
            "date": window_dates.get(wid, ""),
            "station": gs,
            "hours": list(range(24)),
            "uncontrolled_mw": demand.tolist(),
            "available_mw": avail.tolist(),
            "net_load_mw": online.tolist(),
            "headroom_mw": headroom.tolist(),
            "overload_hours": int(np.sum(headroom < 0)),
            "min_headroom_mw": float(np.min(headroom)),
            "feeders": station_feeders,
        }

    windows = sorted(
        [{"window_id": wid, "date": dt} for wid, dt in window_dates.items()],
        key=lambda x: (x["date"], x["window_id"]),
    )
    stations = sorted({gs for _, gs in grouped})
    return {"windows": windows, "stations": stations, "station_views": views}


def summarize_submission_files(files: dict[str, bytes], feeders: list[dict] | None = None) -> dict:
    """Compute lightweight Task A/B/C summary counts directly from submission CSV bytes."""
    rows_a = _read_csv(files["submission_a.csv"])
    rows_b = _read_csv(files["submission_b.csv"])
    rows_c = _read_csv(files["submission_c.csv"])

    probs = [float(r["trip_prob"]) for r in rows_a]
    flags = [int(float(r["trip_flag"])) for r in rows_a]
    demands = [float(r["demand_mw"]) for r in rows_b]
    sheds = [int(float(r["shed"])) for r in rows_c]

    crit_violations = 0
    if feeders is not None:
        # Critical check requires row_id->feeder mapping, handled in runner when task_b_rows present.
        crit_violations = 0

    return {
        "task_a": {
            "rows": len(rows_a),
            "mean_prob": sum(probs) / len(probs) if probs else 0.0,
            "max_prob": max(probs) if probs else 0.0,
            "flagged_count": sum(flags),
            "flagged_rate": sum(flags) / len(flags) if flags else 0.0,
        },
        "task_b": {
            "rows": len(rows_b),
            "mean_mw": sum(demands) / len(demands) if demands else 0.0,
            "min_mw": min(demands) if demands else 0.0,
            "max_mw": max(demands) if demands else 0.0,
        },
        "task_c": {
            "rows": len(rows_c),
            "total_shed_feeder_hours": sum(sheds),
            "shed_rate": sum(sheds) / len(sheds) if sheds else 0.0,
            "critical_shed_violations": crit_violations,
        },
    }
