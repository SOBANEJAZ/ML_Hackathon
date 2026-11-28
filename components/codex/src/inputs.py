"""Read the organizers' exports on a common Pakistan-time hourly grid."""

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np


WEATHER = ("temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct")
WEATHER_DEFAULT = (25.0, 55.0, 10.0, 0.0, 25.0)
TRIP_CAUSES = ("overload", "equipment", "weather", "other")


def rows(folder, name):
    with (Path(folder) / f"{name}.csv").open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def catalog_from(folder):
    return {
        "feeders": sorted(rows(folder, "feeders"), key=lambda r: r["feeder_id"]),
        "calendar": {r["date"]: [int(r["is_holiday"]), int(r["ramadan"])]
                     for r in rows(folder, "calendar")},
    }


def feeder_values(catalog, field, dtype=float):
    return np.array([f[field] for f in catalog["feeders"]], dtype=dtype)


@dataclass
class History:
    days: list
    weather: np.ndarray
    load: np.ndarray
    voltage: np.ndarray
    outage: np.ndarray
    trips: np.ndarray
    audit: dict
    trip_causes: np.ndarray | None = None

    def first_window_load(self, hour):
        """Clean the first visible hour using only readings present in the window."""
        valid = (self.load[hour] > 0) & (self.voltage[hour] > 8) & (self.outage[hour] == 0)
        return np.where(valid, self.load[hour], np.nan)

    def clean_load(self):
        interrupted = self.outage > 0
        previous = np.zeros_like(interrupted)
        previous[1:] = interrupted[:-1]
        usable = (self.load > 0) & (self.voltage > 8) & ~interrupted & ~previous
        return np.where(usable, self.load, np.nan)


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def history(catalog, first, last, files, cutoff=None):
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    hours = 24 * len(days)
    index = {r["feeder_id"]: i for i, r in enumerate(catalog["feeders"])}
    capacities = feeder_values(catalog, "capacity_mw")
    n = len(index)
    origin = datetime.combine(first, datetime.min.time())
    history_hours = hours if cutoff is None else (cutoff - first).days * 24
    weather = np.full((hours, len(WEATHER)), np.nan)
    for row in files["weather"]:
        stamp = datetime.fromisoformat(row["ts_local"])
        h = (stamp.date() - first).days * 24 + stamp.hour
        if 0 <= h < hours:
            weather[h] = [number(row[k]) for k in WEATHER]
    # Forecast rows and observations each carry the city's local timestamp.
    for j, fallback in enumerate(WEATHER_DEFAULT):
        missing = ~np.isfinite(weather[:, j])
        last_seen = np.maximum.accumulate(np.where(missing, -1, np.arange(hours)))
        weather[:, j] = np.where(last_seen >= 0, weather[last_seen, j], fallback)

    load = np.full((hours, n), np.nan)
    voltage = np.full_like(load, np.nan)
    duplicates = defaultdict(list)
    counts = {"meter_rows": 0, "duplicate_rows": 0, "converted_kw": 0}
    @lru_cache(maxsize=4096)
    def meter_hour(raw):
        stamp = datetime.fromisoformat(raw)
        return (stamp.date() - first).days * 24 + stamp.hour + 5

    for row in files["meter_readings"]:
        h = meter_hour(row["ts"])
        if not 0 <= h < history_hours:
            continue
        f = index[row["feeder_id"]]
        value, volts = number(row["load"]), number(row["voltage_kv"])
        counts["meter_rows"] += 1
        if value > 3 * capacities[f]:
            value /= 1000
            counts["converted_kw"] += 1
        if math.isfinite(load[h, f]):
            counts["duplicate_rows"] += 1
            if (h, f) not in duplicates:
                duplicates[h, f].append((load[h, f], voltage[h, f]))
            duplicates[h, f].append((value, volts))
        else:
            load[h, f], voltage[h, f] = value, volts
    for (h, f), values in duplicates.items():
        load[h, f], voltage[h, f] = np.nanmedian(values, axis=0)

    intervals = [[] for _ in range(n)]
    trips = np.zeros((hours, n), dtype=np.int16)
    trip_causes = np.zeros((hours, n, len(TRIP_CAUSES)), dtype=np.uint8)
    cause_index = {name: i for i, name in enumerate(TRIP_CAUSES)}
    @lru_cache(maxsize=512)
    def day_minutes(raw):
        day = datetime.strptime(raw, "%d/%m/%Y").date()
        return 1440 * (day - first).days

    for row in files["shedding_log"]:
        base = day_minutes(row["date"])
        sh, sm = map(int, row["start_time"].split(":"))
        eh, em = map(int, row["end_time"].split(":"))
        begin, end = base + 60 * sh + sm, base + 60 * eh + em
        if end < begin:
            end += 1440
        intervals[index[row["feeder_id"]]].append((begin, end))
    seen_starts = set()
    for row in files["trip_log"]:
        begin = int((datetime.fromisoformat(row["trip_time"]) - origin).total_seconds() // 60)
        f = index[row["feeder_id"]]
        if 0 <= begin < 60 * history_hours and (f, begin) not in seen_starts:
            trips[begin // 60, f] += 1
            cause = cause_index.get((row.get("cause") or "").strip().lower(), len(TRIP_CAUSES) - 1)
            trip_causes[begin // 60, f, cause] = 1
            seen_starts.add((f, begin))
        if row["restored_time"]:
            end = int((datetime.fromisoformat(row["restored_time"]) - origin).total_seconds() // 60)
            intervals[f].append((begin, end))

    outage = np.zeros_like(load)
    for f, group in enumerate(intervals):
        covered_until = 0
        for begin, end in sorted(group):
            begin, end = max(begin, covered_until), min(end, 60 * history_hours)
            if end <= begin:
                continue
            covered_until = end
            for h in range(begin // 60, (end - 1) // 60 + 1):
                outage[h, f] += (min(end, 60 * (h + 1)) - max(begin, 60 * h)) / 60
    return History(days, weather, load, voltage, outage, trips, counts, trip_causes=trip_causes)


HISTORY_FILES = ("weather", "meter_readings", "shedding_log", "trip_log")


def training_data(root, catalog):
    train = Path(root) / "train"
    labels = list(rows(train, "task_a_labels"))
    dates = [date.fromisoformat(r["date"]) for r in labels]
    first, last = min(dates), max(dates)
    data = history(catalog, first, last, {k: rows(train, k) for k in HISTORY_FILES})
    target = np.full((len(data.days), 4, len(catalog["feeders"])), np.nan)
    index = {r["feeder_id"]: i for i, r in enumerate(catalog["feeders"])}
    for row, day in zip(labels, dates):
        target[(day - first).days, int(row["block"]), index[row["feeder_id"]]] = int(row["trip"])
    return data, target


def test_windows(root, catalog):
    names = HISTORY_FILES + ("task_a_rows", "task_b_rows", "station_supply")
    files = {}
    for name in names:
        groups = defaultdict(list)
        ids = set()
        for position, r in enumerate(rows(root, name)):
            if name.startswith("task_"):
                if r["row_id"] in ids:
                    raise ValueError(f"Duplicate row_id {r['row_id']} in {name}")
                ids.add(r["row_id"])
                r["_order"] = position
            groups[r["window_id"]].append(r)
        files[name] = groups
    if not files["task_b_rows"] or set(files["task_a_rows"]) != set(files["task_b_rows"]):
        raise ValueError("Task A and B must identify the same nonempty set of windows")
    for window in files["task_b_rows"]:
        groups = {k: files[k].get(window, []) for k in names}
        days = {r["date"] for name in ("task_b_rows", "task_a_rows", "station_supply")
                for r in groups[name]}
        if len(days) != 1:
            raise ValueError(f"Window {window} requires one target date, found {sorted(days)}")
        target = date.fromisoformat(days.pop())
        first = target - timedelta(days=7)
        yield window, target, history(catalog, first, target, groups, cutoff=target), groups
