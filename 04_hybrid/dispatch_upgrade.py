"""Deterministic station-day shedding under uncertain feeder demand.

The subset beam and feeder-wise dynamic program are adapted from the
codex/feeder24-opt planner. Only NumPy and Python's standard library are needed.
"""
import csv
import math
import statistics
from datetime import date, datetime, time, timedelta
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=32)
def subsets(critical):
    eligible = np.flatnonzero(~np.array(critical, dtype=bool))
    masks = np.zeros((2 ** len(eligible), len(critical)), dtype=np.int8)
    ids = np.arange(len(masks))
    for bit, f in enumerate(eligible):
        masks[:, f] = (ids >> bit) & 1
    return masks


def beam_indices(rank, counts, streak, masks, width):
    flat = rank.ravel()
    limit = min(len(flat), width * 3)
    order = None
    while True:
        if order is None and limit * 3 < len(flat):
            candidates = np.argpartition(flat, limit)[:limit + 1]
            shortlist = candidates[np.argsort(flat[candidates])]
            if np.all(np.diff(flat[shortlist]) > 0):
                best_indices = shortlist[:limit]
            else:
                order = np.argsort(flat)
        elif order is None:
            order = np.argsort(flat)
        if order is not None:
            best_indices = order[:limit]
        parents, actions = np.divmod(best_indices, len(masks))
        proposed = masks[actions]
        daily = counts[parents] + proposed
        consecutive = np.minimum(streak[parents] + 1, 3) * proposed
        states = np.ascontiguousarray(daily.astype(np.uint32) * 4 + consecutive.astype(np.uint32))
        keys = states.view(np.dtype((np.void, states.strides[0]))).ravel()
        _, first = np.unique(keys, return_index=True)
        if len(first) >= width or limit == len(flat):
            best = np.sort(first)[:width]
            return parents[best], actions[best]
        limit = min(len(flat), limit * 2)


def plan_station(demand, supply, critical, weight, spread, common, margin, width=36):
    masks = subsets(tuple(bool(c) for c in critical))
    kept = (1 - masks).astype(float)
    shed = masks.astype(float)
    n = len(critical)
    counts = np.zeros((1, n), dtype=np.int16)
    streak = np.zeros_like(counts)
    total = np.zeros(1)
    paths = np.empty((1, 0), dtype=int)
    for h, (mw, limit) in enumerate(zip(demand, supply)):
        draw = mw * (1 + 0.12 * np.minimum(streak, 3))
        served = draw @ kept.T
        independent_variance = ((draw * spread) ** 2) @ kept.T
        sd = np.sqrt(independent_variance + (served * common[h]) ** 2)
        z = ((1 + margin) * served - limit) / np.maximum(0.01, sd)
        breaker = 1 / (1 + np.exp(-np.clip(1.7 * z, -35, 35)))
        value = mw * weight
        loss = shed @ value
        excess = (counts >= 6).astype(float) + (streak >= 2)
        cost = total[:, None] + loss + breaker * (value.sum() - loss) + 15 * (excess @ shed.T)
        if h == len(demand) - 1:
            parent, action = np.unravel_index(np.argmin(cost), cost.shape)
            return masks[np.r_[paths[parent], action]].copy()
        # Conserve some daily allowance for later hours while pruning partial schedules.
        allowance = 1 + 6 * (h + 1) / len(demand)
        potential = 0.42 * np.maximum(0, counts - allowance) ** 2
        increment = 0.42 * np.maximum(0, counts + 1 - allowance) ** 2 - potential
        rank = cost + potential.sum(1)[:, None] + increment @ shed.T
        parents, actions = beam_indices(rank, counts, streak, masks, width)
        chosen = masks[actions]
        counts = counts[parents] + chosen
        streak = np.minimum(streak[parents] + 1, 3) * chosen
        paths = np.column_stack((paths[parents], actions))
        total = cost[parents, actions]
    raise ValueError("Station day has no hours")


def feeder_pass(demand, supply, weight, spread, common, margin, schedule, order):
    """Optimize one feeder's entire day with the other instructions held fixed."""
    counts = np.arange(7)[:, None]
    lengths = np.arange(4)
    next_counts, next_lengths = np.minimum(counts + 1, 6), np.minimum(lengths + 1, 3)
    penalty = 15 * ((counts == 6).astype(float) + (lengths >= 2))
    value = demand * weight
    for feeder in order:
        streak = np.zeros_like(schedule)
        for h in range(1, len(schedule)):
            streak[h] = np.minimum(streak[h - 1] + 1, 3) * schedule[h - 1]
        draw = demand * (1 + .12 * streak) * (1 - schedule)
        draw[:, feeder] = 0
        other_draw = draw.sum(1)[:, None]
        other_variance = ((draw * spread) ** 2).sum(1)[:, None]
        own = demand[:, feeder:feeder + 1] * (1 + .12 * lengths)
        served = np.column_stack([other_draw + own, other_draw])
        independent = np.column_stack([other_variance + (own * spread[feeder]) ** 2, other_variance])
        sd = np.sqrt(independent + (served * common[:, None]) ** 2)
        z = ((1 + margin) * served - supply[:, None]) / np.maximum(.01, sd)
        breaker = 1 / (1 + np.exp(-np.clip(1.7 * z, -35, 35)))
        shed_value = (value * schedule).sum(1) - value[:, feeder] * schedule[:, feeder]
        lost = np.broadcast_to(shed_value[:, None], served.shape).copy()
        lost[:, -1] += value[:, feeder]
        cost = lost + breaker * (value.sum(1)[:, None] - lost)
        future = np.zeros((7, 4))
        choices = np.empty((len(schedule), 7, 4), dtype=bool)
        for h in reversed(range(len(schedule))):
            on = cost[h, :4] + future[:, :1]
            off = cost[h, 4] + penalty + future[next_counts, next_lengths]
            choices[h] = off < on
            future = np.minimum(on, off)
        count, consecutive = 0, 0
        for h in range(len(schedule)):
            off = int(choices[h, count, consecutive])
            schedule[h, feeder] = off
            count = min(6, count + off)
            consecutive = min(3, consecutive + 1) * off
    return schedule


def refined_plan(demand, supply, critical, weight, spread, common, margin, width=36, sweeps=0):
    schedule = plan_station(demand, supply, critical, weight, spread, common, margin, width)
    if not sweeps:
        return schedule
    eligible = np.flatnonzero(~np.asarray(critical, dtype=bool))
    order = eligible[np.argsort(-(demand.mean(0) * weight)[eligible])]
    for i in range(sweeps):
        before = schedule.copy()
        feeder_pass(demand, supply, weight, spread, common, margin, schedule,
                    order if i % 2 == 0 else order[::-1])
        if np.array_equal(before, schedule):
            break
    return schedule


def _read(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _slot(ts):
    return ts.toordinal() * 24 + ts.hour


def _mask_interval(excluded, window, fid, begin, end):
    if end <= begin:
        return
    for slot in range(_slot(begin), _slot(end - timedelta(microseconds=1)) + 1):
        excluded.add((window, fid, slot))


def _history_reference(test_dir, static_dir, catalog):
    """Index fully energized observations by window, feeder and local hour."""
    excluded = set()
    for row in _read(test_dir / "shedding_log.csv"):
        try:
            day = datetime.strptime(row["date"], "%d/%m/%Y").date()
            start = datetime.combine(day, time.fromisoformat(row["start_time"]))
            end_text = row["end_time"]
            end = datetime.combine(day, time.min if end_text == "24:00" else time.fromisoformat(end_text))
            if end <= start:
                end += timedelta(days=1)
            _mask_interval(excluded, row["window_id"], row["feeder_id"], start,
                           end + timedelta(hours=1))
        except ValueError:
            continue
    for row in _read(test_dir / "trip_log.csv"):
        try:
            _mask_interval(excluded, row["window_id"], row["feeder_id"],
                           datetime.fromisoformat(row["trip_time"]), datetime.fromisoformat(row["restored_time"]))
        except ValueError:
            continue
    calendar = {}
    for r in _read(Path(static_dir) / "calendar.csv"):
        calendar[date.fromisoformat(r["date"]).toordinal()] = (int(r["is_holiday"]), int(r["ramadan"]))
    temperatures = {}
    for r in _read(test_dir / "weather.csv"):
        if r["temp_c"]:
            temperatures[r["window_id"], _slot(datetime.fromisoformat(r["ts_local"]))] = float(r["temp_c"])
    values = defaultdict(list)
    for r in _read(test_dir / "meter_readings.csv"):
        f = r["feeder_id"]
        if f not in catalog:
            continue
        try:
            slot = _slot(datetime.fromisoformat(r["ts"]) + timedelta(hours=5))
            w, v, voltage = r["window_id"], float(r["load"]), float(r["voltage_kv"])
        except ValueError:
            continue
        if (w, f, slot) in excluded:
            continue
        cap = float(catalog[f]["capacity_mw"])
        if v > 3 * cap:
            v /= 1000.0
        if 0.025 * cap < v < 1.5 * cap and 9 < voltage < 13:
            values[w, f, slot].append(v)
    history = defaultdict(list)
    for (w, f, slot), readings in values.items():
        history[w, f, slot % 24].append((slot, statistics.median(readings)))
    return history, calendar, temperatures


def _anchor(history, calendar, temperatures, w, f, target, hour, category, forecast):
    samples = []
    target_holiday, target_ramadan = calendar.get(target, (0, 0))
    target_weekend = date.fromordinal(target).weekday() >= 5
    target_temp = temperatures.get((w, target * 24 + hour), 24.)
    sensitivity = {"residential": .023, "mixed": .019, "commercial": .018, "industrial": .008}.get(category, .016)
    for slot, mw in history.get((w, f, hour), ()):
        day = slot // 24
        distance = target - day
        if not 1 <= distance <= 7:
            continue
        holiday, ramadan = calendar.get(day, (0, 0))
        temperature = temperatures.get((w, slot), target_temp)
        cooling = max(0.0, target_temp - 23.0) - max(0.0, temperature - 23.0)
        heating = max(0.0, 13.0 - target_temp) - max(0.0, 13.0 - temperature)
        corrected = mw * math.exp(max(-.24, min(.24, sensitivity * cooling + .008 * heating)))
        if holiday != target_holiday:
            adj = {"commercial": -.13, "industrial": -.10, "mixed": -.04, "residential": .045}.get(category, 0.0)
            corrected *= 1 + adj * (target_holiday - holiday)
        weight = .92 ** (distance - 1)
        if target_weekend != (date.fromordinal(day).weekday() >= 5):
            weight *= .40
        if target_ramadan != ramadan:
            weight *= .6
        samples.append((corrected, weight))
    if not samples:
        return forecast
    samples.sort()
    total = sum(weight for _, weight in samples)
    midpoint = total / 2
    acc = 0.0
    center = samples[-1][0]
    for v, weight in samples:
        acc += weight
        if acc >= midpoint:
            center = v
            break
    winsor = sum(min(1.22 * center, max(.78 * center, v)) * weight for v, weight in samples) / total
    confidence = min(1.0, total / 2.5)
    return confidence * winsor + (1 - confidence) * forecast


def load_stations(test_dir, static_dir, submission_b_rows):
    test_dir = Path(test_dir)
    catalog = {r["feeder_id"]: r for r in _read(Path(static_dir) / "feeders.csv")}
    if hasattr(submission_b_rows, "to_dict"):
        submission_b_rows = submission_b_rows.to_dict("records")
    predicted = {}
    for r in submission_b_rows:
        rid, mw = str(r["row_id"]), float(r["demand_mw"])
        if rid in predicted or not np.isfinite(mw) or mw < 0:
            raise ValueError(f"Invalid demand forecast for row {rid}")
        predicted[rid] = mw
    groups, available = defaultdict(dict), defaultdict(dict)
    count = 0
    targets = {}
    history, calendar, temperatures = _history_reference(test_dir, static_dir, catalog)
    for r in _read(test_dir / "task_b_rows.csv"):
        rid, feeder = str(r["row_id"]), r["feeder_id"]
        group = r["window_id"], catalog[feeder]["grid_station"]
        groups[group][int(r["hour"]), feeder] = rid
        targets[group[0]] = date.fromisoformat(r["date"]).toordinal()
        count += 1
    if count != len(predicted):
        raise ValueError("Task B forecast count differs from target row count")
    for r in _read(test_dir / "station_supply.csv"):
        group = r["window_id"], r["grid_station"]
        available[group][int(r["hour"])] = float(r["available_mw"])
    for key, rows in sorted(groups.items()):
        feeders = sorted({f for _, f in rows})
        idx = np.array([[rows[h, f] for f in feeders] for h in range(24)], dtype=object)
        mw = np.array([[predicted[r] for r in hour] for hour in idx])
        supply = np.array([available[key][h] for h in range(24)])
        critical = np.array([int(catalog[f]["critical"]) for f in feeders], dtype=bool)
        weight = np.array([float(catalog[f]["priority_weight"]) for f in feeders])
        reference = np.array([[_anchor(history, calendar, temperatures, key[0], feeder, targets[key[0]], h,
                                      catalog[feeder]["category"], mw[h, i])
                               for i, feeder in enumerate(feeders)] for h in range(24)])
        yield idx, mw, supply, critical, weight, reference


def settings(model_name):
    if model_name not in {"agy", "codex", "retro"}:
        raise ValueError(f"Unknown model: {model_name}")
    # Relative feeder error, shared station error, mean allowance, beam width,
    # refinement sweeps, historical weight. All candidates use the same policy.
    return .08, .04, .004, 24, 1, .36


def solve(demand, supply, critical, weight, reference, individual, shared, bias, width,
          passes, anchor_weight, disagreement_weight=.14):
    # Correlated forecast error can trip the whole station even when individual
    # feeders appear safe. Widen its uncertainty when recent meters disagree.
    disagreement = np.abs(demand.sum(1) - reference.sum(1)) / np.maximum(demand.sum(1), .5)
    common = shared + disagreement_weight * np.minimum(.40, disagreement)
    draw = (1 - anchor_weight) * demand + anchor_weight * reference
    return refined_plan(draw, supply, critical, weight, np.full(len(weight), individual),
                        common, bias, int(width), int(passes))


def plan_dispatch(test_dir, static_dir, model_name, submission_b_rows):
    """Return row-aligned feeder-hour decisions from target-day demand forecasts."""
    by_id = {}
    for ids, demand, supply, critical, weight, reference in load_stations(test_dir, static_dir, submission_b_rows):
        schedule = solve(demand, supply, critical, weight, reference, *settings(model_name))
        by_id.update((key, int(command)) for key, command in zip(ids.flat, schedule.flat))
    return [{"row_id": row["row_id"], "shed": by_id[row["row_id"]]}
            for row in _read(Path(test_dir) / "task_b_rows.csv")]
