"""Choose hourly shed instructions and replay the published scoring rules."""

from functools import lru_cache

import numpy as np

from .inputs import feeder_values


def calibrate_errors(observed, predicted, catalog):
    stations = feeder_values(catalog, "grid_station", str)
    n = len(stations)
    rel = np.clip((observed - predicted) / np.maximum(predicted, 0.5), -0.65, 0.65).reshape(-1, n)
    spread = np.zeros(n)
    common, margin = {}, {}
    for station in np.unique(stations):
        members = np.flatnonzero(stations == station)
        x = rel[:, members]
        pair_cov = []
        for j in range(len(members)):
            for k in range(j):
                ok = np.isfinite(x[:, j]) & np.isfinite(x[:, k])
                if ok.sum() >= 12:
                    pair_cov.append(np.cov(x[ok, j], x[ok, k])[0, 1])
        shared = np.sqrt(max(0.000225, np.median(pair_cov) if pair_cov else 0))
        common[str(station)] = float(np.clip(shared, 0.015, 0.20))
        bias = np.nanmedian(x) if np.isfinite(x).any() else 0
        margin[str(station)] = float(np.clip(0.01 + bias, 0.01, 0.10))
        for j, f in enumerate(members):
            finite = x[np.isfinite(x[:, j]), j]
            var = np.mean(finite ** 2) if len(finite) else 0.01
            spread[f] = np.sqrt(max(0.035 ** 2, var - shared ** 2))
    return {"independent": spread.tolist(), "common": common, "margin": margin}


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
        sd = np.sqrt(independent_variance + (served * common) ** 2)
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
        sd = np.sqrt(independent + (served * common) ** 2)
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


def replay(demand, supply, critical, weight, instruction):
    critical = np.asarray(critical, dtype=bool)
    count = np.zeros(len(critical), dtype=int)
    streak = np.zeros_like(count)
    costs, breakers, draws = [], [], []
    for mw, limit, requested in zip(demand, supply, instruction):
        invalid = requested.astype(bool) & critical
        off = requested.astype(bool) & ~critical
        pickup = 1 + 0.12 * np.minimum(3, streak)
        served = (mw[~off] * pickup[~off]).sum()
        overload = served > limit
        value = mw * weight
        count += off
        streak = (streak + 1) * off
        penalty = 30 * invalid.sum() + 15 * (((count > 6) & off).sum() + (streak > 2).sum())
        costs.append((value.sum() if overload else value[off].sum()) + penalty)
        breakers.append(overload)
        draws.append(served)
    return np.array(costs), np.array(breakers), np.array(draws)


def station_spec(catalog, errors, station, day=None):
    active = feeder_values(catalog, "grid_station", str) == station
    if day is not None:
        active &= feeder_values(catalog, "commissioned", str) <= day.isoformat()
    members = np.flatnonzero(active)
    return (members, feeder_values(catalog, "critical", int)[members],
            feeder_values(catalog, "priority_weight")[members],
            np.array(errors["independent"])[members], errors["common"][station], errors["margin"][station])
