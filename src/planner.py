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
    order = np.argsort(rank, axis=None)
    limit = min(len(order), width * 3)
    while True:
        parents, actions = np.divmod(order[:limit], len(masks))
        proposed = masks[actions]
        daily = counts[parents] + proposed
        consecutive = np.minimum(streak[parents] + 1, 3) * proposed
        states = np.ascontiguousarray(daily.astype(np.uint32) * 4 + consecutive.astype(np.uint32))
        keys = states.view(np.dtype((np.void, states.strides[0]))).ravel()
        _, first = np.unique(keys, return_index=True)
        if len(first) >= width or limit == len(order):
            best = np.sort(first)[:width]
            return parents[best], actions[best]
        limit = min(len(order), limit * 2)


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
