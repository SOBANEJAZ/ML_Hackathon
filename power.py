"""Blend three deployed load forecasts and plan station-day shedding."""

import csv
from pathlib import Path

import numpy as np

if __package__:
    from . import demand_upgrade, dispatch_upgrade
else:
    import demand_upgrade
    import dispatch_upgrade


def _forecast_index(rows, target_ids):
    if hasattr(rows, "to_dict"):
        rows = rows.to_dict("records")
    values = {}
    for row in rows:
        key = str(row["row_id"])
        mw = float(row["demand_mw"])
        if key in values or not np.isfinite(mw) or mw < 0:
            raise ValueError(f"Invalid demand forecast for row {key}")
        values[key] = mw
    if values.keys() != target_ids:
        raise ValueError("Task B component IDs differ from the target IDs")
    return values


def _combine(component, analog, agreement, reference, analog_share, reference_share):
    agy, codex, retro = component
    low = .20 * agy + .55 * codex + .25 * retro
    high = .10 * agy + .20 * codex + .70 * retro
    native = low + (high - low) * agreement
    local = (1 - agreement) ** 1.5
    valid = np.isfinite(analog)
    analog = np.where(valid, analog, native)
    return native + local * (analog_share * (analog - native) +
                             reference_share * (reference - native)) * valid


def _expected_cost(demand, supply, weight, commands, individual, common, margin):
    """Estimate organizer replay loss under independent and common load errors."""
    prior_streak = np.zeros_like(commands)
    for h in range(1, len(commands)):
        prior_streak[h] = np.minimum(prior_streak[h - 1] + 1, 3) * commands[h - 1]
    draw = demand * (1 + .12 * prior_streak) * (1 - commands)
    served = draw.sum(axis=1)
    spread = np.sqrt(((individual * draw) ** 2).sum(axis=1) + (common * served) ** 2)
    z = ((1 + margin) * served - supply) / np.maximum(.01, spread)
    overload = 1 / (1 + np.exp(-np.clip(1.7 * z, -35, 35)))
    value = demand * weight
    shed = (value * commands).sum(axis=1)
    penalty = np.maximum(0, commands.sum(axis=0) - 6).sum()
    penalty += ((prior_streak >= 2) * commands).sum()
    return (shed + overload * (value.sum(axis=1) - shed)).sum() + 15 * penalty


def _plan(forecast, reference, component, limit, critical, weight):
    total = np.maximum(.5, forecast.sum(axis=1))
    independent = np.full(len(weight), .08)
    models = component.sum(axis=2).std(axis=0) / total
    history = np.abs(forecast.sum(axis=1) - reference.sum(axis=1)) / total
    shared = .04 + .55 * np.minimum(.30, models) + .14 * np.minimum(.40, history)
    draw = .75 * forecast + .25 * reference
    margin = .004
    eligible = np.flatnonzero(~critical)
    order = eligible[np.argsort(-(draw.mean(axis=0) * weight)[eligible])]
    first = dispatch_upgrade.refined_plan(draw, limit, critical, weight, independent,
                                          shared, margin, 24, 1)
    second = dispatch_upgrade.plan_station(draw, limit, critical, weight, .8 * independent,
                                           .8 * shared, margin, 24)
    for feeders in (order, order[::-1]):
        dispatch_upgrade.feeder_pass(draw, limit, weight, independent, shared,
                                     margin, second, feeders)
    return min((first, second), key=lambda plan: _expected_cost(
        draw, limit, weight, plan, independent, shared, margin))


def combine_power(test_dir, static_dir, outputs):
    """Return forecast and dispatch rows in the organizer's target-file order."""
    test_dir = Path(test_dir)
    static_dir = Path(static_dir)
    with (test_dir / "task_b_rows.csv").open(encoding="utf-8-sig", newline="") as f:
        keys = [r["row_id"] for r in csv.DictReader(f)]
    target_ids = set(keys)
    if len(target_ids) != len(keys):
        raise ValueError("Duplicate Task B target ID")
    native = [_forecast_index(outputs[model], target_ids) for model in ("agy", "codex", "retro")]
    analog = demand_upgrade.candidate_forecasts(test_dir, static_dir, with_agreement=True)
    values, commands = {}, {}
    retro = [{"row_id": key, "demand_mw": native[-1][key]} for key in keys]
    for ids, _, supply, protected, weight, reference in dispatch_upgrade.load_stations(
            test_dir, static_dir, retro):
        component = np.array([[[model[k] for k in hour] for hour in ids] for model in native])
        features = np.array([[analog[k] for k in hour] for hour in ids])
        historical, agreement = features[:, :, 0], features[:, :, 1]
        agreement = np.where(np.isfinite(historical), np.clip(agreement, 0., 1.), 1.)
        forecast = _combine(component, historical, agreement, reference, .85, .09)
        schedule = _plan(forecast, reference, component, supply, protected, weight)
        values.update((key, round(float(mw), 6)) for key, mw in zip(ids.flat, forecast.flat))
        commands.update((key, int(off)) for key, off in zip(ids.flat, schedule.flat))
    return ([{"row_id": key, "demand_mw": values[key]} for key in keys],
            [{"row_id": key, "shed": commands[key]} for key in keys])
