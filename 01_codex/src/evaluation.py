"""Evaluate all schedules on the same station budgets and observed feeder roster."""

from dataclasses import dataclass

import numpy as np

from .inputs import feeder_values
from .planner import refined_plan, replay
from .risk import classification_scores


FRACTIONS = np.repeat([0.99, 0.89, 0.85, 0.80], [7, 5, 6, 6])


@dataclass(frozen=True)
class StationDay:
    day_index: int
    station: str
    members: np.ndarray
    critical: np.ndarray
    weight: np.ndarray
    supply: np.ndarray
    truth: np.ndarray
    measured: np.ndarray


def station_days(catalog, days, truth, reference):
    stations = feeder_values(catalog, "grid_station", str)
    commissioned = feeder_values(catalog, "commissioned", str)
    critical = feeder_values(catalog, "critical", int)
    weights = feeder_values(catalog, "priority_weight")
    result = []
    for i, day in enumerate(days):
        active = commissioned <= day.isoformat()
        for station in np.unique(stations[active]):
            members = np.flatnonzero(active & (stations == station))
            actual = truth[i][:, members]
            budget = FRACTIONS * reference[i][:, members].sum(1)
            budget.setflags(write=False)
            result.append(StationDay(i, str(station), members, critical[members], weights[members],
                                     budget, actual, np.isfinite(actual).all(axis=1)))
    return result


def evaluate_plan(cases, forecast, errors, width=36, margin=None, sweeps=0):
    total_cost, no_shed_cost = 0.0, 0.0
    measured, breakers, no_shed_breakers, excess, long = 0, 0, 0, 0, 0
    spread = np.asarray(errors["independent"])
    for case in cases:
        valid = case.measured
        if not np.any(valid):
            continue
        m = case.members
        chosen = refined_plan(forecast[case.day_index][:, m], case.supply, case.critical, case.weight,
                              spread[m], errors["common"][case.station],
                              errors["margin"][case.station] if margin is None else margin, width, sweeps)
        if np.any(chosen[:, case.critical.astype(bool)]):
            raise ValueError("Planner attempted to shed a critical feeder")
        cost, opened, _ = replay(case.truth, case.supply, case.critical, case.weight, chosen)
        none, base_open, _ = replay(case.truth, case.supply, case.critical, case.weight, np.zeros_like(chosen))
        total_cost += cost[valid].sum()
        no_shed_cost += none[valid].sum()
        breakers += int(opened[valid].sum())
        no_shed_breakers += int(base_open[valid].sum())
        measured += int(valid.sum())
        excess += int(((chosen.cumsum(0) > 6) & (chosen != 0) & valid[:, None]).sum())
        long += int((chosen[2:] * chosen[1:-1] * chosen[:-2] * valid[2:, None]).sum())
    return {"plan_cost": float(total_cost), "no_shed_cost": float(no_shed_cost),
            "plan_breaker_hours": breakers, "no_shed_breaker_hours": no_shed_breakers,
            "long_shed_feeder_hours": long, "excess_shed_feeder_hours": excess,
            "complete_station_hours": measured, "total_station_hours": len(cases) * 24}


def trip_scores(probability, labels, cut):
    scores = classification_scores(probability, labels, cut)
    ok = np.isfinite(labels)
    flagged = probability[ok] >= cut
    truth = labels[ok].astype(bool)
    scores.update(alerts=int(flagged.sum()), false_alerts=int((flagged & ~truth).sum()),
                  missed_trips=int((~flagged & truth).sum()), threshold=float(cut))
    return scores


def forecast_scores(actual, forecast, cases):
    from .training import demand_scores

    result = demand_scores(actual, forecast)
    station_error, peak_error = [], []
    for case in cases:
        error = (forecast[case.day_index][:, case.members] - case.truth).sum(1)
        station_error.extend(error[case.measured])
        peak = case.measured & (np.arange(24) >= 18) & (np.arange(24) < 23)
        peak_error.extend(error[peak])
    for name, errors in (("station", station_error), ("station_evening_18_22", peak_error)):
        result[name + "_hours"] = len(errors)
        result[name + "_rmse_mw"] = float(np.sqrt(np.mean(np.square(errors)))) if errors else None
    return result
