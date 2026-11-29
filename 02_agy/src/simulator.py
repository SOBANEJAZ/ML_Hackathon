from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass
class ReplayBreakdown:
    total_cost: float
    unserved_cost: float
    overload_cost: float
    critical_penalty: float
    daily_limit_penalty: float
    consec_limit_penalty: float
    overload_station_hours: int
    total_shed_feeder_hours: int


def replay_station_day(
    demand_fh: np.ndarray,
    available_h: np.ndarray,
    priority_f: np.ndarray,
    critical_f: np.ndarray,
    shed_fh: np.ndarray,
    init_k_f: np.ndarray | None = None,
) -> Tuple[float, Dict[str, float]]:
    """Exact 6-rule replay simulator for a single (window_id, grid_station, target_day).

    Args:
        demand_fh: shape (F, 24), true unshed demand in MW for each feeder and hour.
        available_h: shape (24,), available station power in MW.
        priority_f: shape (F,), priority_weight per feeder.
        critical_f: shape (F,), binary critical flag (1 = may not be shed).
        shed_fh: shape (F, 24), planned binary shed decisions (0 or 1).
        init_k_f: optional shape (F,), consecutive shed hours ending at hour -1
            (defaults to zeros for day start).

    Rules implemented verbatim from problem specification:
        1. Unserved load cost: demand * priority_weight for every hour a feeder is off.
        2. Overload: if sum of active feeders' effective demand > available_mw,
           station breaker trips; ALL feeders (including critical) lose that hour
           and pay rule 1 cost.
        3. Pick-up after outage: first hour back after k consecutive shed hours
           draws demand * (1 + 0.12 * min(k, 3)). Counts toward overload check.
           ONLY hours YOU shed count toward k (overload-lost hours do NOT).
        4. Critical feeders (critical == 1): shed instruction ignored + charged 30/hr.
        5. Daily limit: > 6 shed hours on target day -> charged 15 per extra hour.
        6. No long outages: > 2 consecutive shed hours -> charged 15 per extra hour.
    """
    n_f, n_h = demand_fh.shape
    assert n_h == 24
    shed = np.asarray(shed_fh, dtype=np.int8)
    crit = np.asarray(critical_f, dtype=np.int8)

    unserved_cost = 0.0
    overload_cost = 0.0
    critical_penalty = 0.0
    consec_penalty = 0.0
    overload_hours = 0

    # Rule 4: shedding critical feeders is ignored and penalized 30 per hour
    crit_violations = (shed == 1) & (crit[:, None] == 1)
    critical_penalty = float(np.sum(crit_violations) * 30.0)
    eff_shed = np.where(crit[:, None] == 1, 0, shed).astype(np.int8)

    # Rule 5: daily limit (> 6 hours off on target day) -> 15 per extra hour
    # Note: track actual executed shed hours per feeder
    daily_off = np.sum(eff_shed, axis=1)
    daily_penalty = float(np.sum(np.maximum(daily_off - 6, 0)) * 15.0)

    k_shed = (
        np.zeros(n_f, dtype=np.int16)
        if init_k_f is None
        else np.asarray(init_k_f, dtype=np.int16).copy()
    )
    consec_day_shed = np.zeros(n_f, dtype=np.int16)

    for h in range(n_h):
        s_h = eff_shed[:, h]
        d_h = demand_fh[:, h]

        # Rule 6: consecutive shedding > 2 hours -> 15 per extra hour
        consec_day_shed = np.where(s_h == 1, consec_day_shed + 1, 0)
        consec_penalty += float(np.sum(consec_day_shed > 2) * 15.0)

        # Rule 3: pick-up applies when feeder stays ON (s_h == 0) after k_shed > 0
        pickup_mult = np.where((s_h == 0) & (k_shed > 0), 1.0 + 0.12 * np.minimum(k_shed, 3), 1.0)
        eff_load = np.where(s_h == 0, d_h * pickup_mult, 0.0)

        # Rule 2: station overload check
        if float(np.sum(eff_load)) > float(available_h[h]):
            overload_hours += 1
            # Every feeder on station loses that hour and pays rule 1 cost
            overload_cost += float(np.sum(d_h * priority_f))
        else:
            # Rule 1: only shed feeders pay unserved load cost
            unserved_cost += float(np.sum(np.where(s_h == 1, d_h * priority_f, 0.0)))

        # Update consecutive shed counter k_shed for next hour:
        # "Only hours you shed count towards k. An hour lost to an overload (rule 2) does not."
        k_shed = np.where(s_h == 1, k_shed + 1, 0)

    total = unserved_cost + overload_cost + critical_penalty + daily_penalty + consec_penalty
    return total, {
        "total_cost": total,
        "unserved_cost": unserved_cost,
        "overload_cost": overload_cost,
        "critical_penalty": critical_penalty,
        "daily_limit_penalty": daily_penalty,
        "consec_limit_penalty": consec_penalty,
        "overload_station_hours": overload_hours,
        "total_shed_feeder_hours": int(np.sum(eff_shed)),
    }


def evaluate_plan_dataframe(
    truth_df: pd.DataFrame,
    plan_df: pd.DataFrame,
    supply_df: pd.DataFrame,
    feeders_df: pd.DataFrame,
) -> ReplayBreakdown:
    """Replay full multi-window Task C plan against ground truth hourly demand.

    Args:
        truth_df: columns [window_id, feeder_id, date, hour, demand_mw]
        plan_df: columns [window_id, feeder_id, date, hour, shed] (or row_id aligned)
        supply_df: columns [window_id, grid_station, date, hour, available_mw]
        feeders_df: feeders metadata
    """
    m = truth_df.merge(
        plan_df[["window_id", "feeder_id", "date", "hour", "shed"]],
        on=["window_id", "feeder_id", "date", "hour"],
        how="inner",
    ).merge(
        feeders_df[["feeder_id", "grid_station", "priority_weight", "critical"]],
        on="feeder_id",
        how="left",
    )

    sup_map = {
        (r.window_id, r.grid_station, pd.Timestamp(r.date).normalize()): None
        for r in supply_df.itertuples(index=False)
    }
    sup_df = supply_df.copy()
    sup_df["date"] = pd.to_datetime(sup_df["date"]).dt.normalize()
    m["date"] = pd.to_datetime(m["date"]).dt.normalize()

    totals = {
        "total_cost": 0.0,
        "unserved_cost": 0.0,
        "overload_cost": 0.0,
        "critical_penalty": 0.0,
        "daily_limit_penalty": 0.0,
        "consec_limit_penalty": 0.0,
        "overload_station_hours": 0,
        "total_shed_feeder_hours": 0,
    }

    sup_groups = {
        k: g.sort_values("hour")["available_mw"].to_numpy(dtype=np.float64)
        for k, g in sup_df.groupby(["window_id", "grid_station", "date"])
    }

    for (wid, gs, dt), g in m.groupby(["window_id", "grid_station", "date"], sort=True):
        fids = sorted(g["feeder_id"].unique())
        piv_d = g.pivot(index="feeder_id", columns="hour", values="demand_mw").reindex(
            index=fids, columns=range(24)
        )
        piv_s = g.pivot(index="feeder_id", columns="hour", values="shed").reindex(
            index=fids, columns=range(24)
        )
        f_meta = (
            g[["feeder_id", "priority_weight", "critical"]]
            .drop_duplicates("feeder_id")
            .set_index("feeder_id")
            .reindex(fids)
        )
        avail = sup_groups[(wid, gs, dt)]
        _, bd = replay_station_day(
            demand_fh=piv_d.to_numpy(dtype=np.float64),
            available_h=avail,
            priority_f=f_meta["priority_weight"].to_numpy(dtype=np.float64),
            critical_f=f_meta["critical"].to_numpy(dtype=np.int8),
            shed_fh=piv_s.to_numpy(dtype=np.int8),
        )
        for k in totals:
            totals[k] += bd[k]

    return ReplayBreakdown(**totals)
