"""
Technoverse 5.0 "FEEDER-24" — Exact Task C Replay Cost Evaluator & Unit Tests.

Implements the exact competition Task C replay specification:
  1. Planned shed hour cost = real_demand * priority_weight.
  2. Pick-up multiplier on hour h when feeder is ON after k consecutive hours
     shed BY OUR PLAN (k starts at 0 at hour 0 of the target day, capped at 3;
     overload hours do NOT increment k):
       effective_load = real_demand * (1 + 0.12 * min(k, 3))
  3. Station overload check per (grid_station, hour):
       If sum of ON feeders' effective_load > available_mw, the station breaker
       opens and ALL feeders on that station (critical included!) pay
       real_demand * priority_weight for that hour (replacing any planned shed
       cost for that hour on that station, so no double counting).
  4. Critical feeder (critical == 1) shed -> shed decision is IGNORED (feeder
     stays ON and draws power) + penalty 30 per hour.
  5. Daily limit: total effective shed hours > 6 on target day -> 15 per extra hour.
  6. Consecutive limit: consecutive effective shed hours > 2 -> 15 per extra hour.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

CLPU_RATE = 0.12
CLPU_MAX_K = 3
CRITICAL_PENALTY = 30.0
DAILY_LIMIT = 6
DAILY_EXTRA_PENALTY = 15.0
CONSEC_LIMIT = 2
CONSEC_EXTRA_PENALTY = 15.0


def evaluate_task_c_day(
    demand_df: pd.DataFrame,
    shed_df: pd.DataFrame,
    supply_df: pd.DataFrame,
    feeders_df: pd.DataFrame,
) -> Dict[str, float]:
    """
    Evaluate exact Task C replay cost for a SINGLE target day (or single window_id).

    Parameters
    ----------
    demand_df : columns ['feeder_id', 'hour', 'demand_mw']
    shed_df   : columns ['feeder_id', 'hour', 'shed'] (0 or 1)
    supply_df : columns ['grid_station', 'hour', 'available_mw']
    feeders_df: columns ['feeder_id', 'grid_station', 'critical', 'priority_weight']

    Returns
    -------
    dict with detailed cost breakdown and total_cost.
    """
    fmeta = feeders_df[["feeder_id", "grid_station", "critical", "priority_weight"]].drop_duplicates("feeder_id")
    df = (
        demand_df[["feeder_id", "hour", "demand_mw"]]
        .merge(shed_df[["feeder_id", "hour", "shed"]], on=["feeder_id", "hour"], how="inner")
        .merge(fmeta, on="feeder_id", how="left")
    )
    if len(df) != len(demand_df):
        raise ValueError(f"Mismatch after merge: {len(df)} vs {len(demand_df)} rows")

    supply_map = supply_df.set_index(["grid_station", "hour"])["available_mw"].to_dict()

    shed_cost = 0.0
    overload_cost = 0.0
    critical_penalty = 0.0
    daily_penalty = 0.0
    consec_penalty = 0.0
    overload_station_hours = 0
    total_effective_shed_hours = 0

    for gs, g_st in df.groupby("grid_station"):
        feeders_in_st = sorted(g_st["feeder_id"].unique())
        # State per feeder: consecutive shed hours k (starts at 0 at hour 0)
        k_state = {fid: 0 for fid in feeders_in_st}
        daily_shed_cnt = {fid: 0 for fid in feeders_in_st}

        for hr in range(24):
            sub = g_st[g_st["hour"] == hr]
            avail = float(supply_map[(gs, hr)])

            # First evaluate planned sheds (ignoring critical sheds with penalty 30)
            eff_shed = {}
            eff_load_sum = 0.0
            planned_shed_cost_hr = 0.0
            all_feeder_cost_hr = 0.0

            for r in sub.itertuples(index=False):
                fid = r.feeder_id
                d = float(r.demand_mw)
                w = float(r.priority_weight)
                crit = int(r.critical)
                req_shed = int(r.shed)
                all_feeder_cost_hr += d * w

                if req_shed == 1 and crit == 1:
                    # Ignored + penalty 30; feeder stays ON
                    critical_penalty += CRITICAL_PENALTY
                    eff_shed[fid] = 0
                else:
                    eff_shed[fid] = 1 if req_shed == 1 else 0

                if eff_shed[fid] == 1:
                    planned_shed_cost_hr += d * w
                else:
                    # Feeder is ON: apply pick-up multiplier from prior planned shed streak
                    mult = 1.0 + CLPU_RATE * min(k_state[fid], CLPU_MAX_K)
                    eff_load_sum += d * mult

            # Station overload check
            if eff_load_sum > avail + 1e-9:
                # Breaker opens: ALL feeders pay real_demand * priority_weight;
                # overload hours do NOT increment k (we still update k based on planned shed?
                # Spec: "overload hours do NOT increment k" -> ON feeders reset k to 0,
                # and feeders that were shed by our plan... wait: if we shed them, our plan
                # shed them; overload affects ON feeders and does not count as planned shed!).
                overload_station_hours += 1
                overload_cost += all_feeder_cost_hr
                for fid in feeders_in_st:
                    if eff_shed[fid] == 1:
                        # Planned shed still counts toward daily/consecutive plan rules
                        k_state[fid] += 1
                        daily_shed_cnt[fid] += 1
                        total_effective_shed_hours += 1
                        if k_state[fid] > CONSEC_LIMIT:
                            consec_penalty += CONSEC_EXTRA_PENALTY
                    else:
                        # Overload hour does NOT increment k; feeder was ON in our plan
                        k_state[fid] = 0
            else:
                shed_cost += planned_shed_cost_hr
                for fid in feeders_in_st:
                    if eff_shed[fid] == 1:
                        k_state[fid] += 1
                        daily_shed_cnt[fid] += 1
                        total_effective_shed_hours += 1
                        if k_state[fid] > CONSEC_LIMIT:
                            consec_penalty += CONSEC_EXTRA_PENALTY
                    else:
                        k_state[fid] = 0

        for fid in feeders_in_st:
            if daily_shed_cnt[fid] > DAILY_LIMIT:
                daily_penalty += (daily_shed_cnt[fid] - DAILY_LIMIT) * DAILY_EXTRA_PENALTY

    total_cost = shed_cost + overload_cost + critical_penalty + daily_penalty + consec_penalty
    return {
        "total_cost": float(total_cost),
        "shed_cost": float(shed_cost),
        "overload_cost": float(overload_cost),
        "critical_penalty": float(critical_penalty),
        "daily_penalty": float(daily_penalty),
        "consec_penalty": float(consec_penalty),
        "overload_station_hours": int(overload_station_hours),
        "total_shed_hours": int(total_effective_shed_hours),
    }


def evaluate_task_c_multi_window(
    demand_df: pd.DataFrame,
    shed_df: pd.DataFrame,
    supply_df: pd.DataFrame,
    feeders_df: pd.DataFrame,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Evaluate Task C replay across multiple window_ids and return (aggregate_dict, per_window_df)."""
    per_win = []
    for wid in sorted(demand_df["window_id"].unique()):
        res = evaluate_task_c_day(
            demand_df[demand_df["window_id"] == wid],
            shed_df[shed_df["window_id"] == wid],
            supply_df[supply_df["window_id"] == wid],
            feeders_df,
        )
        res["window_id"] = wid
        per_win.append(res)
    wdf = pd.DataFrame(per_win)
    agg = {
        k: float(wdf[k].sum()) if k != "overload_station_hours" and k != "total_shed_hours" else int(wdf[k].sum())
        for k in [
            "total_cost",
            "shed_cost",
            "overload_cost",
            "critical_penalty",
            "daily_penalty",
            "consec_penalty",
            "overload_station_hours",
            "total_shed_hours",
        ]
    }
    agg["mean_window_cost"] = float(wdf["total_cost"].mean())
    return agg, wdf


def run_unit_tests() -> None:
    """Quick deterministic unit tests verifying all 6 Task C replay rules."""
    feeders = pd.DataFrame(
        [
            {"feeder_id": "F1", "grid_station": "GS1", "critical": 1, "priority_weight": 10.0},
            {"feeder_id": "F2", "grid_station": "GS1", "critical": 0, "priority_weight": 1.0},
            {"feeder_id": "F3", "grid_station": "GS1", "critical": 0, "priority_weight": 2.0},
        ]
    )

    def make_day(d1=2.0, d2=2.0, d3=2.0, avail=10.0, shed_plan=None):
        dem_rows, shed_rows, sup_rows = [], [], []
        shed_plan = shed_plan or {}
        for h in range(24):
            sup_rows.append({"grid_station": "GS1", "hour": h, "available_mw": avail[h] if isinstance(avail, dict) else avail})
            for fid, d in [("F1", d1), ("F2", d2), ("F3", d3)]:
                dem_rows.append({"feeder_id": fid, "hour": h, "demand_mw": d})
                shed_rows.append({"feeder_id": fid, "hour": h, "shed": shed_plan.get((fid, h), 0)})
        return pd.DataFrame(dem_rows), pd.DataFrame(shed_rows), pd.DataFrame(sup_rows)

    # Test 1: No shed, plenty of supply -> zero cost
    d, s, sup = make_day(avail=10.0)
    r = evaluate_task_c_day(d, s, sup, feeders)
    assert np.isclose(r["total_cost"], 0.0), f"Test 1 failed: {r}"

    # Test 2: Planned shed cost = real_demand * priority_weight
    d, s, sup = make_day(d2=3.0, avail=10.0, shed_plan={("F2", 5): 1})
    r = evaluate_task_c_day(d, s, sup, feeders)
    assert np.isclose(r["shed_cost"], 3.0) and np.isclose(r["total_cost"], 3.0), f"Test 2 failed: {r}"

    # Test 3: Pick-up multiplier triggers overload on 1st hour back!
    # Normal sum = 2 + 2 + 2 = 6.0. Shed F2 at h=0,1 (k=2) -> at h=2 F2 effective load = 2*(1+0.24)=2.48 -> sum=6.48 > 6.40!
    d, s, sup = make_day(d1=2.0, d2=2.0, d3=2.0, avail={h: (6.40 if h == 2 else 10.0) for h in range(24)}, shed_plan={("F2", 0): 1, ("F2", 1): 1})
    r = evaluate_task_c_day(d, s, sup, feeders)
    # Shed cost h=0,1 = 2*1 + 2*1 = 4.0; overload at h=2 = 2*10 + 2*1 + 2*2 = 26.0; total = 30.0
    assert r["overload_station_hours"] == 1 and np.isclose(r["overload_cost"], 26.0) and np.isclose(r["total_cost"], 30.0), f"Test 3 failed: {r}"

    # Test 4: Overload hour does NOT increment k!
    # Force overload at h=0 (avail=5.0 < 6.0, no shed), then h=1 avail=6.05 -> if overload incremented k, load would be 6*1.12=6.72 > 6.05; since it doesn't, load=6.0 <= 6.05!
    d, s, sup = make_day(d1=2.0, d2=2.0, d3=2.0, avail={h: (5.0 if h == 0 else 6.05) for h in range(24)})
    r = evaluate_task_c_day(d, s, sup, feeders)
    assert r["overload_station_hours"] == 1 and np.isclose(r["total_cost"], 26.0), f"Test 4 failed: {r}"

    # Test 5: Critical feeder shed -> ignored (stays ON!) + penalty 30
    # Set avail=5.0 at h=0, try to shed F1 (critical) -> ignored -> load still 6.0 > 5.0 -> overload (26) + critical penalty (30) = 56!
    d, s, sup = make_day(d1=2.0, d2=2.0, d3=2.0, avail={h: (5.0 if h == 0 else 10.0) for h in range(24)}, shed_plan={("F1", 0): 1})
    r = evaluate_task_c_day(d, s, sup, feeders)
    assert np.isclose(r["critical_penalty"], 30.0) and r["overload_station_hours"] == 1 and np.isclose(r["total_cost"], 56.0), f"Test 5 failed: {r}"

    # Test 6: Consecutive (>2h -> +15/extra hr) and Daily (>6h -> +15/extra hr) + CLPU capped at k=3
    # Shed F2 for 4 consecutive hours (h=0,1,2,3) -> consec extra = 2*15 = 30; plus 4 more non-consec hours (h=6,7,10,11) -> total 8h -> daily extra = 2*15 = 30!
    # Also test CLPU cap at k=3 on h=4: F2 load = 2*(1 + 0.12*3) = 2.72 -> sum = 6.72 <= 6.75 (would be 6.96 > 6.75 if uncapped at k=4!).
    plan = {("F2", h): 1 for h in [0, 1, 2, 3, 6, 7, 10, 11]}
    d, s, sup = make_day(d1=2.0, d2=2.0, d3=2.0, avail={h: (6.75 if h == 4 else 10.0) for h in range(24)}, shed_plan=plan)
    r = evaluate_task_c_day(d, s, sup, feeders)
    expected_shed = 8 * 2.0 * 1.0  # 16.0
    assert (
        r["overload_station_hours"] == 0
        and np.isclose(r["shed_cost"], expected_shed)
        and np.isclose(r["consec_penalty"], 30.0)
        and np.isclose(r["daily_penalty"], 30.0)
        and np.isclose(r["total_cost"], expected_shed + 60.0)
    ), f"Test 6 failed: {r}"

    print("ALL 6 TASK C REPLAY UNIT TESTS PASSED.")


if __name__ == "__main__":
    run_unit_tests()
