from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.clean import load_static_tables
from src.optimize_c import (
    polish_station_day_mc_v2,
    solve_station_day_milp,
    solve_station_day_milp_v2,
)
from src.simulator import replay_station_day


def validation_cases(data_dir: str, model_dir: str, n_val_days: int, day_offset: int = 0):
    """Pair historical demand with a fixed sequence of supply profiles from the same station."""
    mdir = Path(model_dir)
    feeders, _ = load_static_tables(data_dir)
    oof_b = pd.read_pickle(mdir / "task_b_oof.pkl")
    bundle_b = joblib.load(mdir / "task_b_bundle.joblib")

    sigma_df = pd.DataFrame(bundle_b["sigma_table"])
    emp_rho = float(bundle_b["empirical_rho"])

    test_sup = pd.read_csv(Path(data_dir) / "test" / "station_supply.csv")
    gs_cap = feeders.groupby("grid_station")["capacity_mw"].sum().to_dict()
    test_sup["cap_ratio"] = test_sup["available_mw"] / test_sup["grid_station"].map(gs_cap)
    ratio_profiles = {
        gs: [g.sort_values("hour")["cap_ratio"].to_numpy() for _, g in station.groupby("window_id")]
        for gs, station in test_sup.groupby("grid_station")
    }

    oof_b = oof_b.merge(
        feeders[["feeder_id", "grid_station", "priority_weight", "critical", "capacity_mw"]],
        on="feeder_id",
        how="left",
    ).merge(sigma_df, on=["feeder_id", "hour"], how="left")
    oof_b["sigma_mw"] = oof_b["sigma_mw"].fillna(bundle_b["global_std"])

    # 15 validation days spaced across Jul-Oct 2025 & Feb-Jun 2026 (~75 station-days, matching test!)
    all_dates = sorted(
        d for d in oof_b["date"].unique()
        if (pd.Timestamp("2025-07-05") <= d <= pd.Timestamp("2025-10-28"))
        or (pd.Timestamp("2026-02-15") <= d <= pd.Timestamp("2026-06-28"))
    )
    step = max(1, len(all_dates) // n_val_days)
    cand_dates = all_dates[day_offset::step][:n_val_days]

    rng = np.random.default_rng(42)
    cases = []
    for d_idx, dt in enumerate(cand_dates):
        sub_d = oof_b[oof_b["date"] == dt]
        for gs, g in sub_d.groupby("grid_station"):
            fids = sorted(g["feeder_id"].unique())
            if len(fids) < 6:
                continue
            piv_p = g.pivot(index="feeder_id", columns="hour", values="pred_demand_mw").reindex(index=fids, columns=range(24))
            piv_l = g.pivot(index="feeder_id", columns="hour", values="load_mw").reindex(index=fids, columns=range(24))
            piv_c = g.pivot(index="feeder_id", columns="hour", values="is_pure_clean").reindex(index=fids, columns=range(24))
            piv_s = g.pivot(index="feeder_id", columns="hour", values="sigma_mw").reindex(index=fids, columns=range(24))
            if piv_p.isna().any().any():
                continue

            pred_fh = piv_p.to_numpy(dtype=np.float64)
            dispatch_fh = pred_fh
            if "dispatch_demand_mw" in g:
                dispatch = g.pivot(index="feeder_id", columns="hour", values="dispatch_demand_mw")
                dispatch_fh = dispatch.reindex_like(piv_p).fillna(piv_p).to_numpy(dtype=np.float64)
            sig_fh = piv_s.to_numpy(dtype=np.float64)
            z_com = rng.standard_normal((1, 24))
            z_ind = rng.standard_normal(pred_fh.shape)
            sim_true = np.maximum(
                pred_fh + sig_fh * (np.sqrt(emp_rho) * z_com + np.sqrt(1.0 - emp_rho) * z_ind),
                0.05,
            )
            clean_mat = (piv_c.fillna(0).to_numpy() == 1) & np.isfinite(piv_l.to_numpy())
            true_fh = np.where(clean_mat, piv_l.to_numpy(dtype=np.float64), sim_true)

            f_meta = (
                g[["feeder_id", "priority_weight", "critical", "capacity_mw"]]
                .drop_duplicates("feeder_id")
                .set_index("feeder_id")
                .reindex(fids)
            )
            profiles = ratio_profiles[gs]
            prof = profiles[d_idx % len(profiles)]
            avail_h = prof * float(f_meta["capacity_mw"].sum())

            cases.append(
                {
                    "date": str(pd.Timestamp(dt).date()),
                    "station": gs,
                    "true_fh": true_fh,
                    "pred_fh": pred_fh,
                    "dispatch_fh": dispatch_fh,
                    "sig_fh": sig_fh,
                    "avail_h": avail_h,
                    "prio_f": f_meta["priority_weight"].to_numpy(dtype=np.float64),
                    "crit_f": f_meta["critical"].to_numpy(dtype=np.int8),
                }
            )

    return cases, emp_rho


def calibrate_task_c(data_dir: str, model_dir: str, n_val_days: int = 15) -> dict:
    """Select the MILP and Monte Carlo settings on out-of-fold demand forecasts."""
    t0 = time.time()
    mdir = Path(model_dir)
    cases, emp_rho = validation_cases(data_dir, model_dir, n_val_days)
    print(f"[Task C V2] Calibrating on {len(cases)} station-day cases (emp_rho={emp_rho:.3f})...", flush=True)

    noshed_cost = sum(
        replay_station_day(c["true_fh"], c["avail_h"], c["prio_f"], c["crit_f"], np.zeros_like(c["true_fh"], dtype=np.int8))[0]
        for c in cases
    )
    oracle_cost = sum(
        replay_station_day(
            c["true_fh"], c["avail_h"], c["prio_f"], c["crit_f"],
            solve_station_day_milp(c["true_fh"], c["avail_h"], c["prio_f"], c["crit_f"], alpha_demand=0.0, z_station=0.0),
        )[0]
        for c in cases
    )
    print(f"  No-shed cost: {noshed_cost:.1f} | Perfect-foresight Oracle MILP: {oracle_cost:.1f}", flush=True)

    # Sweep V2 Convex-Risk MILP parameters
    milp_grid = [
        (0.95, 0.85, max(emp_rho, 0.15)),
        (1.00, 0.85, max(emp_rho, 0.15)),
        (1.00, 1.00, max(emp_rho, 0.15)),
        (1.05, 1.00, max(emp_rho, 0.20)),
        (1.10, 1.00, max(emp_rho, 0.25)),
        (1.15, 1.00, max(emp_rho, 0.25)),
        (1.20, 1.15, max(emp_rho, 0.30)),
    ]

    results = []
    best_cfg = None
    best_cost = 1e18
    milp_top = []

    for sc, rm, rc in milp_grid:
        t1 = time.time()
        tot = 0.0
        ov_hrs = 0
        for c in cases:
            shed = solve_station_day_milp_v2(
                c["pred_fh"], c["avail_h"], c["prio_f"], c["crit_f"],
                sigma_fh=c["sig_fh"], sigma_scale=sc, rho_corr=rc, risk_mult=rm,
                time_limit=0.4, mip_rel_gap=5e-4,
            )
            cost, bd = replay_station_day(c["true_fh"], c["avail_h"], c["prio_f"], c["crit_f"], shed)
            tot += cost
            ov_hrs += bd["overload_station_hours"]
        rec = {"solver": "v2", "sigma_scale": sc, "risk_mult": rm, "rho_corr": round(rc, 3), "mc_polish": False, "cost": float(tot), "overloads": int(ov_hrs)}
        results.append(rec)
        milp_top.append((tot, sc, rm, rc))
        print(f"  V2 MILP sc={sc:.2f} rm={rm:.2f} rho={rc:.2f} -> cost={tot:.1f} (ov={ov_hrs}) [{time.time()-t1:.1f}s]", flush=True)
        if tot < best_cost:
            best_cost = tot
            best_cfg = {
                "solver": "v2",
                "sigma_scale": sc,
                "risk_mult": rm,
                "rho_corr": float(rc),
                "use_mc_polish": False,
                "n_scenarios": 400,
                "alpha_demand": 0.0,
                "z_station": 0.0,
            }

    # Test fast incremental MC polish on top 3 MILP configs + conservative weather-hedge config!
    milp_top.sort(key=lambda x: x[0])
    mc_candidates = [(sc, rm, rc) for _, sc, rm, rc in milp_top[:3]]
    if (1.15, 1.00, max(emp_rho, 0.25)) not in mc_candidates:
        mc_candidates.append((1.15, 1.00, max(emp_rho, 0.25)))

    for sc, rm, rc in mc_candidates:
        t1 = time.time()
        tot = 0.0
        ov_hrs = 0
        for ci, c in enumerate(cases):
            shed0 = solve_station_day_milp_v2(
                c["pred_fh"], c["avail_h"], c["prio_f"], c["crit_f"],
                sigma_fh=c["sig_fh"], sigma_scale=sc, rho_corr=rc, risk_mult=rm,
                time_limit=0.4, mip_rel_gap=5e-4,
            )
            shed = polish_station_day_mc_v2(
                c["pred_fh"], c["sig_fh"], c["avail_h"], c["prio_f"], c["crit_f"],
                init_shed_fh=shed0, sigma_scale=sc, rho_corr=rc, n_scenarios=400, seed=42 + ci,
            )
            cost, bd = replay_station_day(c["true_fh"], c["avail_h"], c["prio_f"], c["crit_f"], shed)
            tot += cost
            ov_hrs += bd["overload_station_hours"]
        rec = {"solver": "v2", "sigma_scale": sc, "risk_mult": rm, "rho_corr": round(rc, 3), "mc_polish": True, "cost": float(tot), "overloads": int(ov_hrs)}
        results.append(rec)
        print(f"  V2 MILP+MC sc={sc:.2f} rm={rm:.2f} rho={rc:.2f} -> cost={tot:.1f} (ov={ov_hrs}) [{time.time()-t1:.1f}s]", flush=True)
        if tot < best_cost:
            best_cost = tot
            best_cfg = {
                "solver": "v2",
                "sigma_scale": sc,
                "risk_mult": rm,
                "rho_corr": float(rc),
                "use_mc_polish": True,
                "n_scenarios": 400,
                "alpha_demand": 0.0,
                "z_station": 0.0,
            }

    summary = {
        "best_config": best_cfg,
        "best_val_cost": float(best_cost),
        "oracle_val_cost": float(oracle_cost),
        "noshed_val_cost": float(noshed_cost),
        "gap_to_oracle_pct": float(100.0 * (best_cost - oracle_cost) / max(oracle_cost, 1.0)),
        "n_cases": len(cases),
        "grid_results": results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(mdir / "task_c_config.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[Task C V2] Best: {best_cfg} -> cost={best_cost:.1f} (oracle={oracle_cost:.1f}, +{summary['gap_to_oracle_pct']:.1f}%, noshed={noshed_cost:.1f}) in {time.time()-t0:.1f}s",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/home/soban/Projects/hackathon/Start/data")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--n-val-days", type=int, default=15)
    args = parser.parse_args()
    calibrate_task_c(args.data_dir, args.model_dir, args.n_val_days)
