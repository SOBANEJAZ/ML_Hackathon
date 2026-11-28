"""Replay scheduling methods on identical dates, supply profiles, and demand scenarios."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.calibrate_c import validation_cases
from src.optimize_c import plan_station_day_beam, polish_station_day_mc_v2, solve_station_day_milp_v2
from src.simulator import replay_station_day


def compare(data_dir: str, model_dir: Path, output: Path):
    cases, _ = validation_cases(data_dir, model_dir, 15, day_offset=7)
    cfg = json.loads((model_dir / "task_c_config.json").read_text())["best_config"]
    results = {}
    for method in ("no_shed", "milp_mc", "beam", "beam_mc"):
        start = perf_counter()
        costs, overloads = [], 0
        for i, case in enumerate(cases):
            demand, cap, priority, critical, sigma = (
                case[k] for k in ("pred_fh", "avail_h", "prio_f", "crit_f", "sig_fh")
            )
            if method == "no_shed":
                plan = np.zeros_like(demand, dtype=np.int8)
            elif method == "milp_mc":
                plan = solve_station_day_milp_v2(demand, cap, priority, critical, sigma,
                                                 cfg["sigma_scale"], cfg["rho_corr"], cfg["risk_mult"])
            else:
                demand = case["dispatch_fh"]
                plan = plan_station_day_beam(demand, cap, priority, critical, sigma * cfg["sigma_scale"], cfg["rho_corr"])
            if method.endswith("_mc"):
                plan = polish_station_day_mc_v2(demand, sigma, cap, priority, critical, plan,
                                                cfg["sigma_scale"], cfg["rho_corr"], cfg["n_scenarios"], seed=42 + i)
            assert not plan[critical.astype(bool)].any()
            cost, breakdown = replay_station_day(case["true_fh"], cap, priority, critical, plan)
            costs.append(cost)
            overloads += breakdown["overload_station_hours"]
        results[method] = {"cost": float(sum(costs)), "overload_hours": int(overloads),
                           "elapsed_sec": round(perf_counter() - start, 2), "case_costs": costs}
        print(f"{method}: cost {sum(costs):.2f}, {overloads} overload hours", flush=True)
    report = {"station_days": [[c["date"], c["station"]] for c in cases], "results": results}
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    compare(args.data_dir, args.model_dir, args.output)
