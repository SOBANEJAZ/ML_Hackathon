from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.clean import load_static_tables
from src.simulator import evaluate_plan_dataframe


def validate_submission(sub_dir: str, data_dir: str = "/home/soban/Projects/hackathon/Start/data") -> None:
    sdir = Path(sub_dir)
    ddir = Path(data_dir)
    tdir = ddir / "test"

    feeders, _ = load_static_tables(ddir)
    sa = pd.read_csv(tdir / "sample_submission_a.csv")
    sb = pd.read_csv(tdir / "sample_submission_b.csv")
    sc = pd.read_csv(tdir / "sample_submission_c.csv")
    tb = pd.read_csv(tdir / "task_b_rows.csv")
    sup = pd.read_csv(tdir / "station_supply.csv")

    a = pd.read_csv(sdir / "submission_a.csv")
    b = pd.read_csv(sdir / "submission_b.csv")
    c = pd.read_csv(sdir / "submission_c.csv")

    # 1. Exact schema & alignment checks
    assert list(a.columns) == list(sa.columns), f"A cols mismatch: {a.columns}"
    assert list(b.columns) == list(sb.columns), f"B cols mismatch: {b.columns}"
    assert list(c.columns) == list(sc.columns), f"C cols mismatch: {c.columns}"
    assert len(a) == len(sa) and (a["row_id"].to_numpy() == sa["row_id"].to_numpy()).all()
    assert len(b) == len(sb) and (b["row_id"].to_numpy() == sb["row_id"].to_numpy()).all()
    assert len(c) == len(sc) and (c["row_id"].to_numpy() == sc["row_id"].to_numpy()).all()
    assert not a.isna().any().any() and not b.isna().any().any() and not c.isna().any().any()

    # 2. Value bounds & domain checks
    assert a["trip_prob"].between(0.0, 1.0).all()
    assert set(a["trip_flag"].unique()).issubset({0, 1})
    assert np.isfinite(b["demand_mw"]).all() and (b["demand_mw"] > 0.0).all()
    assert set(c["shed"].unique()).issubset({0, 1})

    # Enforce the critical-feeder lock and report replay charges under predicted demand.
    truth_proxy = tb.merge(b, on="row_id")
    plan_df = tb.merge(c, on="row_id")
    bd = evaluate_plan_dataframe(truth_proxy, plan_df, sup, feeders)
    assert bd.critical_penalty == 0, "The plan sheds a critical feeder"

    print(f"=== SUBMISSION VALIDATION PASSED: {sdir} ===")
    print(
        f"  Task A: rows={len(a)}, mean_prob={a['trip_prob'].mean():.4f}, "
        f"p95={a['trip_prob'].quantile(0.95):.4f}, flagged={a['trip_flag'].sum()} ({a['trip_flag'].mean()*100:.2f}%)"
    )
    print(
        f"  Task B: rows={len(b)}, mean={b['demand_mw'].mean():.3f} MW, "
        f"min={b['demand_mw'].min():.3f}, p50={b['demand_mw'].median():.3f}, max={b['demand_mw'].max():.3f}"
    )
    print(
        f"  Task C (against forecast B): shed_hrs={bd.total_shed_feeder_hours} ({c['shed'].mean()*100:.2f}%), "
        f"crit_pen={bd.critical_penalty:.1f}, daily_pen={bd.daily_limit_penalty:.1f}, "
        f"consec_pen={bd.consec_limit_penalty:.1f}, forecast_overloads={bd.overload_station_hours}, "
        f"forecast_cost={bd.total_cost:.1f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sub_dir")
    parser.add_argument("--data-dir", default="/home/soban/Projects/hackathon/Start/data")
    args = parser.parse_args()
    validate_submission(args.sub_dir, args.data_dir)
