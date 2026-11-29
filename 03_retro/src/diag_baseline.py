"""
Quick Error Diagnostic on Baseline (sub1) Validation Split (Mar-Jun 2026).
Inspects Task B feeder/hour/station-sum errors, Task A feature importance & FN/FP
clusters (including missed trip causes!), and Task C cost & overload breakdown.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, r2_score, roc_auc_score, root_mean_squared_error

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cleaning import load_and_clean_train
from features import TASK_A_FEATURES, TASK_B_FEATURES, build_features_for_train_dates, build_features_from_windows
from optimize_c import optimize_task_c_schedule
from replay_task_c import evaluate_task_c_multi_window
from validation import VAL_TARGET_DATES, VAL_TRAIN_CUTOFF_DATE, build_validation_windows


def main() -> None:
    clean_train = load_and_clean_train(DATA_DIR)
    test_supply = pd.read_csv(DATA_DIR / "test" / "station_supply.csv")
    val_bundle = build_validation_windows(clean_train, VAL_TARGET_DATES, test_supply_df=test_supply)

    all_dates = sorted(clean_train["task_a"]["date"].unique())
    strict_train_dates = [d for d in all_dates if "2025-03-08" <= d < VAL_TRAIN_CUTOFF_DATE.strftime("%Y-%m-%d")]

    val_fa, val_fb = build_features_from_windows(val_bundle, build_a=True, build_b=True)
    tr_fa, tr_fb = build_features_for_train_dates(clean_train, strict_train_dates, build_a=True, build_b=True)

    cat_cols = ["feeder_idx", "station_idx", "category_idx"]

    # --- TASK B ---
    val_b_mask = val_fb["is_valid_task_b_target"].values
    mb = lgb.LGBMRegressor(
        objective="regression", metric="rmse", learning_rate=0.04, num_leaves=63,
        min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_alpha=0.5, reg_lambda=2.0, n_estimators=580, random_state=42, n_jobs=-1, verbose=-1
    )
    mb.fit(tr_fb[TASK_B_FEATURES], tr_fb["demand_mw_clean"].values, categorical_feature=cat_cols)
    val_fb["pred_b"] = np.clip(mb.predict(val_fb[TASK_B_FEATURES]), 0.0, None)

    vb = val_fb[val_b_mask].copy()
    vb["err"] = vb["demand_mw_clean"] - vb["pred_b"]  # real - pred (positive = under-predicted!)
    vb["sq_err"] = vb["err"] ** 2

    print("=" * 90)
    print("DIAGNOSTIC 1: TASK B DEMAND ERRORS")
    print("=" * 90)
    print(f"Overall Val RMSE={root_mean_squared_error(vb['demand_mw_clean'], vb['pred_b']):.4f} | R2={r2_score(vb['demand_mw_clean'], vb['pred_b']):.5f} | Bias(real-pred)={vb['err'].mean():+.4f}")

    # Top 10 worst feeders by RMSE
    f_err = vb.groupby(["feeder_id", "category", "grid_station", "capacity_mw"]).agg(
        n=("err", "count"),
        rmse=("sq_err", lambda s: float(np.sqrt(s.mean()))),
        bias=("err", "mean"),
        std=("err", "std"),
    ).reset_index().sort_values("rmse", ascending=False)
    print("\nTop 10 Worst Feeders by RMSE:")
    print(f_err.head(10).round(4).to_string(index=False))

    # Top 10 worst hours by RMSE
    h_err = vb.groupby("hour").agg(
        n=("err", "count"),
        rmse=("sq_err", lambda s: float(np.sqrt(s.mean()))),
        bias=("err", "mean"),
        std=("err", "std"),
    ).reset_index().sort_values("rmse", ascending=False)
    print("\nTop 10 Worst Hours by RMSE:")
    print(h_err.head(10).round(4).to_string(index=False))

    # Worst validation target dates (holidays / heatwaves / Ramadan?)
    d_err = vb.groupby(["window_id", "date", "is_holiday", "ramadan", "dow"]).agg(
        n=("err", "count"),
        rmse=("sq_err", lambda s: float(np.sqrt(s.mean()))),
        bias=("err", "mean"),
        day_temp_max=("day_temp_max", "first"),
    ).reset_index().sort_values("rmse", ascending=False)
    print("\nValidation Dates Ranked by Task B RMSE:")
    print(d_err.round(4).to_string(index=False))

    # Top 15 Task B feature importances (gain)
    imp_b = pd.DataFrame({"feature": TASK_B_FEATURES, "gain": mb.booster_.feature_importance(importance_type="gain")}).sort_values("gain", ascending=False)
    print("\nTop 15 Task B Features (Gain):")
    print(imp_b.head(15).to_string(index=False))

    # Station-level sum error distribution (sum_real - sum_pred) per (station, hour)!
    # Use full val_fb with real_demand_for_replay vs pred_b so every (window, station, hour) has all feeders
    st_df = val_fb[["window_id", "feeder_id", "grid_station", "hour", "pred_b"]].merge(
        val_bundle["task_b_rows"][["window_id", "feeder_id", "hour", "real_demand_for_replay"]],
        on=["window_id", "feeder_id", "hour"],
    )
    st_df["err"] = st_df["real_demand_for_replay"] - st_df["pred_b"]
    st_sum = st_df.groupby(["window_id", "grid_station", "hour"]).agg(
        sum_real=("real_demand_for_replay", "sum"),
        sum_pred=("pred_b", "sum"),
        sum_err=("err", "sum"),
        n_f=("feeder_id", "count"),
    ).reset_index()

    # Compare empirical station sum std vs quadrature sqrt(sum(std_f^2)) and linear sum(std_f)!
    f_std = st_df.groupby("feeder_id")["err"].std()
    st_quad = st_df[["grid_station", "feeder_id"]].drop_duplicates().assign(s=lambda x: x["feeder_id"].map(f_std))
    st_quad_agg = st_quad.groupby("grid_station")["s"].agg(
        quad_std=lambda s: float(np.sqrt((s ** 2).sum())),
        lin_std="sum",
    )
    st_emp = st_sum.groupby("grid_station")["sum_err"].agg(
        mean="mean",
        emp_std="std",
        p80=lambda s: float(s.quantile(0.80)),
        p90=lambda s: float(s.quantile(0.90)),
        p95=lambda s: float(s.quantile(0.95)),
    )
    print("\nStation-Level Sum Error Distribution (sum_real - sum_pred) per Grid Station:")
    st_tbl = st_emp.join(st_quad_agg)
    st_tbl["emp/quad_ratio"] = st_tbl["emp_std"] / st_tbl["quad_std"]
    st_tbl["emp/lin_ratio"] = st_tbl["emp_std"] / st_tbl["lin_std"]
    print(st_tbl.round(3).to_string())
    print(
        f"Global station-hour sum_err: mean={st_sum['sum_err'].mean():+.3f}, std={st_sum['sum_err'].std():.3f}, "
        f"p80={st_sum['sum_err'].quantile(0.80):.3f}, p90={st_sum['sum_err'].quantile(0.90):.3f}, p95={st_sum['sum_err'].quantile(0.95):.3f}"
    )

    # --- TASK A ---
    print("\n" + "=" * 90)
    print("DIAGNOSTIC 2: TASK A TRIP RISK ERRORS & FEATURE IMPORTANCE")
    print("=" * 90)
    ma = lgb.LGBMClassifier(
        objective="binary", metric="auc", learning_rate=0.03, num_leaves=31,
        min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=1.0, reg_lambda=5.0, n_estimators=126, random_state=42, n_jobs=-1, verbose=-1
    )
    ma.fit(tr_fa[TASK_A_FEATURES], tr_fa["trip"].values, categorical_feature=cat_cols)
    val_fa["prob_a"] = ma.predict_proba(val_fa[TASK_A_FEATURES])[:, 1]
    val_fa["pred_a"] = (val_fa["prob_a"] >= 0.18).astype(int)

    imp_a = pd.DataFrame({"feature": TASK_A_FEATURES, "gain": ma.booster_.feature_importance(importance_type="gain")}).sort_values("gain", ascending=False)
    print("Top 20 Task A Features (Gain):")
    print(imp_a.head(20).to_string(index=False))

    # Breakdown of TP, FP, FN by block & by trip_log cause!
    val_fa["outcome"] = np.where(
        (val_fa["trip"] == 1) & (val_fa["pred_a"] == 1), "TP",
        np.where((val_fa["trip"] == 1) & (val_fa["pred_a"] == 0), "FN",
                 np.where((val_fa["trip"] == 0) & (val_fa["pred_a"] == 1), "FP", "TN"))
    )
    print("\nTask A Outcomes by Block (0..3):")
    print(pd.crosstab(val_fa["block"], val_fa["outcome"], margins=True))

    print("\nTask A Outcomes by Feeder Category:")
    print(pd.crosstab(val_fa["category"], val_fa["outcome"], margins=True))

    # Check actual trip_log causes for TP vs FN!
    tr_trip = clean_train["trip"].copy()
    tr_trip["date"] = tr_trip["trip_ts"].dt.strftime("%Y-%m-%d")
    tr_trip["block"] = tr_trip["trip_ts"].dt.hour // 6
    val_pos = val_fa[val_fa["trip"] == 1][["feeder_id", "date", "block", "prob_a", "outcome"]].merge(
        tr_trip[["feeder_id", "date", "block", "cause"]], on=["feeder_id", "date", "block"], how="left"
    )
    print("\nTask A Positive Trips (TP vs FN) by Actual Trip Cause:")
    print(val_pos.groupby("cause").agg(
        total=("outcome", "count"),
        TP=("outcome", lambda s: int((s == "TP").sum())),
        FN=("outcome", lambda s: int((s == "FN").sum())),
        recall=("outcome", lambda s: float((s == "TP").mean())),
        mean_prob=("prob_a", "mean"),
    ).round(3).to_string())

    # Check if actual/predicted block demand / capacity differentiates TP/FN from TN!
    blk_pred = val_fb.groupby(["window_id", "feeder_id", "hour"]).first().reset_index()
    blk_pred["block"] = blk_pred["hour"] // 6
    bp = blk_pred.groupby(["window_id", "feeder_id", "block"]).agg(
        pred_blk_max=("pred_b", "max"),
        pred_blk_mean=("pred_b", "mean"),
    ).reset_index()
    val_fa_bp = val_fa.merge(bp, on=["window_id", "feeder_id", "block"], how="left")
    val_fa_bp["pred_load_ratio"] = val_fa_bp["pred_blk_max"] / val_fa_bp["capacity_mw"]
    print(f"\nUnivariate ROC-AUC of Task B pred_blk_max / capacity_mw for Task A trip: "
          f"{roc_auc_score(val_fa_bp['trip'], val_fa_bp['pred_load_ratio']):.4f}")
    print("Mean pred_blk_max / capacity_mw by outcome:")
    print(val_fa_bp.groupby("outcome")["pred_load_ratio"].agg(["count", "mean", "median"]).round(3).to_string())

    # --- TASK C ---
    print("\n" + "=" * 90)
    print("DIAGNOSTIC 3: TASK C COST & OVERLOAD BREAKDOWN (z=0.50)")
    print("=" * 90)
    with open(MODELS_DIR / "baseline_config.json", "r") as f:
        cfg = json.load(f)
    gt_replay_df = val_bundle["task_b_rows"][["row_id", "window_id", "feeder_id", "hour", "real_demand_for_replay"]].rename(
        columns={"real_demand_for_replay": "demand_mw"}
    )
    pred_b_df = val_fb[["row_id", "window_id", "feeder_id", "hour", "pred_b"]].rename(columns={"pred_b": "demand_mw"})
    sched = optimize_task_c_schedule(
        task_b_preds=pred_b_df,
        supply_df=val_bundle["station_supply"],
        feeders_df=clean_train["feeders"],
        residual_std_by_feeder=cfg["residual_std_by_feeder"],
        global_residual_std=cfg["global_residual_std"],
        safety_z=0.50,
    )
    agg, wdf = evaluate_task_c_multi_window(gt_replay_df, sched, val_bundle["station_supply"], clean_train["feeders"])
    print("Total Cost Breakdown (15 validation windows, z=0.50):")
    for k in ["total_cost", "shed_cost", "overload_cost", "daily_penalty", "consec_penalty", "critical_penalty", "overload_station_hours", "total_shed_hours"]:
        pct = f" ({100*agg[k]/agg['total_cost']:.1f}%)" if k in ["shed_cost", "overload_cost", "daily_penalty", "consec_penalty", "critical_penalty"] else ""
        print(f"  {k:24s}: {agg[k]:10.2f}{pct}")
    print("\nPer-window Task C cost summary:")
    print(wdf[["window_id", "total_cost", "shed_cost", "overload_cost", "daily_penalty", "consec_penalty", "overload_station_hours", "total_shed_hours"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
