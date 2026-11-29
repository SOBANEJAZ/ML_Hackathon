"""
Technoverse 5.0 "FEEDER-24" — Baseline Training & Mirrored Validation Pipeline.

1. Cleans train/ deterministically via cleaning.py.
2. Builds 15 mirrored validation windows (March-June 2026) via validation.py.
3. Verifies bit-for-bit feature parity between continuous train and isolated windows.
4. Trains leak-free LightGBM baselines on strict temporal train (< 2026-03-01):
   - Task B (LGBMRegressor): evaluates val RMSE, MAE, R2, and computes per-feeder
     & global residual_std.
   - Task A (LGBMClassifier): evaluates val ROC-AUC, PR-AUC, and sweeps threshold
     strictly on validation OOF probabilities to pick best_threshold (max F1).
   - Task C (Exact HiGHS MILP): evaluates simulated Task C replay cost vs
     shed-nothing baseline across safety_z values.
5. Refits final LightGBM models on full clean train (2025-03-08 .. 2026-06-30)
   using validation-tuned iteration counts, and saves models + config to models/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cleaning import load_and_clean_train
from features import (
    TASK_A_FEATURES,
    TASK_B_FEATURES,
    build_features_for_train_dates,
    build_features_from_windows,
)
from optimize_c import optimize_task_c_schedule
from replay_task_c import evaluate_task_c_multi_window
from validation import VAL_TARGET_DATES, VAL_TRAIN_CUTOFF_DATE, build_validation_windows


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.05, 0.85, 161):
        preds = (y_prob >= th).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_th = float(th)
    return best_th, best_f1


def main() -> None:
    t0 = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print("STEP 1: Loading & Cleaning Train Data")
    print("=" * 90)
    clean_train = load_and_clean_train(DATA_DIR)
    m = clean_train["meter"]
    ta = clean_train["task_a"]
    print(f"Cleaned train meter rows : {len(m):,} | missing: {int(m['is_missing'].sum()):,} | stuck: {int(m['is_stuck'].sum()):,} | kW fixed: {int(m['was_kw_flipped'].sum()):,}")
    print(f"Valid Task B target rows : {int(m['is_valid_task_b_target'].sum()):,} ({100*m['is_valid_task_b_target'].mean():.2f}%)")
    print(f"Cleaned Task A rows      : {len(ta):,} | non-null leak-free complaints_24h: {int(ta['complaints_24h'].notna().sum()):,}")

    # Load test station_supply solely to calibrate realistic Task C validation supply stress
    test_supply = pd.read_csv(DATA_DIR / "test" / "station_supply.csv")

    print("\n" + "=" * 90)
    print("STEP 2: Building Mirrored 15-Window Validation Split (Mar-Jun 2026)")
    print("=" * 90)
    val_bundle = build_validation_windows(clean_train, VAL_TARGET_DATES, test_supply_df=test_supply)
    print(f"Validation target dates ({len(VAL_TARGET_DATES)}): {VAL_TARGET_DATES[0]} .. {VAL_TARGET_DATES[-1]}")
    print(f"Validation Task A rows : {len(val_bundle['task_a_rows']):,} (positives={int(val_bundle['task_a_rows']['trip'].sum())}, rate={100*val_bundle['task_a_rows']['trip'].mean():.2f}%)")
    print(f"Validation Task B rows : {len(val_bundle['task_b_rows']):,} (valid clean targets={int(val_bundle['task_b_rows']['is_valid_task_b_target'].sum()):,})")

    # Build strict temporal train dates (< 2026-03-01, starting 2025-03-08 so full 7d history exists)
    all_dates = sorted(ta["date"].unique())
    strict_train_dates = [d for d in all_dates if "2025-03-08" <= d < VAL_TRAIN_CUTOFF_DATE.strftime("%Y-%m-%d")]
    full_train_dates = [d for d in all_dates if d >= "2025-03-08"]
    print(f"Strict temporal train dates: {strict_train_dates[0]} .. {strict_train_dates[-1]} ({len(strict_train_dates)} days)")

    print("\n" + "=" * 90)
    print("STEP 3: Building Features (Train & Mirrored Validation Windows)")
    print("=" * 90)
    t_f0 = time.time()
    val_fa, val_fb = build_features_from_windows(val_bundle, build_a=True, build_b=True)
    tr_fa, tr_fb = build_features_for_train_dates(clean_train, strict_train_dates, build_a=True, build_b=True)
    print(f"Feature build finished in {time.time() - t_f0:.1f}s")
    print(f"  Train Task A shape: {tr_fa.shape} | Val Task A shape: {val_fa.shape}")
    print(f"  Train Task B shape: {tr_fb.shape} | Val Task B shape: {val_fb.shape}")

    # Parity check: compare window 0 features built from isolated val_bundle vs continuous train!
    chk_fa, chk_fb = build_features_for_train_dates(clean_train, [VAL_TARGET_DATES[0]], build_a=True, build_b=True)
    v0_a = val_fa[val_fa["window_id"] == 0].sort_values(["feeder_id", "block"]).reset_index(drop=True)
    c0_a = chk_fa.sort_values(["feeder_id", "block"]).reset_index(drop=True)
    max_diff_a = max(
        float(np.nanmax(np.abs(v0_a[col].values - c0_a[col].values)))
        for col in TASK_A_FEATURES
        if np.isfinite(v0_a[col].values - c0_a[col].values).any()
    )
    print(f"  [PARITY CHECK] Max abs diff (isolated val window 0 vs continuous train Task A): {max_diff_a:.2e}")
    assert max_diff_a < 1e-6, f"Feature parity violation: {max_diff_a}"

    # ------------------------------------------------------------------
    # STEP 4A: Train & Evaluate Task B (Demand Forecast)
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("STEP 4: Training Baseline Models (Task B Demand & Task A Trip Risk)")
    print("=" * 90)
    cat_cols_b = ["feeder_idx", "station_idx", "category_idx"]

    X_tr_b = tr_fb[TASK_B_FEATURES]
    y_tr_b = tr_fb["demand_mw_clean"].values

    val_b_valid_mask = val_fb["is_valid_task_b_target"].values
    X_va_b_valid = val_fb.loc[val_b_valid_mask, TASK_B_FEATURES]
    y_va_b_valid = val_fb.loc[val_b_valid_mask, "demand_mw_clean"].values

    params_b = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "n_estimators": 1500,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    model_b_val = lgb.LGBMRegressor(**params_b)
    model_b_val.fit(
        X_tr_b,
        y_tr_b,
        eval_set=[(X_va_b_valid, y_va_b_valid)],
        categorical_feature=cat_cols_b,
        callbacks=[lgb.early_stopping(75, verbose=False)],
    )
    best_iter_b = int(model_b_val.best_iteration_ or params_b["n_estimators"])

    val_pred_b_all = np.clip(model_b_val.predict(val_fb[TASK_B_FEATURES]), 0.0, None)
    val_pred_b_valid = val_pred_b_all[val_b_valid_mask]

    val_rmse_b = float(root_mean_squared_error(y_va_b_valid, val_pred_b_valid))
    val_mae_b = float(mean_absolute_error(y_va_b_valid, val_pred_b_valid))
    val_r2_b = float(r2_score(y_va_b_valid, val_pred_b_valid))

    # Compute validation residual std (global & per-feeder) strictly from validation residuals!
    res_df = pd.DataFrame(
        {
            "feeder_id": val_fb.loc[val_b_valid_mask, "feeder_id"].values,
            "residual": y_va_b_valid - val_pred_b_valid,
        }
    )
    global_res_std = float(res_df["residual"].std(ddof=1))
    per_feeder_res_std = res_df.groupby("feeder_id")["residual"].std(ddof=1).fillna(global_res_std).to_dict()
    per_feeder_res_std = {k: round(float(v), 5) for k, v in per_feeder_res_std.items()}

    print(f"[TASK B Validation] best_iter={best_iter_b} | RMSE={val_rmse_b:.4f} MW | MAE={val_mae_b:.4f} MW | R2={val_r2_b:.5f}")
    print(f"  Global residual_std = {global_res_std:.4f} MW | Per-feeder min/med/max std = "
          f"{min(per_feeder_res_std.values()):.4f} / {np.median(list(per_feeder_res_std.values())):.4f} / {max(per_feeder_res_std.values()):.4f}")

    # ------------------------------------------------------------------
    # STEP 4B: Train & Evaluate Task A (Trip Risk Classifier)
    # ------------------------------------------------------------------
    cat_cols_a = ["feeder_idx", "station_idx", "category_idx"]

    X_tr_a = tr_fa[TASK_A_FEATURES]
    y_tr_a = tr_fa["trip"].values
    X_va_a = val_fa[TASK_A_FEATURES]
    y_va_a = val_fa["trip"].values

    params_a = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_estimators": 1500,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    model_a_val = lgb.LGBMClassifier(**params_a)
    model_a_val.fit(
        X_tr_a,
        y_tr_a,
        eval_set=[(X_va_a, y_va_a)],
        categorical_feature=cat_cols_a,
        callbacks=[lgb.early_stopping(75, verbose=False)],
    )
    best_iter_a = int(model_a_val.best_iteration_ or params_a["n_estimators"])

    val_prob_a = model_a_val.predict_proba(X_va_a)[:, 1]
    val_auc_a = float(roc_auc_score(y_va_a, val_prob_a))
    val_ap_a = float(average_precision_score(y_va_a, val_prob_a))
    best_th_a, best_f1_a = find_best_f1_threshold(y_va_a, val_prob_a)
    pred_pos_rate = float((val_prob_a >= best_th_a).mean())

    print(f"[TASK A Validation] best_iter={best_iter_a} | ROC-AUC={val_auc_a:.4f} | PR-AUC={val_ap_a:.4f} | "
          f"Best F1={best_f1_a:.4f} @ threshold={best_th_a:.3f} (pred pos rate={100*pred_pos_rate:.2f}%, actual={100*y_va_a.mean():.2f}%)")

    # ------------------------------------------------------------------
    # STEP 4C: Benchmark Task C Optimizer on 15 Validation Windows
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("STEP 5: Benchmarking Task C Replay Cost on 15 Validation Windows")
    print("=" * 90)
    gt_replay_df = val_bundle["task_b_rows"][["row_id", "window_id", "feeder_id", "hour", "real_demand_for_replay"]].rename(
        columns={"real_demand_for_replay": "demand_mw"}
    )
    pred_b_df = val_fb[["row_id", "window_id", "feeder_id", "hour"]].copy()
    pred_b_df["demand_mw"] = val_pred_b_all

    # Shed-nothing baseline
    shed_nothing = pred_b_df[["row_id", "window_id", "feeder_id", "hour"]].copy()
    shed_nothing["shed"] = 0
    agg_none, _ = evaluate_task_c_multi_window(gt_replay_df, shed_nothing, val_bundle["station_supply"], clean_train["feeders"])
    print(f"  [Shed-Nothing] Total Cost = {agg_none['total_cost']:10.2f} | Overload st-hrs = {agg_none['overload_station_hours']}")

    # Evaluate MILP optimizer at safety_z = 0.0, 0.5, 1.0, 1.25 (defaulting to conservative 1.0 unless better)
    c_bench = {}
    for z in [0.0, 0.5, 1.0, 1.25]:
        sched = optimize_task_c_schedule(
            task_b_preds=pred_b_df,
            supply_df=val_bundle["station_supply"],
            feeders_df=clean_train["feeders"],
            residual_std_by_feeder=per_feeder_res_std,
            global_residual_std=global_res_std,
            safety_z=z,
        )
        agg_z, _ = evaluate_task_c_multi_window(gt_replay_df, sched, val_bundle["station_supply"], clean_train["feeders"])
        c_bench[z] = agg_z
        print(
            f"  [MILP z={z:4.2f}] Total Cost = {agg_z['total_cost']:10.2f} "
            f"(shed={agg_z['shed_cost']:.1f}, ovld={agg_z['overload_cost']:.1f}, "
            f"daily={agg_z['daily_penalty']:.0f}, consec={agg_z['consec_penalty']:.0f}, "
            f"crit={agg_z['critical_penalty']:.0f}) | ovld_hrs={agg_z['overload_station_hours']} | shed_hrs={agg_z['total_shed_hours']}"
        )

    # Pick safety_z >= 0.5 with lowest validation replay cost (keeps safety margin conservative!)
    best_z = min([0.5, 1.0, 1.25], key=lambda z: c_bench[z]["total_cost"])
    best_c_agg = c_bench[best_z]
    print(f"  -> Selected safety_z = {best_z:.2f} (val cost = {best_c_agg['total_cost']:.2f} vs shed-nothing {agg_none['total_cost']:.2f}, "
          f"reduction = {100*(1 - best_c_agg['total_cost']/agg_none['total_cost']):.1f}%)")

    # ------------------------------------------------------------------
    # STEP 6: Refit Final Production Models on FULL Clean Train
    # ------------------------------------------------------------------
    print("\n" + "=" * 90, flush=True)
    print("STEP 6: Refitting Final Production Models on FULL Clean Train (2025-03-08 .. 2026-06-30)", flush=True)
    print("=" * 90, flush=True)
    extra_dates = [d for d in full_train_dates if d >= VAL_TRAIN_CUTOFF_DATE.strftime("%Y-%m-%d")]
    extra_fa, extra_fb = build_features_for_train_dates(clean_train, extra_dates, build_a=True, build_b=True)
    full_fa = pd.concat([tr_fa, extra_fa], ignore_index=True)
    full_fb = pd.concat([tr_fb, extra_fb], ignore_index=True)
    print(f"  Full Train Task A: {full_fa.shape} | Full Train Task B: {full_fb.shape}", flush=True)

    params_b_full = dict(params_b)
    params_b_full["n_estimators"] = max(200, int(round(best_iter_b * 1.15)))
    model_b_full = lgb.LGBMRegressor(**params_b_full)
    model_b_full.fit(full_fb[TASK_B_FEATURES], full_fb["demand_mw_clean"].values, categorical_feature=cat_cols_b)

    params_a_full = dict(params_a)
    params_a_full["n_estimators"] = max(150, int(round(best_iter_a * 1.15)))
    model_a_full = lgb.LGBMClassifier(**params_a_full)
    model_a_full.fit(full_fa[TASK_A_FEATURES], full_fa["trip"].values, categorical_feature=cat_cols_a)

    # Save artifacts
    joblib.dump(model_a_full, MODELS_DIR / "task_a_lgbm.joblib")
    joblib.dump(model_b_full, MODELS_DIR / "task_b_lgbm.joblib")

    config = {
        "best_threshold": round(best_th_a, 4),
        "global_residual_std": round(global_res_std, 5),
        "residual_std_by_feeder": per_feeder_res_std,
        "safety_z": float(best_z),
        "task_a_features": TASK_A_FEATURES,
        "task_b_features": TASK_B_FEATURES,
        "val_metrics": {
            "task_a_roc_auc": round(val_auc_a, 5),
            "task_a_pr_auc": round(val_ap_a, 5),
            "task_a_best_f1": round(best_f1_a, 5),
            "task_a_best_threshold": round(best_th_a, 4),
            "task_a_best_iter": best_iter_a,
            "task_b_rmse": round(val_rmse_b, 5),
            "task_b_mae": round(val_mae_b, 5),
            "task_b_r2": round(val_r2_b, 5),
            "task_b_best_iter": best_iter_b,
            "task_c_shed_nothing_cost": round(agg_none["total_cost"], 2),
            "task_c_milp_cost": round(best_c_agg["total_cost"], 2),
            "task_c_milp_z1_cost": round(c_bench[1.0]["total_cost"], 2),
            "task_c_milp_overload_hrs": best_c_agg["overload_station_hours"],
        },
        "val_target_dates": VAL_TARGET_DATES,
    }
    with open(MODELS_DIR / "baseline_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"\nSaved models & config to {MODELS_DIR} in {time.time() - t0:.1f}s total.")


if __name__ == "__main__":
    main()
