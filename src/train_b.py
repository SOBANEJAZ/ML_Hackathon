from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import r2_score, root_mean_squared_error

from src.clean import clean_meter_panel, load_static_tables
from src.features import (
    add_oof_shape_prior,
    build_daily_history_features,
    build_task_b_features,
    get_task_b_feature_cols,
)
from src.validation import FOLD_BOUNDS, assign_temporal_folds, get_purged_fold_masks, get_slice_masks


def _fit_lgb_reg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    w_tr: np.ndarray | None = None,
    w_va: np.ndarray | None = None,
    params: dict | None = None,
) -> lgb.LGBMRegressor:
    cfg = {
        "n_estimators": 2000,
        "learning_rate": 0.04,
        "num_leaves": 63,
        "max_bin": 127,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.72,
        "reg_alpha": 0.5,
        "reg_lambda": 2.5,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    if params:
        cfg.update(params)
    model = lgb.LGBMRegressor(**cfg)
    model.fit(
        X_tr,
        y_tr,
        sample_weight=w_tr,
        eval_set=[(X_va, y_va)],
        eval_sample_weight=[w_va] if w_va is not None else None,
        callbacks=[lgb.early_stopping(70, verbose=False)],
    )
    return model


def _optimize_weights(preds_dict: Dict[str, np.ndarray], y_true: np.ndarray) -> Dict[str, float]:
    names = list(preds_dict.keys())
    P = np.column_stack([preds_dict[k] for k in names])

    def loss(w):
        w = np.maximum(w, 0.0)
        s = w.sum()
        if s <= 0:
            return 1e9
        w = w / s
        return float(root_mean_squared_error(y_true, P @ w))

    init = np.ones(len(names)) / len(names)
    res = minimize(loss, init, bounds=[(0.0, 1.0)] * len(names), method="SLSQP")
    w = np.maximum(res.x, 0.0)
    w = w / w.sum()
    return {n: float(val) for n, val in zip(names, w)}


def train_task_b(data_dir: str, model_dir: str, mode: str = "v2") -> dict:
    t0 = time.time()
    mdir = Path(model_dir)
    mdir.mkdir(parents=True, exist_ok=True)

    feeders, calendar = load_static_tables(data_dir)
    panel, shed_df, trip_df, weather_df = clean_meter_panel(Path(data_dir) / "train", feeders, is_test=False)

    print(
        f"[Task B V2] Cleaned panel: {len(panel):,} rows | pure clean: {panel['is_pure_clean'].sum():,} | "
        f"frozen: {panel['is_frozen'].sum():,} | unlogged_partial: {panel['is_unlogged_partial'].sum():,}",
        flush=True,
    )

    target_rows = panel[["window_id", "feeder_id", "date", "hour", "load_mw", "is_pure_clean"]].copy()
    daily_hist = build_daily_history_features(panel, shed_df, trip_df, weather_df, feeders, target_rows)
    df = build_task_b_features(panel, daily_hist, weather_df, feeders, calendar, target_rows)

    df["fold"] = assign_temporal_folds(df["date"])
    valid_hist = (df["fold"] >= 0) & (df["hist_days_avail"] >= 5) & df["anchor_hr"].notna()
    clean_mask = valid_hist & (df["is_pure_clean"] == 1)

    base_feat_cols = get_task_b_feature_cols(df)
    shape_cols = ["oof_shape_ratio", "oof_shape_prior_mw", "oof_ram_prior_mw", "anchor_vs_shape_prior"]
    feat_cols = base_feat_cols + shape_cols
    print(f"[Task B V2] Features: {len(feat_cols)} (incl. 4 OOF shape priors), clean valid rows: {clean_mask.sum():,}", flush=True)

    model_specs = ["lgb_res", "lgb_ratio", "lgb_direct", "lgb_huber_res"]
    oof_all: Dict[str, np.ndarray] = {m: np.full(len(df), np.nan, dtype=np.float64) for m in model_specs}
    saved_models: Dict[str, List] = {m: [] for m in model_specs}

    anchors = np.maximum(df["anchor_hr"].to_numpy(dtype=np.float64), 0.1)
    y_raw = df["load_mw"].to_numpy(dtype=np.float64)
    folds = df["fold"].to_numpy()
    # Downweight pre-2026-02-01 F12 rows (structural -38% split when F40 was commissioned)
    f12_pre_split = ((df["feeder_id"] == "F12") & (df["date"] < pd.Timestamp("2026-02-01"))).to_numpy()
    base_weights = np.where(f12_pre_split, 0.15, 1.0).astype(np.float64)

    for val_fold in range(len(FOLD_BOUNDS)):
        tf = time.time()
        tr_base, va_base = get_purged_fold_masks(df["date"], folds, val_fold, purge_days=7)
        tr_idx = tr_base & clean_mask.to_numpy()
        va_clean_idx = va_base & clean_mask.to_numpy()
        va_all_idx = va_base & valid_hist.to_numpy()

        # Strictly fold-internal shape priors (zero leakage!)
        df_tr_s, df_va_all_s, _ = add_oof_shape_prior(df.loc[tr_idx], df.loc[va_all_idx], y_raw[tr_idx])
        va_is_clean_local = (df.loc[va_all_idx, "is_pure_clean"].to_numpy() == 1)

        X_tr = df_tr_s[feat_cols].to_numpy(dtype=np.float32)
        y_tr = y_raw[tr_idx]
        a_tr = anchors[tr_idx]
        w_tr = base_weights[tr_idx]

        X_va_all = df_va_all_s[feat_cols].to_numpy(dtype=np.float32)
        a_va_all = anchors[va_all_idx]

        X_va_c = X_va_all[va_is_clean_local]
        y_va_c = y_raw[va_all_idx][va_is_clean_local]
        a_va_c = a_va_all[va_is_clean_local]
        w_va_c = base_weights[va_all_idx][va_is_clean_local]

        # 1. LightGBM L2 Residual (y - anchor_hr)
        m_res = _fit_lgb_reg(
            X_tr, y_tr - a_tr, X_va_c, y_va_c - a_va_c,
            w_tr=w_tr, w_va=w_va_c,
            params={"random_state": 42 + val_fold, "num_leaves": 63},
        )
        oof_all["lgb_res"][va_all_idx] = np.clip(a_va_all + m_res.predict(X_va_all), 0.02, None)
        saved_models["lgb_res"].append(m_res)

        # 2. LightGBM Ratio (y / anchor_hr weighted by w * anchor_hr^2 -> exact MW RMSE!)
        m_rat = _fit_lgb_reg(
            X_tr, y_tr / a_tr, X_va_c, y_va_c / a_va_c,
            w_tr=w_tr * (a_tr ** 2), w_va=w_va_c * (a_va_c ** 2),
            params={"random_state": 142 + val_fold, "num_leaves": 48},
        )
        oof_all["lgb_ratio"][va_all_idx] = np.clip(a_va_all * m_rat.predict(X_va_all), 0.02, None)
        saved_models["lgb_ratio"].append(m_rat)

        # 3. LightGBM Direct (downweights pre-split F12!)
        m_dir = _fit_lgb_reg(
            X_tr, y_tr, X_va_c, y_va_c,
            w_tr=w_tr, w_va=w_va_c,
            params={"random_state": 242 + val_fold, "num_leaves": 95, "colsample_bytree": 0.68},
        )
        oof_all["lgb_direct"][va_all_idx] = np.clip(m_dir.predict(X_va_all), 0.02, None)
        saved_models["lgb_direct"].append(m_dir)

        # 4. LightGBM Huber Residual (robust to extreme spikes / residual noise)
        m_hub = _fit_lgb_reg(
            X_tr, y_tr - a_tr, X_va_c, y_va_c - a_va_c,
            w_tr=w_tr, w_va=w_va_c,
            params={"objective": "huber", "alpha": 0.55, "random_state": 342 + val_fold, "num_leaves": 63, "learning_rate": 0.04},
        )
        oof_all["lgb_huber_res"][va_all_idx] = np.clip(a_va_all + m_hub.predict(X_va_all), 0.02, None)
        saved_models["lgb_huber_res"].append(m_hub)

        fold_msg = " | ".join(
            f"{k}={root_mean_squared_error(y_va_c, oof_all[k][va_clean_idx]):.4f}" for k in model_specs
        )
        print(f"  Fold {val_fold} ({FOLD_BOUNDS[val_fold][0]}..{FOLD_BOUNDS[val_fold][1]}): {fold_msg} [{time.time()-tf:.1f}s]", flush=True)

    # Fit full-train shape_store on all clean rows (post-split F12 weighted cleanly via recent data)
    full_clean_mask = clean_mask.to_numpy() & (~f12_pre_split)
    _, _, full_shape_store = add_oof_shape_prior(df.loc[full_clean_mask], df.iloc[:1], y_raw[full_clean_mask])

    eval_mask = clean_mask.to_numpy()
    y_eval = y_raw[eval_mask]
    preds_eval = {k: oof_all[k][eval_mask] for k in model_specs}
    weights = _optimize_weights(preds_eval, y_eval)

    oof_ens_all = np.zeros(len(df), dtype=np.float64)
    for k, w in weights.items():
        oof_ens_all += w * oof_all[k]

    slices = get_slice_masks(df.loc[eval_mask, "date"])
    y_pred_eval = oof_ens_all[eval_mask]
    metrics = {"mode": mode, "weights": weights, "models": {}}
    for k in model_specs:
        metrics["models"][k] = {
            "rmse": float(root_mean_squared_error(y_eval, preds_eval[k])),
            "r2": float(r2_score(y_eval, preds_eval[k])),
        }
    metrics["ensemble"] = {}
    for sname, smask in slices.items():
        rmse = float(root_mean_squared_error(y_eval[smask], y_pred_eval[smask]))
        r2 = float(r2_score(y_eval[smask], y_pred_eval[smask]))
        metrics["ensemble"][sname] = {"rmse": rmse, "r2": r2, "n": int(smask.sum())}

    eval_df = df.loc[eval_mask, ["feeder_id", "date", "hour", "grid_station"]].copy()
    eval_df["y_true"] = y_eval
    eval_df["y_pred"] = y_pred_eval
    eval_df["resid"] = eval_df["y_true"] - eval_df["y_pred"]
    for fid_chk in ["F40", "F12"]:
        sub = eval_df[(eval_df["feeder_id"] == fid_chk) & (eval_df["date"] >= "2026-02-08")]
        if len(sub) > 0:
            metrics["ensemble"][f"{fid_chk}_post_split"] = {
                "rmse": float(root_mean_squared_error(sub["y_true"], sub["y_pred"])),
                "bias": float(sub["resid"].mean()),
                "n": int(len(sub)),
            }

    fh_std = eval_df.groupby(["feeder_id", "hour"])["resid"].std().reset_index().rename(columns={"resid": "sigma_mw"})
    global_std = float(eval_df["resid"].std())
    fh_std["sigma_mw"] = fh_std["sigma_mw"].fillna(global_std).clip(lower=0.03)

    rhos = []
    for _, gdf in eval_df.groupby("grid_station"):
        piv = gdf.pivot_table(index=["date", "hour"], columns="feeder_id", values="resid")
        corr = piv.corr().to_numpy()
        off_diag = corr[~np.eye(corr.shape[0], dtype=bool)]
        off_diag = off_diag[np.isfinite(off_diag)]
        if len(off_diag) > 0:
            rhos.append(float(np.mean(off_diag)))
    emp_rho = float(np.clip(np.mean(rhos), 0.05, 0.85)) if rhos else 0.25
    metrics["uncertainty"] = {"global_resid_std": global_std, "empirical_station_rho": emp_rho}

    print(f"[Task B V2] Local Weights: { {k: round(v, 3) for k, v in weights.items()} }", flush=True)
    print(
        f"[Task B V2] OOF ALL RMSE={metrics['ensemble']['all']['rmse']:.5f} R2={metrics['ensemble']['all']['r2']:.5f} | "
        f"Jul-Oct={metrics['ensemble']['jul_oct_2025']['rmse']:.5f} | "
        f"PostSplit26={metrics['ensemble']['post_split_2026']['rmse']:.5f} | "
        f"emp_rho={emp_rho:.3f} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # Save full OOF table including individual local model predictions for joint Super-Ensemble blending!
    oof_out = df[["window_id", "feeder_id", "date", "hour", "load_mw", "is_pure_clean", "fold"]].copy()
    oof_out["pred_demand_mw"] = oof_ens_all
    oof_out["pred_demand_mw"] = oof_out["pred_demand_mw"].fillna(df["anchor_hr"]).fillna(df["load_mw"])
    for k in model_specs:
        oof_out[f"oof_{k}"] = oof_all[k]
    oof_out.to_pickle(mdir / "task_b_oof.pkl")

    bundle = {
        "mode": mode,
        "version": "v2",
        "feat_cols": feat_cols,
        "local_model_names": model_specs,
        "weights": weights,
        "models": saved_models,
        "shape_store": full_shape_store,
        "sigma_table": fh_std.to_dict(orient="records"),
        "global_std": global_std,
        "empirical_rho": emp_rho,
    }
    joblib.dump(bundle, mdir / "task_b_bundle.joblib", compress=3)
    with open(mdir / "task_b_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/home/soban/Projects/hackathon/Start/data")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--mode", default="v2")
    args = parser.parse_args()
    train_task_b(args.data_dir, args.model_dir, args.mode)
