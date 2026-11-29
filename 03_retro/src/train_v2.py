"""
Technoverse 5.0 "FEEDER-24" — Upgraded Validation-Driven Training Pipeline (v2 / sub2).

Steps:
  1. Clean train/ + build 15 mirrored Mar-Jun 2026 validation windows + verify
     exact feature parity (max abs diff < 1e-12) for BOTH Task A and Task B.
  2. Task B Diverse Ensemble (LGBM L2, LGBM Huber, XGBoost L2, Residual-Target LGBM,
     Residual-Target XGBoost, Log-Ratio LGBM):
     - Optimize non-negative blend weights via 5-fold CV over the 15 val windows.
     - Compute empirical Bayes shrunk `(feeder, hour)` residual_std and `(station, hour)`
       sum-error std strictly on validation residuals.
  3. Generate 5-fold chronological-block OOF Task B predictions on train so Task A
     receives 100% leak-free stacked Task B demand/stress features.
  4. Task A Diverse Ensemble (Tuned LGBM, Depth-5 LGBM, XGBoost, Regularized LogReg):
     - Log ablation WITH vs WITHOUT Task B stacked features.
     - Blend with CV-verified non-negative weights, test Platt/Isotonic calibration
       via 5-fold CV on validation windows (keep only if log-loss & AUC improve),
       and pick `best_threshold` via 5-fold CV F1 sweep across validation windows.
  5. Task C MILP Buffer Sweep on exact `replay_task_c.py` validation replay:
     - Sweep `station_quad_corr` (z_quad, z_corr) and `empirical_st_hr` (z_st) vs
       legacy `per_feeder` and `shed-nothing`, picking minimum real replay cost.
  6. Refit final production ensembles on FULL clean train (2025-03-08 .. 2026-06-30)
     and save `models/v2_bundle.joblib` + `models/metadata.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cleaning import load_and_clean_train
from features import (
    TASK_A_BASE_FEATURES,
    TASK_A_FEATURES,
    TASK_B_FEATURES,
    attach_task_b_stack_to_task_a,
    build_features_for_train_dates,
    build_features_from_windows,
)
from optimize_c import optimize_task_c_schedule
from replay_task_c import evaluate_task_c_multi_window
from validation import VAL_TARGET_DATES, VAL_TRAIN_CUTOFF_DATE, build_validation_windows


def _optimize_convex_weights_rmse(preds_list: List[np.ndarray], y_true: np.ndarray) -> np.ndarray:
    k = len(preds_list)
    P = np.column_stack(preds_list)

    def loss(w):
        pred = P @ w
        return float(np.sqrt(np.mean((y_true - pred) ** 2)))

    w0 = np.ones(k) / k
    bounds = [(0.0, 1.0)] * k
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(loss, w0, method="SLSQP", bounds=bounds, constraints=cons)
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def _optimize_convex_weights_logloss(preds_list: List[np.ndarray], y_true: np.ndarray) -> np.ndarray:
    k = len(preds_list)
    P = np.column_stack(preds_list)

    def loss(w):
        p = np.clip(P @ w, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_true, p))

    w0 = np.ones(k) / k
    bounds = [(0.0, 1.0)] * k
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(loss, w0, method="SLSQP", bounds=bounds, constraints=cons)
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def _cv_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray, window_ids: np.ndarray, n_folds: int = 5) -> Tuple[float, float, float]:
    """
    Out-of-fold CV F1 threshold selection across the 15 validation windows (5 folds of 3 windows).
    Returns (mean_optimal_threshold, honest_oof_f1, in_sample_f1_at_mean_th).
    """
    unique_w = np.sort(np.unique(window_ids))
    folds = np.array_split(unique_w, n_folds)
    oof_preds = np.zeros_like(y_true)
    ths = []
    grid = np.linspace(0.06, 0.70, 129)

    for hold_w in folds:
        val_m = np.isin(window_ids, hold_w)
        tr_m = ~val_m
        best_th, best_s = 0.20, -1.0
        for th in grid:
            s = f1_score(y_true[tr_m], (y_prob[tr_m] >= th).astype(int), zero_division=0)
            if s > best_s:
                best_s = s
                best_th = float(th)
        ths.append(best_th)
        oof_preds[val_m] = (y_prob[val_m] >= best_th).astype(int)

    mean_th = float(np.mean(ths))
    oof_f1 = float(f1_score(y_true, oof_preds, zero_division=0))
    f1_at_mean = float(f1_score(y_true, (y_prob >= mean_th).astype(int), zero_division=0))
    return mean_th, oof_f1, f1_at_mean


def _make_logreg_pipeline(feat_cols: List[str]) -> Pipeline:
    cat_cols = [c for c in ["station_idx", "category_idx", "block", "last_trip_cause_idx"] if c in feat_cols]
    num_cols = [c for c in feat_cols if c not in cat_cols]
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ]
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.05, max_iter=1000, random_state=42))])


def _train_task_b_models(
    tr_fb: pd.DataFrame,
    va_fb_valid: pd.DataFrame | None = None,
    va_fb_all: pd.DataFrame | None = None,
    fixed_iters: Dict[str, int] | None = None,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray], Dict[str, int]]:
    """
    Train diverse Task B regression models:
      - lgb_l2: Direct LGBMRegressor (L2)
      - lgb_huber: Direct LGBMRegressor (Huber)
      - xgb_l2: Direct XGBRegressor (hist)
      - lgb_resid: Residual-target LGBMRegressor predicting (demand - load_anchor)
      - xgb_resid: Residual-target XGBRegressor predicting (demand - load_anchor)
      - lgb_logratio: Multiplicative log-ratio LGBMRegressor predicting log((d+0.05)/(anchor+0.05))
    """
    cat_cols = ["feeder_idx", "station_idx", "category_idx"]
    X_tr = tr_fb[TASK_B_FEATURES]
    y_tr = tr_fb["demand_mw_clean"].values
    anc_tr = tr_fb["load_anchor"].values
    y_tr_res = y_tr - anc_tr
    y_tr_lr = np.log((np.clip(y_tr, 0.0, None) + 0.05) / (np.clip(anc_tr, 0.0, None) + 0.05))

    use_val = va_fb_valid is not None
    if use_val:
        X_va = va_fb_valid[TASK_B_FEATURES]
        y_va = va_fb_valid["demand_mw_clean"].values
        anc_va = va_fb_valid["load_anchor"].values
        y_va_res = y_va - anc_va
        y_va_lr = np.log((np.clip(y_va, 0.0, None) + 0.05) / (np.clip(anc_va, 0.0, None) + 0.05))

    X_pred_all = va_fb_all[TASK_B_FEATURES] if va_fb_all is not None else None
    anc_pred_all = va_fb_all["load_anchor"].values if va_fb_all is not None else None

    models: Dict[str, object] = {}
    preds_all: Dict[str, np.ndarray] = {}
    best_iters: Dict[str, int] = {}

    def get_n(name: str, default: int = 2000) -> int:
        return int(fixed_iters[name]) if (fixed_iters is not None and name in fixed_iters) else default

    # 1. lgb_l2
    m1 = lgb.LGBMRegressor(
        objective="regression", metric="rmse", learning_rate=0.03, num_leaves=95,
        min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=0.5, reg_lambda=2.0, n_estimators=get_n("lgb_l2"), random_state=42, n_jobs=-1, verbose=-1,
    )
    if use_val:
        m1.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], categorical_feature=cat_cols, callbacks=[lgb.early_stopping(80, verbose=False)])
        best_iters["lgb_l2"] = int(m1.best_iteration_ or get_n("lgb_l2"))
    else:
        m1.fit(X_tr, y_tr, categorical_feature=cat_cols)
        best_iters["lgb_l2"] = get_n("lgb_l2")
    models["lgb_l2"] = m1
    if X_pred_all is not None:
        preds_all["lgb_l2"] = np.clip(m1.predict(X_pred_all), 0.0, None)

    # 2. lgb_huber
    m2 = lgb.LGBMRegressor(
        objective="huber", alpha=0.8, metric="rmse", learning_rate=0.03, num_leaves=95,
        min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=0.5, reg_lambda=2.0, n_estimators=get_n("lgb_huber"), random_state=102, n_jobs=-1, verbose=-1,
    )
    if use_val:
        m2.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], categorical_feature=cat_cols, callbacks=[lgb.early_stopping(80, verbose=False)])
        best_iters["lgb_huber"] = int(m2.best_iteration_ or get_n("lgb_huber"))
    else:
        m2.fit(X_tr, y_tr, categorical_feature=cat_cols)
        best_iters["lgb_huber"] = get_n("lgb_huber")
    models["lgb_huber"] = m2
    if X_pred_all is not None:
        preds_all["lgb_huber"] = np.clip(m2.predict(X_pred_all), 0.0, None)

    # 3. xgb_l2
    m3 = xgb.XGBRegressor(
        objective="reg:squarederror", eval_metric="rmse", tree_method="hist", device="cpu",
        learning_rate=0.03, max_depth=7, min_child_weight=25, subsample=0.8, colsample_bytree=0.75,
        reg_alpha=0.5, reg_lambda=3.0, n_estimators=get_n("xgb_l2"), random_state=42, n_jobs=-1,
        early_stopping_rounds=80 if use_val else None,
    )
    if use_val:
        m3.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        best_iters["xgb_l2"] = int(m3.best_iteration + 1)
    else:
        m3.fit(X_tr, y_tr, verbose=False)
        best_iters["xgb_l2"] = get_n("xgb_l2")
    models["xgb_l2"] = m3
    if X_pred_all is not None:
        preds_all["xgb_l2"] = np.clip(m3.predict(X_pred_all), 0.0, None)

    # 4. lgb_resid (predicting demand - load_anchor)
    m4 = lgb.LGBMRegressor(
        objective="regression", metric="rmse", learning_rate=0.03, num_leaves=95,
        min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=1.0, reg_lambda=3.0, n_estimators=get_n("lgb_resid"), random_state=202, n_jobs=-1, verbose=-1,
    )
    if use_val:
        m4.fit(X_tr, y_tr_res, eval_set=[(X_va, y_va_res)], categorical_feature=cat_cols, callbacks=[lgb.early_stopping(80, verbose=False)])
        best_iters["lgb_resid"] = int(m4.best_iteration_ or get_n("lgb_resid"))
    else:
        m4.fit(X_tr, y_tr_res, categorical_feature=cat_cols)
        best_iters["lgb_resid"] = get_n("lgb_resid")
    models["lgb_resid"] = m4
    if X_pred_all is not None:
        preds_all["lgb_resid"] = np.clip(anc_pred_all + m4.predict(X_pred_all), 0.0, None)

    # 5. xgb_resid (predicting demand - load_anchor)
    m5 = xgb.XGBRegressor(
        objective="reg:squarederror", eval_metric="rmse", tree_method="hist", device="cpu",
        learning_rate=0.03, max_depth=7, min_child_weight=25, subsample=0.8, colsample_bytree=0.75,
        reg_alpha=1.0, reg_lambda=4.0, n_estimators=get_n("xgb_resid"), random_state=202, n_jobs=-1,
        early_stopping_rounds=80 if use_val else None,
    )
    if use_val:
        m5.fit(X_tr, y_tr_res, eval_set=[(X_va, y_va_res)], verbose=False)
        best_iters["xgb_resid"] = int(m5.best_iteration + 1)
    else:
        m5.fit(X_tr, y_tr_res, verbose=False)
        best_iters["xgb_resid"] = get_n("xgb_resid")
    models["xgb_resid"] = m5
    if X_pred_all is not None:
        preds_all["xgb_resid"] = np.clip(anc_pred_all + m5.predict(X_pred_all), 0.0, None)

    # 6. lgb_logratio (multiplicative anchor scaling!)
    m6 = lgb.LGBMRegressor(
        objective="regression", metric="rmse", learning_rate=0.03, num_leaves=95,
        min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=1.0, reg_lambda=3.0, n_estimators=get_n("lgb_logratio"), random_state=303, n_jobs=-1, verbose=-1,
    )
    if use_val:
        m6.fit(X_tr, y_tr_lr, eval_set=[(X_va, y_va_lr)], categorical_feature=cat_cols, callbacks=[lgb.early_stopping(80, verbose=False)])
        best_iters["lgb_logratio"] = int(m6.best_iteration_ or get_n("lgb_logratio"))
    else:
        m6.fit(X_tr, y_tr_lr, categorical_feature=cat_cols)
        best_iters["lgb_logratio"] = get_n("lgb_logratio")
    models["lgb_logratio"] = m6
    if X_pred_all is not None:
        lr_pred = np.clip(m6.predict(X_pred_all), -3.0, 2.5)
        preds_all["lgb_logratio"] = np.clip((np.clip(anc_pred_all, 0.0, None) + 0.05) * np.exp(lr_pred) - 0.05, 0.0, None)

    return models, preds_all, best_iters


def _generate_oof_task_b_for_stacking(fb_all: pd.DataFrame, n_blocks: int = 5) -> np.ndarray:
    """
    Generate leak-free 5-fold chronological-block OOF Task B predictions across all
    hours of `fb_all` (trained only on `is_valid_task_b_target == True` rows in
    each fold) for stacking into Task A.
    """
    cat_cols = ["feeder_idx", "station_idx", "category_idx"]
    unique_dates = np.sort(fb_all["date"].unique())
    date_blocks = np.array_split(unique_dates, n_blocks)
    oof_pred = np.zeros(len(fb_all), dtype=float)

    for blk_dates in date_blocks:
        va_m = fb_all["date"].isin(blk_dates).values
        tr_m = (~va_m) & fb_all["is_valid_task_b_target"].values

        X_tr = fb_all.loc[tr_m, TASK_B_FEATURES]
        y_tr = fb_all.loc[tr_m, "demand_mw_clean"].values
        anc_tr = fb_all.loc[tr_m, "load_anchor"].values

        X_va = fb_all.loc[va_m, TASK_B_FEATURES]
        anc_va = fb_all.loc[va_m, "load_anchor"].values

        # Fast 50/50 blend of direct LGBM + residual-target LGBM
        m_dir = lgb.LGBMRegressor(
            objective="regression", learning_rate=0.04, num_leaves=63, min_child_samples=35,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=2.0,
            n_estimators=450, random_state=42, n_jobs=-1, verbose=-1,
        )
        m_dir.fit(X_tr, y_tr, categorical_feature=cat_cols)
        p_dir = np.clip(m_dir.predict(X_va), 0.0, None)

        m_res = lgb.LGBMRegressor(
            objective="regression", learning_rate=0.04, num_leaves=63, min_child_samples=35,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=3.0,
            n_estimators=450, random_state=142, n_jobs=-1, verbose=-1,
        )
        m_res.fit(X_tr, y_tr - anc_tr, categorical_feature=cat_cols)
        p_res = np.clip(anc_va + m_res.predict(X_va), 0.0, None)

        oof_pred[va_m] = 0.5 * p_dir + 0.5 * p_res

    return oof_pred


def _train_task_a_models(
    tr_fa: pd.DataFrame,
    feat_cols: List[str],
    va_fa: pd.DataFrame | None = None,
    fixed_iters: Dict[str, int] | None = None,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray], Dict[str, int]]:
    """Train diverse Task A classifiers: lgb_a, lgb_a_d5, xgb_a, logreg_a."""
    cat_cols = ["feeder_idx", "station_idx", "category_idx"]
    X_tr = tr_fa[feat_cols]
    y_tr = tr_fa["trip"].values
    use_val = va_fa is not None
    X_va = va_fa[feat_cols] if use_val else None
    y_va = va_fa["trip"].values if use_val else None

    models: Dict[str, object] = {}
    probs: Dict[str, np.ndarray] = {}
    best_iters: Dict[str, int] = {}

    def get_n(name: str, default: int = 1500) -> int:
        return int(fixed_iters[name]) if (fixed_iters is not None and name in fixed_iters) else default

    # 1. lgb_a
    m1 = lgb.LGBMClassifier(
        objective="binary", metric="auc", learning_rate=0.025, num_leaves=31,
        min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
        reg_alpha=2.0, reg_lambda=8.0, n_estimators=get_n("lgb_a"), random_state=42, n_jobs=-1, verbose=-1,
    )
    if use_val:
        m1.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], categorical_feature=cat_cols, callbacks=[lgb.early_stopping(80, verbose=False)])
        best_iters["lgb_a"] = int(m1.best_iteration_ or get_n("lgb_a"))
    else:
        m1.fit(X_tr, y_tr, categorical_feature=cat_cols)
        best_iters["lgb_a"] = get_n("lgb_a")
    models["lgb_a"] = m1
    if use_val:
        probs["lgb_a"] = m1.predict_proba(X_va)[:, 1]

    # 2. lgb_a_d5 (shallower, heavily regularized)
    m2 = lgb.LGBMClassifier(
        objective="binary", metric="auc", learning_rate=0.025, max_depth=5, num_leaves=15,
        min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
        reg_alpha=3.0, reg_lambda=10.0, n_estimators=get_n("lgb_a_d5"), random_state=142, n_jobs=-1, verbose=-1,
    )
    if use_val:
        m2.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], categorical_feature=cat_cols, callbacks=[lgb.early_stopping(80, verbose=False)])
        best_iters["lgb_a_d5"] = int(m2.best_iteration_ or get_n("lgb_a_d5"))
    else:
        m2.fit(X_tr, y_tr, categorical_feature=cat_cols)
        best_iters["lgb_a_d5"] = get_n("lgb_a_d5")
    models["lgb_a_d5"] = m2
    if use_val:
        probs["lgb_a_d5"] = m2.predict_proba(X_va)[:, 1]

    # 3. xgb_a
    m3 = xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cpu",
        learning_rate=0.025, max_depth=4, min_child_weight=30, subsample=0.8, colsample_bytree=0.60,
        reg_alpha=2.0, reg_lambda=10.0, n_estimators=get_n("xgb_a"), random_state=42, n_jobs=-1,
        early_stopping_rounds=80 if use_val else None,
    )
    if use_val:
        m3.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        best_iters["xgb_a"] = int(m3.best_iteration + 1)
    else:
        m3.fit(X_tr, y_tr, verbose=False)
        best_iters["xgb_a"] = get_n("xgb_a")
    models["xgb_a"] = m3
    if use_val:
        probs["xgb_a"] = m3.predict_proba(X_va)[:, 1]

    # 4. logreg_a
    m4 = _make_logreg_pipeline(feat_cols)
    m4.fit(X_tr, y_tr)
    models["logreg_a"] = m4
    best_iters["logreg_a"] = 1
    if use_val:
        probs["logreg_a"] = m4.predict_proba(X_va)[:, 1]

    return models, probs, best_iters


def main() -> None:
    t0 = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Load baseline metrics for side-by-side comparison
    baseline_cfg = {}
    if (MODELS_DIR / "baseline_config.json").exists():
        with open(MODELS_DIR / "baseline_config.json", "r", encoding="utf-8") as f:
            baseline_cfg = json.load(f)

    print("=" * 96, flush=True)
    print("STEP 1: Cleaning Train Data & Building Mirrored 15-Window Validation Split")
    print("=" * 96, flush=True)
    clean_train = load_and_clean_train(DATA_DIR)
    test_supply = pd.read_csv(DATA_DIR / "test" / "station_supply.csv")
    val_bundle = build_validation_windows(clean_train, VAL_TARGET_DATES, test_supply_df=test_supply)

    all_dates = sorted(clean_train["task_a"]["date"].unique())
    strict_train_dates = [d for d in all_dates if "2025-03-08" <= d < VAL_TRAIN_CUTOFF_DATE.strftime("%Y-%m-%d")]
    extra_train_dates = [d for d in all_dates if d >= VAL_TRAIN_CUTOFF_DATE.strftime("%Y-%m-%d")]

    t_f0 = time.time()
    val_fa_base, val_fb = build_features_from_windows(val_bundle, build_a=True, build_b=True)
    tr_fa_base, tr_fb_all = build_features_for_train_dates(
        clean_train, strict_train_dates, build_a=True, build_b=True, include_all_b_hours=True
    )
    tr_fb_valid = tr_fb_all[tr_fb_all["is_valid_task_b_target"]].reset_index(drop=True)
    print(f"Feature build completed in {time.time() - t_f0:.1f}s", flush=True)
    print(f"  Strict train Task B valid: {tr_fb_valid.shape} (all hrs: {tr_fb_all.shape}) | Val Task B: {val_fb.shape}", flush=True)
    print(f"  Strict train Task A base : {tr_fa_base.shape} | Val Task A base: {val_fa_base.shape}", flush=True)

    # Strict Feature Parity Test (isolated window 0 vs continuous train for BOTH Task A & Task B!)
    chk_fa, chk_fb = build_features_for_train_dates(
        clean_train, [VAL_TARGET_DATES[0]], build_a=True, build_b=True, include_all_b_hours=True
    )
    v0_a = val_fa_base[val_fa_base["window_id"] == 0].sort_values(["feeder_id", "block"]).reset_index(drop=True)
    c0_a = chk_fa.sort_values(["feeder_id", "block"]).reset_index(drop=True)
    max_diff_a = max(
        float(np.nanmax(np.abs(v0_a[c].values - c0_a[c].values)))
        for c in TASK_A_BASE_FEATURES
        if np.isfinite(v0_a[c].values - c0_a[c].values).any()
    )
    v0_b = val_fb[val_fb["window_id"] == 0].sort_values(["feeder_id", "hour"]).reset_index(drop=True)
    c0_b = chk_fb.sort_values(["feeder_id", "hour"]).reset_index(drop=True)
    max_diff_b = max(
        float(np.nanmax(np.abs(v0_b[c].values - c0_b[c].values)))
        for c in TASK_B_FEATURES
        if np.isfinite(v0_b[c].values - c0_b[c].values).any()
    )
    print(f"  [PARITY CHECK] Task A max abs diff = {max_diff_a:.2e} | Task B max abs diff = {max_diff_b:.2e}", flush=True)
    assert max_diff_a < 1e-12 and max_diff_b < 1e-12, f"Parity check failed: A={max_diff_a}, B={max_diff_b}"

    # ------------------------------------------------------------------
    # STEP 2: TASK B DIVERSE ENSEMBLE
    # ------------------------------------------------------------------
    print("\n" + "=" * 96, flush=True)
    print("STEP 2: Training & Blending Task B Diverse Ensemble")
    print("=" * 96, flush=True)
    val_b_mask = val_fb["is_valid_task_b_target"].values
    val_fb_valid = val_fb[val_b_mask].reset_index(drop=True)
    y_va_b = val_fb_valid["demand_mw_clean"].values

    models_b_val, preds_b_all, iters_b = _train_task_b_models(tr_fb_valid, val_fb_valid, val_fb)
    b_names = list(preds_b_all.keys())
    for name in b_names:
        p_v = preds_b_all[name][val_b_mask]
        print(
            f"  [{name:13s}] iter={iters_b[name]:4d} | Val RMSE={root_mean_squared_error(y_va_b, p_v):.4f} "
            f"| MAE={mean_absolute_error(y_va_b, p_v):.4f} | R2={r2_score(y_va_b, p_v):.5f}",
            flush=True,
        )

    # Optimize non-negative blend weights & verify via 5-fold CV over validation windows!
    win_ids_b = val_fb_valid["window_id"].values
    unique_w = np.sort(np.unique(win_ids_b))
    folds_w = np.array_split(unique_w, 5)
    oof_blend_b = np.zeros_like(y_va_b)
    fold_ws_b = []
    for hold_w in folds_w:
        vm = np.isin(win_ids_b, hold_w)
        tm = ~vm
        w_f = _optimize_convex_weights_rmse([preds_b_all[n][val_b_mask][tm] for n in b_names], y_va_b[tm])
        fold_ws_b.append(w_f)
        oof_blend_b[vm] = np.column_stack([preds_b_all[n][val_b_mask][vm] for n in b_names]) @ w_f

    w_b = np.mean(fold_ws_b, axis=0)
    w_b = np.where(w_b >= 0.02, w_b, 0.0)
    w_b = w_b / w_b.sum()
    b_weights = {n: round(float(w), 4) for n, w in zip(b_names, w_b) if w > 0}

    val_pred_b_ens_all = sum(w * preds_b_all[n] for n, w in b_weights.items())
    val_pred_b_ens_valid = val_pred_b_ens_all[val_b_mask]
    val_rmse_b = float(root_mean_squared_error(y_va_b, val_pred_b_ens_valid))
    val_mae_b = float(mean_absolute_error(y_va_b, val_pred_b_ens_valid))
    val_r2_b = float(r2_score(y_va_b, val_pred_b_ens_valid))
    oof_cv_rmse_b = float(root_mean_squared_error(y_va_b, oof_blend_b))

    print(f"  --> [TASK B ENSEMBLE] weights={b_weights}", flush=True)
    print(f"  --> Val RMSE={val_rmse_b:.4f} MW (5-fold window-CV RMSE={oof_cv_rmse_b:.4f}) | MAE={val_mae_b:.4f} | R2={val_r2_b:.5f}", flush=True)

    # Compute empirical Bayes shrunk (feeder, hour) residual_std AND (station, hour) empirical sum std!
    res_df = pd.DataFrame(
        {
            "window_id": val_fb_valid["window_id"].values,
            "feeder_id": val_fb_valid["feeder_id"].values,
            "grid_station": val_fb_valid["grid_station"].values,
            "hour": val_fb_valid["hour"].values,
            "residual": y_va_b - val_pred_b_ens_valid,
        }
    )
    global_res_std = float(res_df["residual"].std(ddof=1))
    f_std_map = res_df.groupby("feeder_id")["residual"].std(ddof=1).fillna(global_res_std).to_dict()
    h_std_map = res_df.groupby("hour")["residual"].std(ddof=1).fillna(global_res_std).to_dict()

    # Shrink per-(feeder, hour) std toward multiplicative prior: f_std * (h_std / global_std)
    fh_std_map: Dict[str, float] = {}
    fh_grp = res_df.groupby(["feeder_id", "hour"])["residual"].agg(["count", "std"])
    for fid in sorted(clean_train["feeders"]["feeder_id"].unique()):
        for hr in range(24):
            prior = float(f_std_map.get(fid, global_res_std)) * (float(h_std_map.get(hr, global_res_std)) / max(global_res_std, 1e-4))
            if (fid, hr) in fh_grp.index and pd.notna(fh_grp.loc[(fid, hr), "std"]):
                n_obs = float(fh_grp.loc[(fid, hr), "count"])
                emp = float(fh_grp.loc[(fid, hr), "std"])
                alpha = n_obs / (n_obs + 8.0)
                val_std = alpha * emp + (1.0 - alpha) * prior
            else:
                val_std = prior
            fh_std_map[f"{fid}_{hr}"] = round(float(val_std), 5)

    # Empirical (station, hour) sum error std (using full val_fb with real_demand_for_replay!)
    st_eval = val_fb[["window_id", "feeder_id", "grid_station", "hour"]].copy()
    st_eval["pred"] = val_pred_b_ens_all
    st_eval = st_eval.merge(
        val_bundle["task_b_rows"][["window_id", "feeder_id", "hour", "real_demand_for_replay"]],
        on=["window_id", "feeder_id", "hour"],
    )
    st_eval["err"] = st_eval["real_demand_for_replay"] - st_eval["pred"]
    st_sum = st_eval.groupby(["window_id", "grid_station", "hour"])["err"].sum().reset_index()
    st_global_std = float(st_sum["err"].std(ddof=1))
    st_by_gs = st_sum.groupby("grid_station")["err"].std(ddof=1).to_dict()
    st_by_hr = st_sum.groupby("hour")["err"].std(ddof=1).to_dict()
    st_hr_grp = st_sum.groupby(["grid_station", "hour"])["err"].agg(["count", "std"])

    station_res_std_map: Dict[str, float] = {}
    for gs in sorted(clean_train["feeders"]["grid_station"].unique()):
        for hr in range(24):
            prior = float(st_by_gs.get(gs, st_global_std)) * (float(st_by_hr.get(hr, st_global_std)) / max(st_global_std, 1e-4))
            if (gs, hr) in st_hr_grp.index and pd.notna(st_hr_grp.loc[(gs, hr), "std"]):
                n_obs = float(st_hr_grp.loc[(gs, hr), "count"])
                emp = float(st_hr_grp.loc[(gs, hr), "std"])
                alpha = n_obs / (n_obs + 10.0)
                v_st = alpha * emp + (1.0 - alpha) * prior
            else:
                v_st = prior
            station_res_std_map[f"{gs}_{hr}"] = round(float(v_st), 5)

    print(
        f"  Global feeder residual_std={global_res_std:.4f} MW | Global station-hour sum std={st_global_std:.4f} MW "
        f"(p80={st_sum['err'].quantile(0.80):.3f}, p90={st_sum['err'].quantile(0.90):.3f}, p95={st_sum['err'].quantile(0.95):.3f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 3: OOF TASK B STACKING + TASK A DIVERSE ENSEMBLE
    # ------------------------------------------------------------------
    print("\n" + "=" * 96, flush=True)
    print("STEP 3: Generating Leak-Free 5-Fold OOF Task B Stack & Training Task A Ensemble")
    print("=" * 96, flush=True)
    t_s0 = time.time()
    tr_oof_b = _generate_oof_task_b_for_stacking(tr_fb_all, n_blocks=5)
    tr_b_stack_df = tr_fb_all[["feeder_id", "date", "hour"]].copy()
    tr_b_stack_df["pred_demand_mw"] = tr_oof_b

    val_b_stack_df = val_fb[["window_id", "feeder_id", "date", "hour"]].copy()
    val_b_stack_df["pred_demand_mw"] = val_pred_b_ens_all

    tr_fa = attach_task_b_stack_to_task_a(tr_fa_base, tr_b_stack_df, clean_train["feeders"])
    val_fa = attach_task_b_stack_to_task_a(val_fa_base, val_b_stack_df, clean_train["feeders"])
    print(f"  OOF Task B stacking built in {time.time() - t_s0:.1f}s (Train OOF RMSE on valid hrs = "
          f"{root_mean_squared_error(tr_fb_all.loc[tr_fb_all['is_valid_task_b_target'], 'demand_mw_clean'], tr_oof_b[tr_fb_all['is_valid_task_b_target']]):.4f})", flush=True)

    # Quick ablation: Task A lgb_a WITHOUT vs WITH Task B stack!
    _, probs_no_stack, _ = _train_task_a_models(tr_fa_base, TASK_A_BASE_FEATURES, val_fa_base)
    auc_no_stack = float(roc_auc_score(val_fa_base["trip"].values, probs_no_stack["lgb_a"]))
    print(f"  [ABLATION] lgb_a WITHOUT Task B stack: Val ROC-AUC = {auc_no_stack:.5f}", flush=True)

    y_va_a = val_fa["trip"].values
    win_ids_a = val_fa["window_id"].values
    models_a_val, probs_a_val, iters_a = _train_task_a_models(tr_fa, TASK_A_FEATURES, val_fa)
    a_names = list(probs_a_val.keys())
    for name in a_names:
        p = probs_a_val[name]
        auc = float(roc_auc_score(y_va_a, p))
        ap = float(average_precision_score(y_va_a, p))
        ll = float(log_loss(y_va_a, np.clip(p, 1e-6, 1 - 1e-6)))
        th, oof_f1, _ = _cv_f1_threshold(y_va_a, p, win_ids_a)
        print(f"  [{name:10s}] iter={iters_a[name]:4d} | ROC-AUC={auc:.5f} | PR-AUC={ap:.5f} | LogLoss={ll:.5f} | OOF-F1={oof_f1:.4f} (@{th:.3f})", flush=True)

    # 5-fold window-CV blend weight optimization (optimizing log-loss!)
    oof_blend_a = np.zeros_like(y_va_a, dtype=float)
    fold_ws_a = []
    for hold_w in folds_w:
        vm = np.isin(win_ids_a, hold_w)
        tm = ~vm
        w_f = _optimize_convex_weights_logloss([probs_a_val[n][tm] for n in a_names], y_va_a[tm])
        fold_ws_a.append(w_f)
        oof_blend_a[vm] = np.column_stack([probs_a_val[n][vm] for n in a_names]) @ w_f

    w_a = np.mean(fold_ws_a, axis=0)
    w_a = np.where(w_a >= 0.03, w_a, 0.0)
    w_a = w_a / w_a.sum()
    a_weights = {n: round(float(w), 4) for n, w in zip(a_names, w_a) if w > 0}

    val_prob_a_ens = sum(w * probs_a_val[n] for n, w in a_weights.items())
    val_auc_a = float(roc_auc_score(y_va_a, val_prob_a_ens))
    val_ap_a = float(average_precision_score(y_va_a, val_prob_a_ens))
    val_ll_a = float(log_loss(y_va_a, np.clip(val_prob_a_ens, 1e-6, 1 - 1e-6)))
    print(f"  --> [TASK A ENSEMBLE] weights={a_weights}", flush=True)
    print(f"  --> Raw Ensemble: ROC-AUC={val_auc_a:.5f} | PR-AUC={val_ap_a:.5f} | LogLoss={val_ll_a:.5f} (5-fold CV AUC={roc_auc_score(y_va_a, oof_blend_a):.5f})", flush=True)

    # Calibration check via 5-fold CV on validation windows (Platt vs Isotonic vs None)
    platt_oof = np.zeros_like(val_prob_a_ens)
    iso_oof = np.zeros_like(val_prob_a_ens)
    for hold_w in folds_w:
        vm = np.isin(win_ids_a, hold_w)
        tm = ~vm
        # Platt on logit
        logits_tr = np.log(np.clip(val_prob_a_ens[tm], 1e-6, 1 - 1e-6) / (1 - np.clip(val_prob_a_ens[tm], 1e-6, 1 - 1e-6))).reshape(-1, 1)
        logits_va = np.log(np.clip(val_prob_a_ens[vm], 1e-6, 1 - 1e-6) / (1 - np.clip(val_prob_a_ens[vm], 1e-6, 1 - 1e-6))).reshape(-1, 1)
        lr_cal = LogisticRegression(C=10.0)
        lr_cal.fit(logits_tr, y_va_a[tm])
        platt_oof[vm] = lr_cal.predict_proba(logits_va)[:, 1]

        iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
        iso.fit(val_prob_a_ens[tm], y_va_a[tm])
        iso_oof[vm] = iso.predict(val_prob_a_ens[vm])

    ll_platt = float(log_loss(y_va_a, np.clip(platt_oof, 1e-6, 1 - 1e-6)))
    auc_platt = float(roc_auc_score(y_va_a, platt_oof))
    ll_iso = float(log_loss(y_va_a, np.clip(iso_oof, 1e-6, 1 - 1e-6)))
    auc_iso = float(roc_auc_score(y_va_a, iso_oof))
    print(f"  [CALIBRATION CV] None: LL={val_ll_a:.5f} AUC={val_auc_a:.5f} | Platt: LL={ll_platt:.5f} AUC={auc_platt:.5f} | Isotonic: LL={ll_iso:.5f} AUC={auc_iso:.5f}", flush=True)

    calibrator = None
    cal_mode = "none"
    final_val_prob_a = val_prob_a_ens
    if ll_platt < val_ll_a - 1e-4 and auc_platt >= val_auc_a - 5e-4:
        cal_mode = "platt"
        logits_all = np.log(np.clip(val_prob_a_ens, 1e-6, 1 - 1e-6) / (1 - np.clip(val_prob_a_ens, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        calibrator = LogisticRegression(C=10.0).fit(logits_all, y_va_a)
        final_val_prob_a = platt_oof
        print("  --> Keeping Platt calibration (improved OOF log-loss without hurting AUC).", flush=True)
    else:
        print("  --> Keeping uncalibrated ensemble probabilities (already well-calibrated).", flush=True)

    best_th_a, oof_f1_a, f1_at_mean_th = _cv_f1_threshold(y_va_a, final_val_prob_a, win_ids_a, n_folds=5)
    print(f"  --> [TASK A FINAL] ROC-AUC={roc_auc_score(y_va_a, final_val_prob_a):.5f} | PR-AUC={average_precision_score(y_va_a, final_val_prob_a):.5f} "
          f"| 5-fold CV OOF F1={oof_f1_a:.4f} | Val F1(@{best_th_a:.3f})={f1_at_mean_th:.4f} "
          f"(pred pos={100*(final_val_prob_a>=best_th_a).mean():.2f}%, actual={100*y_va_a.mean():.2f}%)", flush=True)

    # ------------------------------------------------------------------
    # STEP 4: TASK C MILP BUFFER SWEEP ON EXACT VALIDATION REPLAY
    # ------------------------------------------------------------------
    print("\n" + "=" * 96, flush=True)
    print("STEP 4: Task C MILP Station-Level Buffer Sweep on Exact Validation Replay (15 Windows)")
    print("=" * 96, flush=True)
    gt_replay_df = val_bundle["task_b_rows"][["row_id", "window_id", "feeder_id", "hour", "real_demand_for_replay"]].rename(
        columns={"real_demand_for_replay": "demand_mw"}
    )
    pred_b_df = val_fb[["row_id", "window_id", "feeder_id", "hour"]].copy()
    pred_b_df["demand_mw"] = val_pred_b_ens_all

    # Shed-nothing baseline on fixed finite 15-window validation replay
    shed_nothing = pred_b_df[["row_id", "window_id", "feeder_id", "hour"]].copy()
    shed_nothing["shed"] = 0
    agg_none, _ = evaluate_task_c_multi_window(gt_replay_df, shed_nothing, val_bundle["station_supply"], clean_train["feeders"])
    print(f"  [Shed-Nothing]          Total={agg_none['total_cost']:10.2f} | ovld_hrs={agg_none['overload_station_hours']}", flush=True)

    # Sub1 legacy reference (per_feeder z=0.50 using upgraded Task B)
    sched_legacy = optimize_task_c_schedule(
        task_b_preds=pred_b_df, supply_df=val_bundle["station_supply"], feeders_df=clean_train["feeders"],
        residual_std_by_feeder=f_std_map, global_residual_std=global_res_std,
        buffer_mode="per_feeder", safety_z=0.50,
    )
    agg_leg, _ = evaluate_task_c_multi_window(gt_replay_df, sched_legacy, val_bundle["station_supply"], clean_train["feeders"])
    print(
        f"  [Legacy per_feeder 0.5] Total={agg_leg['total_cost']:10.2f} "
        f"(shed={agg_leg['shed_cost']:.1f}, ovld={agg_leg['overload_cost']:.1f}, "
        f"daily={agg_leg['daily_penalty']:.0f}, consec={agg_leg['consec_penalty']:.0f}) | ovld_hrs={agg_leg['overload_station_hours']}",
        flush=True,
    )

    best_c_cfg = None
    best_c_agg = None
    best_c_cost = float("inf")

    # Sweep A: station_quad_corr (z_quad, z_corr)
    quad_grid = [
        (0.8, 0.00), (1.0, 0.00), (1.2, 0.00), (1.5, 0.00), (1.8, 0.00), (2.1, 0.00),
        (0.8, 0.10), (1.0, 0.10), (1.2, 0.10), (1.5, 0.10), (1.2, 0.20), (1.5, 0.20),
    ]
    for zq, zc in quad_grid:
        sched = optimize_task_c_schedule(
            task_b_preds=pred_b_df, supply_df=val_bundle["station_supply"], feeders_df=clean_train["feeders"],
            residual_std_by_feeder=f_std_map, residual_std_by_feeder_hour=fh_std_map,
            global_residual_std=global_res_std,
            buffer_mode="station_quad_corr", z_quad=zq, z_corr=zc, time_limit_s=0.35,
        )
        agg, _ = evaluate_task_c_multi_window(gt_replay_df, sched, val_bundle["station_supply"], clean_train["feeders"])
        print(
            f"  [quad zq={zq:3.1f} zc={zc:4.2f}]   Total={agg['total_cost']:10.2f} "
            f"(shed={agg['shed_cost']:7.1f}, ovld={agg['overload_cost']:7.1f}, "
            f"daily={agg['daily_penalty']:5.0f}, consec={agg['consec_penalty']:5.0f}) | ovld_hrs={agg['overload_station_hours']:3d} | shed_hrs={agg['total_shed_hours']}",
            flush=True,
        )
        if agg["total_cost"] < best_c_cost:
            best_c_cost = agg["total_cost"]
            best_c_agg = agg
            best_c_cfg = {"buffer_mode": "station_quad_corr", "z_quad": zq, "z_corr": zc, "z_st": 1.0, "safety_z": 0.5}

    # Sweep B: empirical_st_hr (z_st)
    for zs in [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8]:
        sched = optimize_task_c_schedule(
            task_b_preds=pred_b_df, supply_df=val_bundle["station_supply"], feeders_df=clean_train["feeders"],
            residual_std_by_feeder=f_std_map, residual_std_by_feeder_hour=fh_std_map,
            station_residual_std=station_res_std_map, global_residual_std=global_res_std,
            buffer_mode="empirical_st_hr", z_st=zs, time_limit_s=0.35,
        )
        agg, _ = evaluate_task_c_multi_window(gt_replay_df, sched, val_bundle["station_supply"], clean_train["feeders"])
        print(
            f"  [emp_st_hr zs={zs:3.1f}]      Total={agg['total_cost']:10.2f} "
            f"(shed={agg['shed_cost']:7.1f}, ovld={agg['overload_cost']:7.1f}, "
            f"daily={agg['daily_penalty']:5.0f}, consec={agg['consec_penalty']:5.0f}) | ovld_hrs={agg['overload_station_hours']:3d} | shed_hrs={agg['total_shed_hours']}",
            flush=True,
        )
        if agg["total_cost"] < best_c_cost:
            best_c_cost = agg["total_cost"]
            best_c_agg = agg
            best_c_cfg = {"buffer_mode": "empirical_st_hr", "z_quad": 1.0, "z_corr": 0.1, "z_st": zs, "safety_z": 0.5}

    print(
        f"  --> SELECTED TASK C BUFFER: {best_c_cfg} | Total Cost={best_c_agg['total_cost']:.2f} "
        f"(ovld_hrs={best_c_agg['overload_station_hours']} vs shed-nothing {agg_none['total_cost']:.2f}, "
        f"reduction={100*(1 - best_c_agg['total_cost']/agg_none['total_cost']):.1f}%)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 5: REFIT FINAL PRODUCTION ENSEMBLES ON FULL CLEAN TRAIN
    # ------------------------------------------------------------------
    print("\n" + "=" * 96, flush=True)
    print("STEP 5: Refitting Final Production Ensembles on FULL Clean Train (2025-03-08 .. 2026-06-30)")
    print("=" * 96, flush=True)
    extra_fa_base, extra_fb_all = build_features_for_train_dates(
        clean_train, extra_train_dates, build_a=True, build_b=True, include_all_b_hours=True
    )
    full_fb_all = pd.concat([tr_fb_all, extra_fb_all], ignore_index=True)
    full_fb_valid = full_fb_all[full_fb_all["is_valid_task_b_target"]].reset_index(drop=True)
    full_fa_base = pd.concat([tr_fa_base, extra_fa_base], ignore_index=True)
    print(f"  Full Train Task B valid: {full_fb_valid.shape} | Full Train Task A base: {full_fa_base.shape}", flush=True)

    # Scale iterations slightly (+12%) for full train (480 vs 358 days)
    full_iters_b = {k: max(200, int(round(v * 1.12))) for k, v in iters_b.items()}
    models_b_full, _, _ = _train_task_b_models(full_fb_valid, fixed_iters=full_iters_b)
    # Keep only active blend models to save disk size & inference time
    models_b_prod = {k: models_b_full[k] for k in b_weights.keys()}

    # Generate 5-fold blocked OOF Task B predictions on FULL 480 days for leak-free Task A refit
    full_oof_b = _generate_oof_task_b_for_stacking(full_fb_all, n_blocks=5)
    full_b_stack_df = full_fb_all[["feeder_id", "date", "hour"]].copy()
    full_b_stack_df["pred_demand_mw"] = full_oof_b
    full_fa = attach_task_b_stack_to_task_a(full_fa_base, full_b_stack_df, clean_train["feeders"])

    full_iters_a = {k: max(100, int(round(v * 1.12))) for k, v in iters_a.items()}
    models_a_full, _, _ = _train_task_a_models(full_fa, TASK_A_FEATURES, fixed_iters=full_iters_a)
    models_a_prod = {k: models_a_full[k] for k in a_weights.keys()}

    bundle = {
        "version": "v2",
        "task_b_models": models_b_prod,
        "task_b_weights": b_weights,
        "task_b_features": TASK_B_FEATURES,
        "task_a_models": models_a_prod,
        "task_a_weights": a_weights,
        "task_a_features": TASK_A_FEATURES,
        "task_a_calibrator": calibrator,
        "task_a_cal_mode": cal_mode,
        "best_threshold": round(best_th_a, 4),
        "global_residual_std": round(global_res_std, 5),
        "residual_std_by_feeder": {k: round(float(v), 5) for k, v in f_std_map.items()},
        "residual_std_by_feeder_hour": fh_std_map,
        "station_residual_std": station_res_std_map,
        "task_c_buffer": best_c_cfg,
    }
    bundle_path = MODELS_DIR / "v2_bundle.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_mb = round(bundle_path.stat().st_size / (1024 * 1024), 2)

    metadata = {
        "version": "v2",
        "bundle_file": "v2_bundle.joblib",
        "bundle_size_mb": bundle_mb,
        "train_runtime_sec": round(time.time() - t0, 1),
        "parity_check": {"task_a_max_abs_diff": max_diff_a, "task_b_max_abs_diff": max_diff_b},
        "task_b": {
            "weights": b_weights,
            "best_iters": iters_b,
            "val_rmse": round(val_rmse_b, 5),
            "val_oof_cv_rmse": round(oof_cv_rmse_b, 5),
            "val_mae": round(val_mae_b, 5),
            "val_r2": round(val_r2_b, 5),
            "global_residual_std": round(global_res_std, 5),
            "station_sum_std": round(st_global_std, 5),
        },
        "task_a": {
            "weights": a_weights,
            "best_iters": iters_a,
            "cal_mode": cal_mode,
            "ablation_lgb_no_stack_auc": round(auc_no_stack, 5),
            "val_roc_auc": round(float(roc_auc_score(y_va_a, final_val_prob_a)), 5),
            "val_pr_auc": round(float(average_precision_score(y_va_a, final_val_prob_a)), 5),
            "val_log_loss": round(float(log_loss(y_va_a, np.clip(final_val_prob_a, 1e-6, 1 - 1e-6))), 5),
            "val_oof_cv_f1": round(oof_f1_a, 5),
            "val_f1_at_best_th": round(f1_at_mean_th, 5),
            "best_threshold": round(best_th_a, 4),
        },
        "task_c": {
            "buffer_config": best_c_cfg,
            "val_shed_nothing_cost": round(agg_none["total_cost"], 2),
            "val_shed_nothing_overload_hrs": agg_none["overload_station_hours"],
            "val_legacy_per_feeder_z05_cost": round(agg_leg["total_cost"], 2),
            "val_legacy_per_feeder_z05_overload_hrs": agg_leg["overload_station_hours"],
            "val_best_replay": best_c_agg,
        },
        "baseline_sub1_metrics": baseline_cfg.get("val_metrics", {}),
        "val_target_dates": VAL_TARGET_DATES,
    }
    with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved v2_bundle.joblib ({bundle_mb:.2f} MB) & metadata.json in {time.time() - t0:.1f}s total.", flush=True)


if __name__ == "__main__":
    main()
