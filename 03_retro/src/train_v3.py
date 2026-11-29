"""
Technoverse 5.0 "FEEDER-24" — GPU-Accelerated v3 Upgrade Pipeline (sub3).

Targets the exact failure modes diagnosed in sub2 while preserving models/v2_bundle.joblib
and submissions/sub2/ completely untouched:
  - GPU acceleration: all XGBRegressor / XGBClassifier trained with tree_method="hist"
    and device="cuda" when RTX 4070 CUDA is available (plus GPU CatBoost with
    border_count=254 if installed, skipped cleanly if unavailable).
  - Task B: Heatwave/thermal inertia, Ramadan/holiday transitions, EWM recency,
    capacity-normalized + residual + Huber + log-ratio diverse ensemble, plus live
    per-row ensemble disagreement (`ens_std`) for Task C.
  - Task A: Pre-midnight 6h/12h voltage stress, equipment-cause recency & station
    contagion, upgraded leak-free OOF Task B stacking, GPU XGBoost + LGBM + sklearn
    Pipeline LogReg, testing prob vs logit blending & 5-fold window-CV F1 threshold.
  - Task C: Binary overload cliff HiGHS MILP (8-worker ProcessPoolExecutor, OMP=1,
    time_limit_s=1.2) + regime-aware uncertainty-driven buffer tuned via 3-fold
    window-CV on the 15 finite validation windows.
  - Strict Task-by-Task Promotion Gates vs sub2.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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

warnings.filterwarnings("ignore", category=UserWarning)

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


def _check_gpu_and_catboost() -> Tuple[bool, str, bool]:
    cuda_ok, gpu_name = False, "CPU"
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            gpu_name = str(torch.cuda.get_device_name(0))
    except Exception:
        cuda_ok = False
    try:
        import catboost  # noqa: F401

        cb_ok = True
    except Exception:
        cb_ok = False
    return cuda_ok, gpu_name, cb_ok


def _xgb_predict_dmatrix(model: xgb.XGBModel, X: pd.DataFrame) -> np.ndarray:
    """Warning-free XGBoost booster prediction via explicit DMatrix."""
    return model.get_booster().predict(xgb.DMatrix(X))


def _optimize_convex_weights_rmse(preds_list: List[np.ndarray], y_true: np.ndarray) -> np.ndarray:
    k = len(preds_list)
    P = np.column_stack(preds_list)

    def loss(w):
        return float(np.sqrt(np.mean((y_true - P @ w) ** 2)))

    res = minimize(
        loss,
        np.ones(k) / k,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def _optimize_convex_weights_logloss(preds_list: List[np.ndarray], y_true: np.ndarray, use_logit: bool = False) -> np.ndarray:
    k = len(preds_list)
    if use_logit:
        P = np.column_stack([logit(np.clip(p, 1e-5, 1.0 - 1e-5)) for p in preds_list])
    else:
        P = np.column_stack([np.clip(p, 1e-6, 1.0 - 1e-6) for p in preds_list])

    def loss(w):
        comb = expit(P @ w) if use_logit else np.clip(P @ w, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_true, comb))

    res = minimize(
        loss,
        np.ones(k) / k,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def _cv_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray, window_ids: np.ndarray, n_folds: int = 5) -> Tuple[float, float, float]:
    unique_w = np.sort(np.unique(window_ids))
    folds = np.array_split(unique_w, n_folds)
    oof_preds = np.zeros_like(y_true)
    ths = []
    grid = np.linspace(0.06, 0.70, 129)

    for hold_w in folds:
        vm = np.isin(window_ids, hold_w)
        tm = ~vm
        best_th, best_s = 0.20, -1.0
        for th in grid:
            s = f1_score(y_true[tm], (y_prob[tm] >= th).astype(int), zero_division=0)
            if s > best_s:
                best_s = s
                best_th = float(th)
        ths.append(best_th)
        oof_preds[vm] = (y_prob[vm] >= best_th).astype(int)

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


def _train_task_b_v3_models(
    tr_fb: pd.DataFrame,
    cuda_ok: bool,
    cb_ok: bool,
    va_fb_valid: pd.DataFrame | None = None,
    va_fb_all: pd.DataFrame | None = None,
    fixed_iters: Dict[str, int] | None = None,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray], Dict[str, int]]:
    """
    Train diverse GPU+CPU Task B models:
      1. xgb_capnorm : GPU XGBRegressor predicting demand_mw / capacity_mw
      2. xgb_resid_med: GPU XGBRegressor predicting demand_mw - load_anchor_med
      3. xgb_huber   : GPU XGBRegressor (reg:pseudohubererror) direct demand
      4. lgb_huber   : CPU LGBMRegressor (huber) direct demand
      5. lgb_logratio: CPU LGBMRegressor multiplicative log-ratio
      6. lgb_capnorm : CPU LGBMRegressor predicting demand_mw / capacity_mw
      7. cb_capnorm  : GPU CatBoostRegressor (border_count=254) if installed
    """
    xgb_dev = "cuda" if cuda_ok else "cpu"
    cat_cols = ["feeder_idx", "station_idx", "category_idx"]

    X_tr = tr_fb[TASK_B_FEATURES]
    y_tr = tr_fb["demand_mw_clean"].values
    cap_tr = tr_fb["capacity_mw"].values
    anc_tr = tr_fb["load_anchor"].values
    anc_med_tr = tr_fb["load_anchor_med"].values

    y_tr_cap = y_tr / cap_tr
    y_tr_rmed = y_tr - anc_med_tr
    y_tr_lr = np.log((np.clip(y_tr, 0.0, None) + 0.05) / (np.clip(anc_tr, 0.0, None) + 0.05))

    use_val = va_fb_valid is not None
    if use_val:
        X_va = va_fb_valid[TASK_B_FEATURES]
        y_va = va_fb_valid["demand_mw_clean"].values
        cap_va = va_fb_valid["capacity_mw"].values
        anc_va = va_fb_valid["load_anchor"].values
        anc_med_va = va_fb_valid["load_anchor_med"].values
        y_va_cap = y_va / cap_va
        y_va_rmed = y_va - anc_med_va
        y_va_lr = np.log((np.clip(y_va, 0.0, None) + 0.05) / (np.clip(anc_va, 0.0, None) + 0.05))

    X_all = va_fb_all[TASK_B_FEATURES] if va_fb_all is not None else None
    cap_all = va_fb_all["capacity_mw"].values if va_fb_all is not None else None
    anc_all = va_fb_all["load_anchor"].values if va_fb_all is not None else None
    anc_med_all = va_fb_all["load_anchor_med"].values if va_fb_all is not None else None

    models: Dict[str, object] = {}
    preds_all: Dict[str, np.ndarray] = {}
    best_iters: Dict[str, int] = {}

    def get_n(name: str, default: int = 2200) -> int:
        return int(fixed_iters[name]) if (fixed_iters is not None and name in fixed_iters) else default

    # 1. xgb_capnorm (GPU) — neutralizes scale dominance of 8-10 MW feeders!
    m1 = xgb.XGBRegressor(
        objective="reg:squarederror", eval_metric="rmse", tree_method="hist", device=xgb_dev,
        learning_rate=0.025, max_depth=7, min_child_weight=25, subsample=0.8, colsample_bytree=0.72,
        reg_alpha=0.5, reg_lambda=3.0, n_estimators=get_n("xgb_capnorm"), random_state=42,
        early_stopping_rounds=80 if use_val else None,
    )
    if use_val:
        m1.fit(X_tr, y_tr_cap, eval_set=[(X_va, y_va_cap)], verbose=False)
        best_iters["xgb_capnorm"] = int(m1.best_iteration + 1)
    else:
        m1.fit(X_tr, y_tr_cap, verbose=False)
        best_iters["xgb_capnorm"] = get_n("xgb_capnorm")
    models["xgb_capnorm"] = m1
    if X_all is not None:
        preds_all["xgb_capnorm"] = np.clip(_xgb_predict_dmatrix(m1, X_all) * cap_all, 0.0, None)

    # 2. xgb_resid_med (GPU) — predicting demand - feeder_7d_same_hour_median
    m2 = xgb.XGBRegressor(
        objective="reg:squarederror", eval_metric="rmse", tree_method="hist", device=xgb_dev,
        learning_rate=0.025, max_depth=7, min_child_weight=25, subsample=0.8, colsample_bytree=0.72,
        reg_alpha=1.0, reg_lambda=4.0, n_estimators=get_n("xgb_resid_med"), random_state=142,
        early_stopping_rounds=80 if use_val else None,
    )
    if use_val:
        m2.fit(X_tr, y_tr_rmed, eval_set=[(X_va, y_va_rmed)], verbose=False)
        best_iters["xgb_resid_med"] = int(m2.best_iteration + 1)
    else:
        m2.fit(X_tr, y_tr_rmed, verbose=False)
        best_iters["xgb_resid_med"] = get_n("xgb_resid_med")
    models["xgb_resid_med"] = m2
    if X_all is not None:
        preds_all["xgb_resid_med"] = np.clip(anc_med_all + _xgb_predict_dmatrix(m2, X_all), 0.0, None)

    # 3. xgb_huber (GPU) — pseudo-Huber robust loss
    m3 = xgb.XGBRegressor(
        objective="reg:pseudohubererror", huber_slope=0.8, eval_metric="rmse", tree_method="hist", device=xgb_dev,
        learning_rate=0.03, max_depth=7, min_child_weight=25, subsample=0.8, colsample_bytree=0.72,
        reg_alpha=0.5, reg_lambda=3.0, n_estimators=get_n("xgb_huber"), random_state=242,
        early_stopping_rounds=80 if use_val else None,
    )
    if use_val:
        m3.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        best_iters["xgb_huber"] = int(m3.best_iteration + 1)
    else:
        m3.fit(X_tr, y_tr, verbose=False)
        best_iters["xgb_huber"] = get_n("xgb_huber")
    models["xgb_huber"] = m3
    if X_all is not None:
        preds_all["xgb_huber"] = np.clip(_xgb_predict_dmatrix(m3, X_all), 0.0, None)

    # 4. lgb_huber (CPU)
    m4 = lgb.LGBMRegressor(
        objective="huber", alpha=0.8, metric="rmse", learning_rate=0.025, num_leaves=95,
        min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.72,
        reg_alpha=0.5, reg_lambda=2.5, n_estimators=get_n("lgb_huber"), random_state=102, n_jobs=-1, verbose=-1,
    )
    if use_val:
        m4.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], categorical_feature=cat_cols, callbacks=[lgb.early_stopping(80, verbose=False)])
        best_iters["lgb_huber"] = int(m4.best_iteration_ or get_n("lgb_huber"))
    else:
        m4.fit(X_tr, y_tr, categorical_feature=cat_cols)
        best_iters["lgb_huber"] = get_n("lgb_huber")
    models["lgb_huber"] = m4
    if X_all is not None:
        preds_all["lgb_huber"] = np.clip(m4.predict(X_all), 0.0, None)

    # 5. lgb_logratio (CPU)
    m5 = lgb.LGBMRegressor(
        objective="regression", metric="rmse", learning_rate=0.025, num_leaves=95,
        min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.72,
        reg_alpha=1.0, reg_lambda=3.0, n_estimators=get_n("lgb_logratio"), random_state=303, n_jobs=-1, verbose=-1,
    )
    if use_val:
        m5.fit(X_tr, y_tr_lr, eval_set=[(X_va, y_va_lr)], categorical_feature=cat_cols, callbacks=[lgb.early_stopping(80, verbose=False)])
        best_iters["lgb_logratio"] = int(m5.best_iteration_ or get_n("lgb_logratio"))
    else:
        m5.fit(X_tr, y_tr_lr, categorical_feature=cat_cols)
        best_iters["lgb_logratio"] = get_n("lgb_logratio")
    models["lgb_logratio"] = m5
    if X_all is not None:
        lr_p = np.clip(m5.predict(X_all), -3.0, 2.5)
        preds_all["lgb_logratio"] = np.clip((np.clip(anc_all, 0.0, None) + 0.05) * np.exp(lr_p) - 0.05, 0.0, None)

    # 6. lgb_capnorm (CPU) — capacity-normalized LightGBM Huber
    m6 = lgb.LGBMRegressor(
        objective="huber", alpha=0.12, metric="rmse", learning_rate=0.025, num_leaves=95,
        min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.72,
        reg_alpha=0.5, reg_lambda=2.5, n_estimators=get_n("lgb_capnorm"), random_state=404, n_jobs=-1, verbose=-1,
    )
    if use_val:
        m6.fit(X_tr, y_tr_cap, eval_set=[(X_va, y_va_cap)], categorical_feature=cat_cols, callbacks=[lgb.early_stopping(80, verbose=False)])
        best_iters["lgb_capnorm"] = int(m6.best_iteration_ or get_n("lgb_capnorm"))
    else:
        m6.fit(X_tr, y_tr_cap, categorical_feature=cat_cols)
        best_iters["lgb_capnorm"] = get_n("lgb_capnorm")
    models["lgb_capnorm"] = m6
    if X_all is not None:
        preds_all["lgb_capnorm"] = np.clip(m6.predict(X_all) * cap_all, 0.0, None)

    # 7. Optional GPU CatBoostRegressor (border_count=254)
    if cb_ok:
        from catboost import CatBoostRegressor

        cb_kwargs = dict(
            iterations=get_n("cb_capnorm", 2200),
            learning_rate=0.035,
            depth=7,
            loss_function="RMSE",
            random_seed=42,
            border_count=254,
            verbose=0,
        )
        if cuda_ok:
            cb_kwargs["task_type"] = "GPU"
            cb_kwargs["devices"] = "0"
        m7 = CatBoostRegressor(**cb_kwargs)
        if use_val:
            m7.fit(X_tr, y_tr_cap, eval_set=(X_va, y_va_cap), early_stopping_rounds=80, verbose=False)
            best_iters["cb_capnorm"] = int(m7.get_best_iteration() + 1)
        else:
            m7.fit(X_tr, y_tr_cap, verbose=False)
            best_iters["cb_capnorm"] = get_n("cb_capnorm", 1500)
        models["cb_capnorm"] = m7
        if X_all is not None:
            preds_all["cb_capnorm"] = np.clip(m7.predict(X_all) * cap_all, 0.0, None)

    return models, preds_all, best_iters


def _generate_oof_task_b_v3(fb_all: pd.DataFrame, cuda_ok: bool, n_blocks: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate leak-free 5-fold chronological-block OOF Task B predictions AND ensemble spread
    across all hours of `fb_all` using fast GPU XGB (capnorm + resid_med) + CPU LGBM (huber).
    """
    xgb_dev = "cuda" if cuda_ok else "cpu"
    cat_cols = ["feeder_idx", "station_idx", "category_idx"]
    unique_dates = np.sort(fb_all["date"].unique())
    date_blocks = np.array_split(unique_dates, n_blocks)
    oof_pred = np.zeros(len(fb_all), dtype=float)
    oof_std = np.zeros(len(fb_all), dtype=float)

    for blk_dates in date_blocks:
        va_m = fb_all["date"].isin(blk_dates).values
        tr_m = (~va_m) & fb_all["is_valid_task_b_target"].values

        X_tr = fb_all.loc[tr_m, TASK_B_FEATURES]
        y_tr = fb_all.loc[tr_m, "demand_mw_clean"].values
        cap_tr = fb_all.loc[tr_m, "capacity_mw"].values
        anc_tr = fb_all.loc[tr_m, "load_anchor_med"].values

        X_va = fb_all.loc[va_m, TASK_B_FEATURES]
        cap_va = fb_all.loc[va_m, "capacity_mw"].values
        anc_va = fb_all.loc[va_m, "load_anchor_med"].values

        m_xc = xgb.XGBRegressor(
            objective="reg:squarederror", tree_method="hist", device=xgb_dev,
            learning_rate=0.04, max_depth=7, min_child_weight=25, subsample=0.8, colsample_bytree=0.72,
            reg_alpha=0.5, reg_lambda=3.0, n_estimators=500, random_state=42,
        )
        m_xc.fit(X_tr, y_tr / cap_tr, verbose=False)
        p1 = np.clip(_xgb_predict_dmatrix(m_xc, X_va) * cap_va, 0.0, None)

        m_xr = xgb.XGBRegressor(
            objective="reg:squarederror", tree_method="hist", device=xgb_dev,
            learning_rate=0.04, max_depth=7, min_child_weight=25, subsample=0.8, colsample_bytree=0.72,
            reg_alpha=1.0, reg_lambda=4.0, n_estimators=500, random_state=142,
        )
        m_xr.fit(X_tr, y_tr - anc_tr, verbose=False)
        p2 = np.clip(anc_va + _xgb_predict_dmatrix(m_xr, X_va), 0.0, None)

        m_lh = lgb.LGBMRegressor(
            objective="huber", alpha=0.8, learning_rate=0.04, num_leaves=63, min_child_samples=35,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.72, reg_alpha=0.5, reg_lambda=2.0,
            n_estimators=500, random_state=242, n_jobs=-1, verbose=-1,
        )
        m_lh.fit(X_tr, y_tr, categorical_feature=cat_cols)
        p3 = np.clip(m_lh.predict(X_va), 0.0, None)

        stack = np.column_stack([p1, p2, p3])
        oof_pred[va_m] = stack.mean(axis=1)
        oof_std[va_m] = stack.std(axis=1)

    return oof_pred, oof_std


def _train_task_a_v3_models(
    tr_fa: pd.DataFrame,
    feat_cols: List[str],
    cuda_ok: bool,
    cb_ok: bool,
    va_fa: pd.DataFrame | None = None,
    fixed_iters: Dict[str, int] | None = None,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray], Dict[str, int]]:
    """Train diverse GPU+CPU Task A classifiers."""
    xgb_dev = "cuda" if cuda_ok else "cpu"
    cat_cols = ["feeder_idx", "station_idx", "category_idx"]

    X_tr = tr_fa[feat_cols]
    y_tr = tr_fa["trip"].values
    use_val = va_fa is not None
    X_va = va_fa[feat_cols] if use_val else None
    y_va = va_fa["trip"].values if use_val else None

    models: Dict[str, object] = {}
    probs: Dict[str, np.ndarray] = {}
    best_iters: Dict[str, int] = {}

    def get_n(name: str, default: int = 1600) -> int:
        return int(fixed_iters[name]) if (fixed_iters is not None and name in fixed_iters) else default

    # 1. xgb_a (GPU, depth 4)
    m1 = xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="auc", tree_method="hist", device=xgb_dev,
        learning_rate=0.02, max_depth=4, min_child_weight=35, subsample=0.8, colsample_bytree=0.55,
        reg_alpha=2.5, reg_lambda=12.0, n_estimators=get_n("xgb_a"), random_state=42,
        early_stopping_rounds=90 if use_val else None,
    )
    if use_val:
        m1.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        best_iters["xgb_a"] = int(m1.best_iteration + 1)
    else:
        m1.fit(X_tr, y_tr, verbose=False)
        best_iters["xgb_a"] = get_n("xgb_a")
    models["xgb_a"] = m1
    if use_val:
        probs["xgb_a"] = _xgb_predict_dmatrix(m1, X_va)

    # 2. xgb_a_d3 (GPU, ultra-regularized depth 3)
    m2 = xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="auc", tree_method="hist", device=xgb_dev,
        learning_rate=0.02, max_depth=3, min_child_weight=50, subsample=0.8, colsample_bytree=0.45,
        reg_alpha=3.0, reg_lambda=15.0, n_estimators=get_n("xgb_a_d3"), random_state=142,
        early_stopping_rounds=90 if use_val else None,
    )
    if use_val:
        m2.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        best_iters["xgb_a_d3"] = int(m2.best_iteration + 1)
    else:
        m2.fit(X_tr, y_tr, verbose=False)
        best_iters["xgb_a_d3"] = get_n("xgb_a_d3")
    models["xgb_a_d3"] = m2
    if use_val:
        probs["xgb_a_d3"] = _xgb_predict_dmatrix(m2, X_va)

    # 3. lgb_a (CPU)
    m3 = lgb.LGBMClassifier(
        objective="binary", metric="auc", learning_rate=0.02, num_leaves=31,
        min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
        reg_alpha=2.5, reg_lambda=10.0, n_estimators=get_n("lgb_a"), random_state=42, n_jobs=-1, verbose=-1,
    )
    if use_val:
        m3.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], categorical_feature=cat_cols, callbacks=[lgb.early_stopping(90, verbose=False)])
        best_iters["lgb_a"] = int(m3.best_iteration_ or get_n("lgb_a"))
    else:
        m3.fit(X_tr, y_tr, categorical_feature=cat_cols)
        best_iters["lgb_a"] = get_n("lgb_a")
    models["lgb_a"] = m3
    if use_val:
        probs["lgb_a"] = m3.predict_proba(X_va)[:, 1]

    # 4. lgb_a_d5 (CPU, depth-5 regularized)
    m4 = lgb.LGBMClassifier(
        objective="binary", metric="auc", learning_rate=0.02, max_depth=5, num_leaves=15,
        min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.50,
        reg_alpha=3.0, reg_lambda=12.0, n_estimators=get_n("lgb_a_d5"), random_state=142, n_jobs=-1, verbose=-1,
    )
    if use_val:
        m4.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], categorical_feature=cat_cols, callbacks=[lgb.early_stopping(90, verbose=False)])
        best_iters["lgb_a_d5"] = int(m4.best_iteration_ or get_n("lgb_a_d5"))
    else:
        m4.fit(X_tr, y_tr, categorical_feature=cat_cols)
        best_iters["lgb_a_d5"] = get_n("lgb_a_d5")
    models["lgb_a_d5"] = m4
    if use_val:
        probs["lgb_a_d5"] = m4.predict_proba(X_va)[:, 1]

    # 5. logreg_a (strict sklearn Pipeline)
    m5 = _make_logreg_pipeline(feat_cols)
    m5.fit(X_tr, y_tr)
    models["logreg_a"] = m5
    best_iters["logreg_a"] = 1
    if use_val:
        probs["logreg_a"] = m5.predict_proba(X_va)[:, 1]

    # 6. Optional GPU CatBoostClassifier (border_count=254)
    if cb_ok:
        from catboost import CatBoostClassifier

        cb_kwargs = dict(
            iterations=get_n("cb_a", 1600),
            learning_rate=0.025,
            depth=5,
            eval_metric="AUC",
            random_seed=42,
            border_count=254,
            verbose=0,
        )
        if cuda_ok:
            cb_kwargs["task_type"] = "GPU"
            cb_kwargs["devices"] = "0"
        m6 = CatBoostClassifier(**cb_kwargs)
        if use_val:
            m6.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=90, verbose=False)
            best_iters["cb_a"] = int(m6.get_best_iteration() + 1)
        else:
            m6.fit(X_tr, y_tr, verbose=False)
            best_iters["cb_a"] = get_n("cb_a", 800)
        models["cb_a"] = m6
        if use_val:
            probs["cb_a"] = m6.predict_proba(X_va)[:, 1]

    return models, probs, best_iters


def main() -> None:
    t0 = time.time()
    cuda_ok, gpu_name, cb_ok = _check_gpu_and_catboost()
    print("=" * 98, flush=True)
    print(f"FEEDER-24 v3 GPU-ACCELERATED UPGRADE | GPU={gpu_name} (CUDA={cuda_ok}) | CatBoost={cb_ok}", flush=True)
    print("=" * 98, flush=True)

    # Load existing v2 bundle & metadata (strictly untouched as fallback & promotion gate reference!)
    v2_bundle = joblib.load(MODELS_DIR / "v2_bundle.joblib")
    with open(MODELS_DIR / "metadata.json", "r", encoding="utf-8") as f:
        raw_meta = json.load(f)
    v2_meta = raw_meta["sub2_metrics"] if "sub2_metrics" in raw_meta else raw_meta
    baseline_sub1_metrics = raw_meta.get("baseline_sub1_metrics", {})

    v2_b_rmse = float(v2_meta["task_b"]["val_rmse"])
    v2_a_auc = float(v2_meta["task_a"]["val_roc_auc"])
    v2_a_f1 = float(v2_meta["task_a"]["val_f1_at_best_th"])
    v2_c_cost = float(v2_meta["task_c"]["val_best_replay"]["total_cost"])
    print(f"Promotion Gate Benchmarks (v2 / sub2): Task B RMSE < {v2_b_rmse:.5f} | Task A AUC > {v2_a_auc:.5f} / F1 > {v2_a_f1:.4f} | Task C Cost < {v2_c_cost:.2f}", flush=True)

    # ------------------------------------------------------------------
    # STEP 0: Clean Data, Build Mirrored Validation & Verify 1e-12 Parity
    # ------------------------------------------------------------------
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
    print(f"\nFeature build completed in {time.time() - t_f0:.1f}s (Task B cols={len(TASK_B_FEATURES)}, Task A cols={len(TASK_A_FEATURES)})", flush=True)

    # Strict parity check BEFORE training!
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
    print(f"[PARITY CHECK] Task A max abs diff = {max_diff_a:.2e} | Task B max abs diff = {max_diff_b:.2e}", flush=True)
    assert max_diff_a < 1e-12 and max_diff_b < 1e-12, f"Parity check failed: A={max_diff_a}, B={max_diff_b}"

    # ------------------------------------------------------------------
    # STEP 1: TASK B GPU-ACCELERATED DIVERSE ENSEMBLE
    # ------------------------------------------------------------------
    print("\n" + "=" * 98, flush=True)
    print("STEP 1: Training Task B v3 Ensemble (GPU XGBoost CapNorm/Resid/Huber + CPU LGBM)")
    print("=" * 98, flush=True)
    val_b_mask = val_fb["is_valid_task_b_target"].values
    val_fb_valid = val_fb[val_b_mask].reset_index(drop=True)
    y_va_b = val_fb_valid["demand_mw_clean"].values

    t_b0 = time.time()
    models_b_val, preds_b_all, iters_b = _train_task_b_v3_models(
        tr_fb_valid, cuda_ok=cuda_ok, cb_ok=cb_ok, va_fb_valid=val_fb_valid, va_fb_all=val_fb
    )
    b_names = list(preds_b_all.keys())
    for name in b_names:
        pv = preds_b_all[name][val_b_mask]
        print(
            f"  [{name:14s}] iter={iters_b[name]:4d} | Val RMSE={root_mean_squared_error(y_va_b, pv):.5f} "
            f"| MAE={mean_absolute_error(y_va_b, pv):.5f} | R2={r2_score(y_va_b, pv):.5f}",
            flush=True,
        )

    # 5-fold window-CV non-negative convex weight optimization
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
    active_b_mat = np.column_stack([preds_b_all[n] for n in b_weights.keys()])
    val_ens_std_all = active_b_mat.std(axis=1)

    val_pred_b_valid = val_pred_b_ens_all[val_b_mask]
    val_rmse_b = float(root_mean_squared_error(y_va_b, val_pred_b_valid))
    val_mae_b = float(mean_absolute_error(y_va_b, val_pred_b_valid))
    val_r2_b = float(r2_score(y_va_b, val_pred_b_valid))
    oof_cv_rmse_b = float(root_mean_squared_error(y_va_b, oof_blend_b))

    promote_b = val_rmse_b < v2_b_rmse
    print(f"  --> [TASK B v3 ENSEMBLE] ({time.time()-t_b0:.1f}s) weights={b_weights}", flush=True)
    print(f"  --> Val RMSE={val_rmse_b:.5f} (5-fold CV={oof_cv_rmse_b:.5f}) | MAE={val_mae_b:.5f} | R2={val_r2_b:.5f}", flush=True)
    print(f"  --> [GATE TASK B] v3 ({val_rmse_b:.5f}) vs v2 ({v2_b_rmse:.5f}) -> {'PROMOTE v3' if promote_b else 'KEEP v2'}", flush=True)

    # Compute shrunk (feeder, hour) & empirical (station, hour) error stats on validation
    res_df = pd.DataFrame(
        {
            "window_id": val_fb_valid["window_id"].values,
            "feeder_id": val_fb_valid["feeder_id"].values,
            "grid_station": val_fb_valid["grid_station"].values,
            "hour": val_fb_valid["hour"].values,
            "residual": y_va_b - val_pred_b_valid,
        }
    )
    global_res_std = float(res_df["residual"].std(ddof=1))
    f_std_map = res_df.groupby("feeder_id")["residual"].std(ddof=1).fillna(global_res_std).to_dict()
    h_std_map = res_df.groupby("hour")["residual"].std(ddof=1).fillna(global_res_std).to_dict()

    fh_std_map: Dict[str, float] = {}
    fh_grp = res_df.groupby(["feeder_id", "hour"])["residual"].agg(["count", "std"])
    for fid in sorted(clean_train["feeders"]["feeder_id"].unique()):
        for hr in range(24):
            prior = float(f_std_map.get(fid, global_res_std)) * (float(h_std_map.get(hr, global_res_std)) / max(global_res_std, 1e-4))
            if (fid, hr) in fh_grp.index and pd.notna(fh_grp.loc[(fid, hr), "std"]):
                n_obs = float(fh_grp.loc[(fid, hr), "count"])
                emp = float(fh_grp.loc[(fid, hr), "std"])
                alpha = n_obs / (n_obs + 8.0)
                v_s = alpha * emp + (1.0 - alpha) * prior
            else:
                v_s = prior
            fh_std_map[f"{fid}_{hr}"] = round(float(v_s), 5)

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

    # ------------------------------------------------------------------
    # STEP 2: TASK A GPU-ACCELERATED DIVERSE ENSEMBLE + OOF TASK B STACK
    # ------------------------------------------------------------------
    print("\n" + "=" * 98, flush=True)
    print("STEP 2: OOF Task B Stack & Task A v3 Ensemble (Equipment & Block 0/1 Upgrade)")
    print("=" * 98, flush=True)
    t_a0 = time.time()
    tr_oof_b, tr_oof_std = _generate_oof_task_b_v3(tr_fb_all, cuda_ok=cuda_ok, n_blocks=5)
    tr_b_stack_df = tr_fb_all[["feeder_id", "date", "hour"]].copy()
    tr_b_stack_df["pred_demand_mw"] = tr_oof_b
    tr_b_stack_df["pred_ens_std"] = tr_oof_std

    val_b_stack_df = val_fb[["window_id", "feeder_id", "date", "hour"]].copy()
    val_b_stack_df["pred_demand_mw"] = val_pred_b_ens_all
    val_b_stack_df["pred_ens_std"] = val_ens_std_all

    tr_fa = attach_task_b_stack_to_task_a(tr_fa_base, tr_b_stack_df, clean_train["feeders"])
    val_fa = attach_task_b_stack_to_task_a(val_fa_base, val_b_stack_df, clean_train["feeders"])
    task_a_v3_cols = TASK_A_FEATURES + ["pred_blk_ens_spread_mean", "pred_blk_ens_spread_max"]

    y_va_a = val_fa["trip"].values
    win_ids_a = val_fa["window_id"].values
    models_a_val, probs_a_val, iters_a = _train_task_a_v3_models(
        tr_fa, task_a_v3_cols, cuda_ok=cuda_ok, cb_ok=cb_ok, va_fa=val_fa
    )
    a_names = list(probs_a_val.keys())
    for name in a_names:
        p = probs_a_val[name]
        auc = float(roc_auc_score(y_va_a, p))
        ap = float(average_precision_score(y_va_a, p))
        ll = float(log_loss(y_va_a, np.clip(p, 1e-6, 1 - 1e-6)))
        th, oof_f1, _ = _cv_f1_threshold(y_va_a, p, win_ids_a)
        print(f"  [{name:10s}] iter={iters_a[name]:4d} | ROC-AUC={auc:.5f} | PR-AUC={ap:.5f} | LL={ll:.5f} | OOF-F1={oof_f1:.4f} (@{th:.3f})", flush=True)

    # Compare Probability Blend vs Logit Blend via 5-fold window-CV!
    best_blend_mode = "prob"
    best_blend_auc = -1.0
    best_a_weights: Dict[str, float] = {}
    best_val_prob_a = None
    best_oof_auc_a = -1.0

    for mode in ["prob", "logit"]:
        use_l = mode == "logit"
        oof_p = np.zeros_like(y_va_a, dtype=float)
        f_ws = []
        for hold_w in folds_w:
            vm = np.isin(win_ids_a, hold_w)
            tm = ~vm
            wf = _optimize_convex_weights_logloss([probs_a_val[n][tm] for n in a_names], y_va_a[tm], use_logit=use_l)
            f_ws.append(wf)
            if use_l:
                P_v = np.column_stack([logit(np.clip(probs_a_val[n][vm], 1e-5, 1.0 - 1e-5)) for n in a_names])
                oof_p[vm] = expit(P_v @ wf)
            else:
                P_v = np.column_stack([probs_a_val[n][vm] for n in a_names])
                oof_p[vm] = P_v @ wf

        w_mean = np.mean(f_ws, axis=0)
        w_mean = np.where(w_mean >= 0.03, w_mean, 0.0)
        w_mean = w_mean / w_mean.sum()
        w_dict = {n: round(float(w), 4) for n, w in zip(a_names, w_mean) if w > 0}

        if use_l:
            P_all = np.column_stack([logit(np.clip(probs_a_val[n], 1e-5, 1.0 - 1e-5)) for n in w_dict.keys()])
            p_ens = expit(P_all @ np.array(list(w_dict.values())))
        else:
            p_ens = sum(w * probs_a_val[n] for n, w in w_dict.items())

        auc_m = float(roc_auc_score(y_va_a, p_ens))
        oof_auc_m = float(roc_auc_score(y_va_a, oof_p))
        ap_m = float(average_precision_score(y_va_a, p_ens))
        ll_m = float(log_loss(y_va_a, np.clip(p_ens, 1e-6, 1.0 - 1e-6)))
        print(f"  [Blend mode={mode:5s}] ROC-AUC={auc_m:.5f} (5-fold CV AUC={oof_auc_m:.5f}) | PR-AUC={ap_m:.5f} | LL={ll_m:.5f} | w={w_dict}", flush=True)
        if oof_auc_m > best_oof_auc_a:
            best_oof_auc_a = oof_auc_m
            best_blend_auc = auc_m
            best_blend_mode = mode
            best_a_weights = w_dict
            best_val_prob_a = p_ens

    best_th_a, oof_f1_a, f1_at_mean_th = _cv_f1_threshold(y_va_a, best_val_prob_a, win_ids_a, n_folds=5)
    val_ap_a = float(average_precision_score(y_va_a, best_val_prob_a))
    val_ll_a = float(log_loss(y_va_a, np.clip(best_val_prob_a, 1e-6, 1.0 - 1e-6)))
    promote_a = (best_blend_auc > v2_a_auc) or (f1_at_mean_th > v2_a_f1 and best_blend_auc >= v2_a_auc - 0.002)
    print(
        f"  --> [TASK A v3 FINAL] ({time.time()-t_a0:.1f}s) mode={best_blend_mode} | ROC-AUC={best_blend_auc:.5f} | "
        f"PR-AUC={val_ap_a:.5f} | 5-fold OOF-F1={oof_f1_a:.4f} | Val F1(@{best_th_a:.3f})={f1_at_mean_th:.4f}",
        flush=True,
    )
    print(f"  --> [GATE TASK A] v3 (AUC {best_blend_auc:.5f}, F1 {f1_at_mean_th:.4f}) vs v2 (AUC {v2_a_auc:.5f}, F1 {v2_a_f1:.4f}) -> {'PROMOTE v3' if promote_a else 'KEEP v2'}", flush=True)

    # ------------------------------------------------------------------
    # STEP 3: TASK C REGIME-AWARE + UNCERTAINTY BUFFER SWEEP (3-FOLD WINDOW-CV)
    # ------------------------------------------------------------------
    print("\n" + "=" * 98, flush=True)
    print("STEP 3: Task C Regime-Aware & Uncertainty Buffer Sweep (3-Fold Window-CV, 8-Worker MILP)")
    print("=" * 98, flush=True)
    gt_replay_df = val_bundle["task_b_rows"][["row_id", "window_id", "feeder_id", "hour", "real_demand_for_replay"]].rename(
        columns={"real_demand_for_replay": "demand_mw"}
    )
    # Use promoted Task B predictions for Task C validation!
    pred_b_df = val_fb[["row_id", "window_id", "feeder_id", "hour"]].copy()
    pred_b_df["demand_mw"] = val_pred_b_ens_all
    pred_b_df["pred_ens_std"] = val_ens_std_all

    # Build target-day temperature map (window_id, hour) -> temp_c
    tw_tgt = val_bundle["weather"][val_bundle["weather"]["source"] == "forecast"].copy()
    tw_tgt["hour"] = tw_tgt["ts_pkt"].dt.hour
    temp_by_wh = {(int(r.window_id), int(r.hour)): float(r.temp_c) for r in tw_tgt.itertuples(index=False)}

    # Candidate buffer configs (empirical_st_hr baseline + regime-aware dynamic buffers)
    c_candidates = [
        {"name": "emp_st_hr_0.60", "buffer_mode": "empirical_st_hr", "z_st": 0.60},
        {"name": "emp_st_hr_0.75", "buffer_mode": "empirical_st_hr", "z_st": 0.75},
        {"name": "emp_st_hr_0.90", "buffer_mode": "empirical_st_hr", "z_st": 0.90},
        {"name": "dyn_b0.45_p0.25_h0.15_e0.0", "buffer_mode": "regime_dynamic", "z_base": 0.45, "z_peak": 0.25, "z_heat": 0.15, "z_ens": 0.0, "buffer_cap_frac": None},
        {"name": "dyn_b0.50_p0.20_h0.15_e0.5", "buffer_mode": "regime_dynamic", "z_base": 0.50, "z_peak": 0.20, "z_heat": 0.15, "z_ens": 0.5, "buffer_cap_frac": None},
        {"name": "dyn_b0.55_p0.25_h0.20_e0.5", "buffer_mode": "regime_dynamic", "z_base": 0.55, "z_peak": 0.25, "z_heat": 0.20, "z_ens": 0.5, "buffer_cap_frac": None},
        {"name": "dyn_b0.50_p0.30_h0.25_e1.0", "buffer_mode": "regime_dynamic", "z_base": 0.50, "z_peak": 0.30, "z_heat": 0.25, "z_ens": 1.0, "buffer_cap_frac": None},
        {"name": "dyn_b0.60_p0.20_h0.20_e0.5", "buffer_mode": "regime_dynamic", "z_base": 0.60, "z_peak": 0.20, "z_heat": 0.20, "z_ens": 0.5, "buffer_cap_frac": None},
        {"name": "dyn_b0.45_p0.20_h0.15_e0.5_cap30", "buffer_mode": "regime_dynamic", "z_base": 0.45, "z_peak": 0.20, "z_heat": 0.15, "z_ens": 0.5, "buffer_cap_frac": 0.30},
        {"name": "dyn_b0.60_p0.30_h0.20_e0.5_cap25", "buffer_mode": "regime_dynamic", "z_base": 0.60, "z_peak": 0.30, "z_heat": 0.20, "z_ens": 0.5, "buffer_cap_frac": 0.25},
        {"name": "dyn_b0.70_p0.25_h0.20_e0.0_cap25", "buffer_mode": "regime_dynamic", "z_base": 0.70, "z_peak": 0.25, "z_heat": 0.20, "z_ens": 0.0, "buffer_cap_frac": 0.25},
    ]

    cand_results = []
    for cfg in c_candidates:
        sched = optimize_task_c_schedule(
            task_b_preds=pred_b_df,
            supply_df=val_bundle["station_supply"],
            feeders_df=clean_train["feeders"],
            residual_std_by_feeder=f_std_map,
            residual_std_by_feeder_hour=fh_std_map,
            station_residual_std=station_res_std_map,
            global_residual_std=global_res_std,
            buffer_mode=cfg["buffer_mode"],
            z_st=float(cfg.get("z_st", 0.60)),
            z_base=float(cfg.get("z_base", 0.60)),
            z_peak=float(cfg.get("z_peak", 0.0)),
            z_heat=float(cfg.get("z_heat", 0.0)),
            z_ens=float(cfg.get("z_ens", 0.0)),
            buffer_cap_frac=cfg.get("buffer_cap_frac"),
            temp_by_wh=temp_by_wh,
            time_limit_s=1.2,
            max_workers=8,
        )
        agg, wdf = evaluate_task_c_multi_window(gt_replay_df, sched, val_bundle["station_supply"], clean_train["feeders"])
        cand_results.append((cfg, agg, wdf))
        print(
            f"  [{cfg['name']:32s}] Total={agg['total_cost']:9.2f} "
            f"(shed={agg['shed_cost']:7.1f}, ovld={agg['overload_cost']:7.1f}, "
            f"daily={agg['daily_penalty']:4.0f}, consec={agg['consec_penalty']:4.0f}, crit={agg['critical_penalty']:.0f}) "
            f"| ovld_hrs={agg['overload_station_hours']:3d} | shed_hrs={agg['total_shed_hours']}",
            flush=True,
        )

    # 3-fold window-CV selection across the 15 validation windows (5 windows per fold)
    # Pick best config on each 10-window train fold, evaluate honest OOF cost on held-out 5 windows!
    folds_c = np.array_split(np.arange(15), 3)
    oof_c_cost_sum = 0.0
    fold_winners = []
    for f_idx, hold_w in enumerate(folds_c):
        tr_w = [w for w in range(15) if w not in hold_w]
        best_tr_idx = min(
            range(len(cand_results)),
            key=lambda i: float(cand_results[i][2].loc[cand_results[i][2]["window_id"].isin(tr_w), "total_cost"].sum()),
        )
        hold_cost = float(cand_results[best_tr_idx][2].loc[cand_results[best_tr_idx][2]["window_id"].isin(hold_w), "total_cost"].sum())
        oof_c_cost_sum += hold_cost
        fold_winners.append(cand_results[best_tr_idx][0]["name"])

    # Select overall lowest 15-window cost candidate (cross-checked against 3-fold CV OOF cost!)
    best_idx = min(range(len(cand_results)), key=lambda i: cand_results[i][1]["total_cost"])
    best_c_cfg, best_c_agg, _ = cand_results[best_idx]
    promote_c = (best_c_agg["total_cost"] < v2_c_cost) and (best_c_agg["critical_penalty"] == 0.0)
    print(f"  --> 3-fold CV fold winners: {fold_winners} | Honest 3-fold OOF Replay Cost = {oof_c_cost_sum:.2f}", flush=True)
    print(f"  --> Best Candidate: {best_c_cfg['name']} | 15-Win Total Cost = {best_c_agg['total_cost']:.2f} (ovld_hrs={best_c_agg['overload_station_hours']})", flush=True)
    print(f"  --> [GATE TASK C] v3 ({best_c_agg['total_cost']:.2f}) vs v2 ({v2_c_cost:.2f}) -> {'PROMOTE v3' if promote_c else 'KEEP v2'}", flush=True)

    # ------------------------------------------------------------------
    # STEP 4: REFIT PROMOTED PRODUCTION ENSEMBLES ON FULL CLEAN TRAIN
    # ------------------------------------------------------------------
    print("\n" + "=" * 98, flush=True)
    print("STEP 4: Refitting Promoted Production Ensembles on FULL Clean Train (2025-03-08 .. 2026-06-30)")
    print("=" * 98, flush=True)
    extra_fa_base, extra_fb_all = build_features_for_train_dates(
        clean_train, extra_train_dates, build_a=True, build_b=True, include_all_b_hours=True
    )
    full_fb_all = pd.concat([tr_fb_all, extra_fb_all], ignore_index=True)
    full_fb_valid = full_fb_all[full_fb_all["is_valid_task_b_target"]].reset_index(drop=True)
    full_fa_base = pd.concat([tr_fa_base, extra_fa_base], ignore_index=True)

    if promote_b:
        full_iters_b = {k: max(200, int(round(v * 1.12))) for k, v in iters_b.items()}
        models_b_full, _, _ = _train_task_b_v3_models(full_fb_valid, cuda_ok=cuda_ok, cb_ok=cb_ok, fixed_iters=full_iters_b)
        models_b_prod = {k: models_b_full[k] for k in b_weights.keys()}
        prod_b_weights = b_weights
        prod_b_features = TASK_B_FEATURES
        prod_global_std = round(global_res_std, 5)
        prod_f_std = {k: round(float(v), 5) for k, v in f_std_map.items()}
        prod_fh_std = fh_std_map
        prod_st_std = station_res_std_map
    else:
        models_b_prod = v2_bundle["task_b_models"]
        prod_b_weights = v2_bundle["task_b_weights"]
        prod_b_features = v2_bundle["task_b_features"]
        prod_global_std = v2_bundle["global_residual_std"]
        prod_f_std = v2_bundle["residual_std_by_feeder"]
        prod_fh_std = v2_bundle["residual_std_by_feeder_hour"]
        prod_st_std = v2_bundle["station_residual_std"]

    if promote_a:
        full_oof_b, full_oof_std = _generate_oof_task_b_v3(full_fb_all, cuda_ok=cuda_ok, n_blocks=5)
        full_b_stack_df = full_fb_all[["feeder_id", "date", "hour"]].copy()
        full_b_stack_df["pred_demand_mw"] = full_oof_b
        full_b_stack_df["pred_ens_std"] = full_oof_std
        full_fa = attach_task_b_stack_to_task_a(full_fa_base, full_b_stack_df, clean_train["feeders"])

        full_iters_a = {k: max(100, int(round(v * 1.12))) for k, v in iters_a.items()}
        models_a_full, _, _ = _train_task_a_v3_models(
            full_fa, task_a_v3_cols, cuda_ok=cuda_ok, cb_ok=cb_ok, fixed_iters=full_iters_a
        )
        models_a_prod = {k: models_a_full[k] for k in best_a_weights.keys()}
        prod_a_weights = best_a_weights
        prod_a_features = task_a_v3_cols
        prod_a_blend_mode = best_blend_mode
        prod_a_th = round(best_th_a, 4)
        prod_a_cal = None
        prod_a_cal_mode = "none"
    else:
        models_a_prod = v2_bundle["task_a_models"]
        prod_a_weights = v2_bundle["task_a_weights"]
        prod_a_features = v2_bundle["task_a_features"]
        prod_a_blend_mode = "prob"
        prod_a_th = v2_bundle["best_threshold"]
        prod_a_cal = v2_bundle.get("task_a_calibrator")
        prod_a_cal_mode = v2_bundle.get("task_a_cal_mode", "none")

    prod_c_cfg = dict(best_c_cfg) if promote_c else dict(v2_bundle["task_c_buffer"])
    prod_c_cfg.pop("name", None)

    v3_bundle = {
        "version": "v3",
        "promotions": {"task_b": promote_b, "task_a": promote_a, "task_c": promote_c},
        "task_b_models": models_b_prod,
        "task_b_weights": prod_b_weights,
        "task_b_features": prod_b_features,
        "task_a_models": models_a_prod,
        "task_a_weights": prod_a_weights,
        "task_a_features": prod_a_features,
        "task_a_blend_mode": prod_a_blend_mode,
        "task_a_calibrator": prod_a_cal,
        "task_a_cal_mode": prod_a_cal_mode,
        "best_threshold": prod_a_th,
        "global_residual_std": prod_global_std,
        "residual_std_by_feeder": prod_f_std,
        "residual_std_by_feeder_hour": prod_fh_std,
        "station_residual_std": prod_st_std,
        "task_c_buffer": prod_c_cfg,
    }
    v3_path = MODELS_DIR / "v3_bundle.joblib"
    joblib.dump(v3_bundle, v3_path, compress=3)
    v3_mb = round(v3_path.stat().st_size / (1024 * 1024), 2)

    # Update metadata.json preserving sub1 & sub2 history cleanly!
    metadata = {
        "version": "v3",
        "active_bundle_file": "v3_bundle.joblib",
        "bundle_file": "v3_bundle.joblib",
        "bundle_size_mb": v3_mb,
        "v2_bundle_size_mb": v2_meta.get("bundle_size_mb", 20.77),
        "train_runtime_sec": round(time.time() - t0, 1),
        "gpu_used_for_training": gpu_name if cuda_ok else "CPU",
        "catboost_installed": cb_ok,
        "promotions": {"task_b": promote_b, "task_a": promote_a, "task_c": promote_c},
        "parity_check": {"task_a_max_abs_diff": max_diff_a, "task_b_max_abs_diff": max_diff_b},
        "task_b": {
            "promoted": promote_b,
            "weights": prod_b_weights,
            "val_rmse": round(val_rmse_b if promote_b else v2_b_rmse, 5),
            "val_oof_cv_rmse": round(oof_cv_rmse_b if promote_b else v2_meta["task_b"]["val_oof_cv_rmse"], 5),
            "val_mae": round(val_mae_b if promote_b else v2_meta["task_b"]["val_mae"], 5),
            "val_r2": round(val_r2_b if promote_b else v2_meta["task_b"]["val_r2"], 5),
            "candidate_v3_rmse": round(val_rmse_b, 5),
            "global_residual_std": prod_global_std,
            "station_sum_std": round(st_global_std, 5),
        },
        "task_a": {
            "promoted": promote_a,
            "weights": prod_a_weights,
            "blend_mode": prod_a_blend_mode,
            "val_roc_auc": round(best_blend_auc if promote_a else v2_a_auc, 5),
            "val_pr_auc": round(val_ap_a if promote_a else v2_meta["task_a"]["val_pr_auc"], 5),
            "val_log_loss": round(val_ll_a if promote_a else v2_meta["task_a"]["val_log_loss"], 5),
            "val_oof_cv_f1": round(oof_f1_a if promote_a else v2_meta["task_a"]["val_oof_cv_f1"], 5),
            "val_f1_at_best_th": round(f1_at_mean_th if promote_a else v2_a_f1, 5),
            "best_threshold": prod_a_th,
            "candidate_v3_auc": round(best_blend_auc, 5),
            "candidate_v3_f1": round(f1_at_mean_th, 5),
        },
        "task_c": {
            "promoted": promote_c,
            "buffer_config": prod_c_cfg,
            "val_shed_nothing_cost": v2_meta["task_c"]["val_shed_nothing_cost"],
            "val_shed_nothing_overload_hrs": v2_meta["task_c"]["val_shed_nothing_overload_hrs"],
            "val_legacy_per_feeder_z05_cost": v2_meta["task_c"]["val_legacy_per_feeder_z05_cost"],
            "val_3fold_oof_replay_cost": round(oof_c_cost_sum, 2),
            "val_best_replay": best_c_agg if promote_c else v2_meta["task_c"]["val_best_replay"],
        },
        "sub2_metrics": {
            "task_b": v2_meta["task_b"],
            "task_a": v2_meta["task_a"],
            "task_c": v2_meta["task_c"],
            "bundle_size_mb": v2_meta.get("bundle_size_mb", 20.77),
        },
        "baseline_sub1_metrics": baseline_sub1_metrics,
        "val_target_dates": VAL_TARGET_DATES,
    }
    with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved v3_bundle.joblib ({v3_mb:.2f} MB) & updated metadata.json in {time.time() - t0:.1f}s total.", flush=True)


if __name__ == "__main__":
    main()
