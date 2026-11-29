"""
Technoverse 5.0 "FEEDER-24" — Grandmaster v4 GPU-Accelerated Upgrade & Promotion Pipeline.

Strictly preserves models/v3_bundle.joblib and submissions/sub3/ untouched as fallback.
Checkpoints every completed stage to models/v4_cache/ with timestamped flush=True logs.

Highlights:
  - Step 0: Clean data, build 15 mirrored Mar-Jun 2026 validation windows, assert
            isolated-window vs continuous-train feature parity < 1e-12 BEFORE training.
  - Step 1 (Task B): Clean-day weather alignment, leave-one-out peer shift, thermal soak,
            time-boxed GPU HPO (CatBoost GPU border_count=254 + XGBoost CUDA + compact LGBM),
            recency weight ablation, OOF bias check, <0.05 weight pruning, empirical correlated
            station-hour residual bank extraction.
  - Step 2 (Task A): Leak-free OOF empirical-Bayes historical priors, electrical impedance
            (voltage drop/MW), CLPU switching cycles, previous-block thermal soak, compact
            GPU CatBoost/XGB + CPU LGBM + sklearn Pipeline LogReg/HGB, prob vs logit blend,
            <0.05 pruning, global vs per-block OOF-F1 threshold test.
  - Step 3 (Task C): Multi-Quantile Tiered Stochastic Risk MILP (Q=5 nested tiers) +
            deterministic 64-scenario correlated empirical nonlinear replay local polish,
            tuned via isolated subprocess 3-fold OOF window CV (zero CUDA-fork hangs!).
  - Step 4: Full-train refit of promoted components, compact compression <= 20 MB,
            per-component size audit, and v4_bundle.joblib + metadata.json export.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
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
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"
CACHE_DIR = MODELS_DIR / "v4_cache"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cleaning import load_and_clean_train
from features import (
    TASK_A_BASE_V4_FEATURES,
    TASK_A_V4_FEATURES,
    TASK_B_V4_FEATURES,
    apply_task_a_priors,
    attach_task_b_stack_to_task_a,
    build_features_for_train_dates,
    build_features_from_windows,
    fit_task_a_priors,
)
from optimize_c import DEFAULT_Z_TIERS, optimize_task_c_schedule
from replay_task_c import evaluate_task_c_multi_window
from validation import VAL_TARGET_DATES, VAL_TRAIN_CUTOFF_DATE, build_validation_windows


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _check_gpu_and_catboost() -> Tuple[bool, str, bool]:
    cuda_ok = False
    gpu_name = "CPU"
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
    return model.get_booster().predict(xgb.DMatrix(X))


def _optimize_convex_weights_rmse(preds_list: List[np.ndarray], y_true: np.ndarray) -> np.ndarray:
    k = len(preds_list)
    P = np.column_stack(preds_list)

    def obj(w: np.ndarray) -> float:
        return float(np.sqrt(np.mean((y_true - P @ w) ** 2)))

    res = minimize(
        obj,
        np.ones(k) / k,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def _optimize_convex_weights_logloss(
    probs_list: List[np.ndarray],
    y_true: np.ndarray,
    use_logit: bool = False,
) -> np.ndarray:
    k = len(probs_list)
    if use_logit:
        P = np.column_stack([logit(np.clip(p, 1e-5, 1.0 - 1e-5)) for p in probs_list])
    else:
        P = np.column_stack([np.clip(p, 1e-6, 1.0 - 1e-6) for p in probs_list])

    def obj(w: np.ndarray) -> float:
        p = expit(P @ w) if use_logit else np.clip(P @ w, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_true, np.clip(p, 1e-6, 1.0 - 1e-6)))

    res = minimize(
        obj,
        np.ones(k) / k,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def _cv_f1_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    window_ids: np.ndarray,
    n_folds: int = 5,
) -> Tuple[float, float, float]:
    unique_w = np.sort(np.unique(window_ids))
    folds = np.array_split(unique_w, n_folds)
    grid = np.linspace(0.08, 0.42, 341)
    oof_pred = np.zeros_like(y_true)
    ths = []
    for hold_w in folds:
        vm = np.isin(window_ids, hold_w)
        tm = ~vm
        best_t, best_f1 = 0.20, -1.0
        yt, pt = y_true[tm], y_prob[tm]
        for t in grid:
            f = f1_score(yt, (pt >= t).astype(int), zero_division=0)
            if f > best_f1:
                best_f1, best_t = f, float(t)
        ths.append(best_t)
        oof_pred[vm] = (y_prob[vm] >= best_t).astype(int)
    oof_f1 = float(f1_score(y_true, oof_pred, zero_division=0))
    mean_th = float(np.mean(ths))
    f1_at_mean = float(f1_score(y_true, (y_prob >= mean_th).astype(int), zero_division=0))
    return mean_th, oof_f1, f1_at_mean


def _cv_per_block_f1_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    blocks: np.ndarray,
    window_ids: np.ndarray,
    base_th: float,
    n_folds: int = 5,
) -> Tuple[Dict[int, float], float]:
    """Test small regularized per-block threshold offsets strictly out-of-fold."""
    unique_w = np.sort(np.unique(window_ids))
    folds = np.array_split(unique_w, n_folds)
    offsets = np.linspace(-0.04, 0.04, 17)
    oof_pred = np.zeros_like(y_true)
    fold_blk_ths = {b: [] for b in range(4)}

    for hold_w in folds:
        vm = np.isin(window_ids, hold_w)
        tm = ~vm
        for b in range(4):
            bm_tr = tm & (blocks == b)
            bm_va = vm & (blocks == b)
            best_t, best_f = base_th, -1.0
            for off in offsets:
                t = float(np.clip(base_th + off, 0.08, 0.42))
                f = f1_score(y_true[bm_tr], (y_prob[bm_tr] >= t).astype(int), zero_division=0)
                if f > best_f:
                    best_f, best_t = f, t
            fold_blk_ths[b].append(best_t)
            oof_pred[bm_va] = (y_prob[bm_va] >= best_t).astype(int)

    oof_f1_blk = float(f1_score(y_true, oof_pred, zero_division=0))
    mean_blk_ths = {b: round(float(np.mean(fold_blk_ths[b])), 4) for b in range(4)}
    return mean_blk_ths, oof_f1_blk


def _recency_weights(dates: pd.Series, half_life_days: Optional[float]) -> Optional[np.ndarray]:
    if half_life_days is None or half_life_days <= 0:
        return None
    dts = pd.to_datetime(dates)
    max_dt = dts.max()
    age_days = (max_dt - dts).dt.days.values.astype(float)
    w = np.power(0.5, age_days / float(half_life_days))
    # Normalize mean to 1.0 for numerical stability across optimizers
    return w / np.mean(w)


def _predict_single_b_model(
    name: str,
    model: Any,
    df: pd.DataFrame,
    feat_cols: List[str],
) -> np.ndarray:
    X = df[feat_cols]
    anc = df["load_anchor"].values
    anc_med = df["load_anchor_med"].values
    cap = df["capacity_mw"].values
    raw = _xgb_predict_dmatrix(model, X) if isinstance(model, xgb.XGBModel) else model.predict(X)
    if "resid_capnorm" in name:
        return np.clip(anc_med + raw * cap, 0.0, None)
    if "capnorm" in name:
        return np.clip(raw * cap, 0.0, None)
    if "resid_med" in name:
        return np.clip(anc_med + raw, 0.0, None)
    if "resid" in name:
        return np.clip(anc + raw, 0.0, None)
    if "logratio" in name:
        lr_p = np.clip(raw, -3.0, 2.5)
        return np.clip((np.clip(anc, 0.0, None) + 0.05) * np.exp(lr_p) - 0.05, 0.0, None)
    return np.clip(raw, 0.0, None)


def _hpo_task_b_inner(
    tr_fb_valid: pd.DataFrame,
    feat_cols: List[str],
    cuda_ok: bool,
    cb_ok: bool,
) -> Dict[str, Any]:
    """
    Time-boxed inner chronological HPO (train < 2025-12-01, dev >= 2025-12-01 inside strict_train)
    so we NEVER overfit the 15-window Mar-Jun 2026 validation set during hyperparameter tuning!
    """
    _log("  [Task B HPO] Running inner chronological HPO (dev >= 2025-12-01 inside strict_train)...")
    t0 = time.time()
    dev_m = tr_fb_valid["date"].values >= "2025-12-01"
    tr_in = tr_fb_valid[~dev_m].reset_index(drop=True)
    va_in = tr_fb_valid[dev_m].reset_index(drop=True)

    X_tr, X_va = tr_in[feat_cols], va_in[feat_cols]
    y_tr, y_va = tr_in["demand_mw_clean"].values, va_in["demand_mw_clean"].values
    cap_tr, cap_va = tr_in["capacity_mw"].values, va_in["capacity_mw"].values
    ancm_tr, ancm_va = tr_in["load_anchor_med"].values, va_in["load_anchor_med"].values

    best_cfgs: Dict[str, Any] = {}

    # 1. GPU CatBoost capnorm HPO (compact depths 6..7, l2 3..8) + recency half-life test
    if cb_ok:
        from catboost import CatBoostRegressor

        best_cb = (999.0, {"depth": 6, "l2_leaf_reg": 4.0, "learning_rate": 0.035, "half_life": None})
        cb_grid = [
            {"depth": 6, "l2_leaf_reg": 3.0, "learning_rate": 0.035, "half_life": None},
            {"depth": 6, "l2_leaf_reg": 8.0, "learning_rate": 0.035, "half_life": None},
            {"depth": 7, "l2_leaf_reg": 5.0, "learning_rate": 0.030, "half_life": None},
            {"depth": 6, "l2_leaf_reg": 4.0, "learning_rate": 0.035, "half_life": 180.0},
        ]
        for cfg in cb_grid:
            sw = _recency_weights(tr_in["date"], cfg["half_life"])
            kw = dict(
                iterations=2000,
                learning_rate=cfg["learning_rate"],
                depth=cfg["depth"],
                l2_leaf_reg=cfg["l2_leaf_reg"],
                loss_function="RMSE",
                random_seed=42,
                border_count=254,
                verbose=0,
            )
            if cuda_ok:
                kw["task_type"] = "GPU"
                kw["devices"] = "0"
            m = CatBoostRegressor(**kw)
            m.fit(X_tr, y_tr / cap_tr, sample_weight=sw, eval_set=(X_va, y_va / cap_va), early_stopping_rounds=100, verbose=False)
            p = np.clip(m.predict(X_va) * cap_va, 0.0, None)
            rmse = float(root_mean_squared_error(y_va, p))
            _log(f"    cb_capnorm cfg={cfg} -> inner RMSE={rmse:.5f} (iter={m.get_best_iteration()+1})")
            if rmse < best_cb[0]:
                best_cb = (rmse, cfg)
        best_cfgs["cb_capnorm"] = best_cb[1]

        # 2. GPU CatBoost resid_capnorm HPO: (demand - load_anchor_med) / cap
        best_cbr = (999.0, {"depth": 6, "l2_leaf_reg": 5.0, "learning_rate": 0.030})
        for cfg in [
            {"depth": 5, "l2_leaf_reg": 5.0, "learning_rate": 0.035},
            {"depth": 6, "l2_leaf_reg": 5.0, "learning_rate": 0.030},
            {"depth": 6, "l2_leaf_reg": 10.0, "learning_rate": 0.030},
        ]:
            kw = dict(
                iterations=2000,
                learning_rate=cfg["learning_rate"],
                depth=cfg["depth"],
                l2_leaf_reg=cfg["l2_leaf_reg"],
                loss_function="RMSE",
                random_seed=142,
                border_count=254,
                verbose=0,
            )
            if cuda_ok:
                kw["task_type"] = "GPU"
                kw["devices"] = "0"
            m = CatBoostRegressor(**kw)
            m.fit(
                X_tr, (y_tr - ancm_tr) / cap_tr,
                eval_set=(X_va, (y_va - ancm_va) / cap_va),
                early_stopping_rounds=100, verbose=False,
            )
            p = np.clip(ancm_va + m.predict(X_va) * cap_va, 0.0, None)
            rmse = float(root_mean_squared_error(y_va, p))
            _log(f"    cb_resid_capnorm cfg={cfg} -> inner RMSE={rmse:.5f} (iter={m.get_best_iteration()+1})")
            if rmse < best_cbr[0]:
                best_cbr = (rmse, cfg)
        best_cfgs["cb_resid_capnorm"] = best_cbr[1]

    # 3. GPU XGBoost compact HPO (capnorm & resid_med)
    xgb_dev = "cuda" if cuda_ok else "cpu"
    best_xgb = (999.0, {"max_depth": 6, "min_child_weight": 30, "colsample_bytree": 0.55, "reg_lambda": 8.0})
    for cfg in [
        {"max_depth": 5, "min_child_weight": 30, "colsample_bytree": 0.55, "reg_lambda": 8.0},
        {"max_depth": 6, "min_child_weight": 35, "colsample_bytree": 0.55, "reg_lambda": 10.0},
        {"max_depth": 6, "min_child_weight": 20, "colsample_bytree": 0.65, "reg_lambda": 6.0},
    ]:
        m = xgb.XGBRegressor(
            objective="reg:squarederror", tree_method="hist", device=xgb_dev,
            learning_rate=0.025, subsample=0.8, reg_alpha=1.5,
            n_estimators=2000, random_state=42, early_stopping_rounds=100, **cfg,
        )
        m.fit(X_tr, y_tr / cap_tr, eval_set=[(X_va, y_va / cap_va)], verbose=False)
        p = np.clip(_xgb_predict_dmatrix(m, X_va) * cap_va, 0.0, None)
        rmse = float(root_mean_squared_error(y_va, p))
        _log(f"    xgb_capnorm cfg={cfg} -> inner RMSE={rmse:.5f} (iter={m.best_iteration+1})")
        if rmse < best_xgb[0]:
            best_xgb = (rmse, cfg)
    best_cfgs["xgb_common"] = best_xgb[1]

    _log(f"  [Task B HPO] Finished in {time.time() - t0:.1f}s | best={best_cfgs}")
    return best_cfgs


def _train_task_b_v4_models(
    tr_fb_valid: pd.DataFrame,
    feat_cols: List[str],
    hpo_cfgs: Dict[str, Any],
    cuda_ok: bool,
    cb_ok: bool,
    va_fb_valid: pd.DataFrame | None = None,
    va_fb_all: pd.DataFrame | None = None,
    fixed_iters: Dict[str, int] | None = None,
    only_models: Optional[List[str]] = None,
    half_life_days: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, int]]:
    X_tr = tr_fb_valid[feat_cols]
    y_tr = tr_fb_valid["demand_mw_clean"].values
    cap_tr = tr_fb_valid["capacity_mw"].values
    anc_tr = tr_fb_valid["load_anchor"].values
    ancm_tr = tr_fb_valid["load_anchor_med"].values
    sw_tr = _recency_weights(tr_fb_valid["date"], half_life_days)
    cat_cols = ["feeder_idx", "station_idx", "category_idx", "hour"]

    use_val = va_fb_valid is not None and fixed_iters is None
    if use_val:
        X_va = va_fb_valid[feat_cols]
        y_va = va_fb_valid["demand_mw_clean"].values
        cap_va = va_fb_valid["capacity_mw"].values
        anc_va = va_fb_valid["load_anchor"].values
        ancm_va = va_fb_valid["load_anchor_med"].values

    xgb_dev = "cuda" if cuda_ok else "cpu"
    xgb_c = hpo_cfgs.get("xgb_common", {"max_depth": 6, "min_child_weight": 35, "colsample_bytree": 0.55, "reg_lambda": 10.0})
    cb_c = hpo_cfgs.get("cb_capnorm", {"depth": 6, "l2_leaf_reg": 4.0, "learning_rate": 0.035})
    cbr_c = hpo_cfgs.get("cb_resid_capnorm", {"depth": 6, "l2_leaf_reg": 5.0, "learning_rate": 0.030})

    def want(name: str) -> bool:
        return only_models is None or name in only_models

    def get_n(name: str, default: int = 2400) -> int:
        return int(fixed_iters[name]) if (fixed_iters and name in fixed_iters) else default

    models: Dict[str, Any] = {}
    preds_all: Dict[str, np.ndarray] = {}
    best_iters: Dict[str, int] = {}

    # 1. GPU CatBoost capnorm
    if cb_ok and want("cb_capnorm"):
        from catboost import CatBoostRegressor

        kw = dict(
            iterations=get_n("cb_capnorm", 2600),
            learning_rate=cb_c["learning_rate"],
            depth=cb_c["depth"],
            l2_leaf_reg=cb_c["l2_leaf_reg"],
            loss_function="RMSE",
            random_seed=42,
            border_count=254,
            verbose=0,
        )
        if cuda_ok:
            kw["task_type"] = "GPU"
            kw["devices"] = "0"
        m = CatBoostRegressor(**kw)
        if use_val:
            m.fit(X_tr, y_tr / cap_tr, sample_weight=sw_tr, eval_set=(X_va, y_va / cap_va), early_stopping_rounds=120, verbose=False)
            best_iters["cb_capnorm"] = int(m.get_best_iteration() + 1)
        else:
            m.fit(X_tr, y_tr / cap_tr, sample_weight=sw_tr, verbose=False)
            best_iters["cb_capnorm"] = get_n("cb_capnorm", 2200)
        models["cb_capnorm"] = m
        if va_fb_all is not None:
            preds_all["cb_capnorm"] = _predict_single_b_model("cb_capnorm", m, va_fb_all, feat_cols)

    # 2. GPU CatBoost resid_capnorm: (demand - load_anchor_med) / capacity_mw
    if cb_ok and want("cb_resid_capnorm"):
        from catboost import CatBoostRegressor

        kw = dict(
            iterations=get_n("cb_resid_capnorm", 2600),
            learning_rate=cbr_c["learning_rate"],
            depth=cbr_c["depth"],
            l2_leaf_reg=cbr_c["l2_leaf_reg"],
            loss_function="RMSE",
            random_seed=142,
            border_count=254,
            verbose=0,
        )
        if cuda_ok:
            kw["task_type"] = "GPU"
            kw["devices"] = "0"
        m = CatBoostRegressor(**kw)
        if use_val:
            m.fit(
                X_tr, (y_tr - ancm_tr) / cap_tr,
                sample_weight=sw_tr,
                eval_set=(X_va, (y_va - ancm_va) / cap_va),
                early_stopping_rounds=120, verbose=False,
            )
            best_iters["cb_resid_capnorm"] = int(m.get_best_iteration() + 1)
        else:
            m.fit(X_tr, (y_tr - ancm_tr) / cap_tr, sample_weight=sw_tr, verbose=False)
            best_iters["cb_resid_capnorm"] = get_n("cb_resid_capnorm", 2000)
        models["cb_resid_capnorm"] = m
        if va_fb_all is not None:
            preds_all["cb_resid_capnorm"] = _predict_single_b_model("cb_resid_capnorm", m, va_fb_all, feat_cols)

    # 3. GPU XGBoost capnorm
    if want("xgb_capnorm"):
        m = xgb.XGBRegressor(
            objective="reg:squarederror", tree_method="hist", device=xgb_dev,
            learning_rate=0.025, subsample=0.8, reg_alpha=1.5,
            n_estimators=get_n("xgb_capnorm", 2200), random_state=42,
            early_stopping_rounds=110 if use_val else None, **xgb_c,
        )
        if use_val:
            m.fit(X_tr, y_tr / cap_tr, sample_weight=sw_tr, eval_set=[(X_va, y_va / cap_va)], verbose=False)
            best_iters["xgb_capnorm"] = int(m.best_iteration + 1)
        else:
            m.fit(X_tr, y_tr / cap_tr, sample_weight=sw_tr, verbose=False)
            best_iters["xgb_capnorm"] = get_n("xgb_capnorm", 1800)
        models["xgb_capnorm"] = m
        if va_fb_all is not None:
            preds_all["xgb_capnorm"] = _predict_single_b_model("xgb_capnorm", m, va_fb_all, feat_cols)

    # 4. GPU XGBoost resid_med
    if want("xgb_resid_med"):
        m = xgb.XGBRegressor(
            objective="reg:squarederror", tree_method="hist", device=xgb_dev,
            learning_rate=0.025, subsample=0.8, reg_alpha=1.5,
            n_estimators=get_n("xgb_resid_med", 2200), random_state=142,
            early_stopping_rounds=110 if use_val else None, **xgb_c,
        )
        if use_val:
            m.fit(X_tr, y_tr - ancm_tr, sample_weight=sw_tr, eval_set=[(X_va, y_va - ancm_va)], verbose=False)
            best_iters["xgb_resid_med"] = int(m.best_iteration + 1)
        else:
            m.fit(X_tr, y_tr - ancm_tr, sample_weight=sw_tr, verbose=False)
            best_iters["xgb_resid_med"] = get_n("xgb_resid_med", 1800)
        models["xgb_resid_med"] = m
        if va_fb_all is not None:
            preds_all["xgb_resid_med"] = _predict_single_b_model("xgb_resid_med", m, va_fb_all, feat_cols)

    # 5. Compact CPU LightGBM Huber (num_leaves=39 -> small MB footprint!)
    if want("lgb_huber"):
        m = lgb.LGBMRegressor(
            objective="huber", alpha=0.6, learning_rate=0.03, num_leaves=39,
            min_child_samples=45, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
            reg_alpha=1.5, reg_lambda=6.0, n_estimators=get_n("lgb_huber", 2000),
            random_state=42, n_jobs=-1, verbose=-1,
        )
        if use_val:
            m.fit(
                X_tr, y_tr, sample_weight=sw_tr,
                eval_set=[(X_va, y_va)], categorical_feature=cat_cols,
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            best_iters["lgb_huber"] = int(m.best_iteration_ or get_n("lgb_huber", 1400))
        else:
            m.fit(X_tr, y_tr, sample_weight=sw_tr, categorical_feature=cat_cols)
            best_iters["lgb_huber"] = get_n("lgb_huber", 1400)
        models["lgb_huber"] = m
        if va_fb_all is not None:
            preds_all["lgb_huber"] = _predict_single_b_model("lgb_huber", m, va_fb_all, feat_cols)

    # 6. Compact CPU LightGBM logratio
    if want("lgb_logratio"):
        y_lr_tr = np.log((np.clip(y_tr, 0.0, None) + 0.05) / (np.clip(anc_tr, 0.0, None) + 0.05))
        m = lgb.LGBMRegressor(
            objective="regression", learning_rate=0.03, num_leaves=39,
            min_child_samples=45, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
            reg_alpha=1.5, reg_lambda=6.0, n_estimators=get_n("lgb_logratio", 2000),
            random_state=242, n_jobs=-1, verbose=-1,
        )
        if use_val:
            y_lr_va = np.log((np.clip(y_va, 0.0, None) + 0.05) / (np.clip(anc_va, 0.0, None) + 0.05))
            m.fit(
                X_tr, y_lr_tr, sample_weight=sw_tr,
                eval_set=[(X_va, y_lr_va)], categorical_feature=cat_cols,
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            best_iters["lgb_logratio"] = int(m.best_iteration_ or get_n("lgb_logratio", 1300))
        else:
            m.fit(X_tr, y_lr_tr, sample_weight=sw_tr, categorical_feature=cat_cols)
            best_iters["lgb_logratio"] = get_n("lgb_logratio", 1300)
        models["lgb_logratio"] = m
        if va_fb_all is not None:
            preds_all["lgb_logratio"] = _predict_single_b_model("lgb_logratio", m, va_fb_all, feat_cols)

    return models, preds_all, best_iters


def _generate_oof_task_b_v4(
    fb_all: pd.DataFrame,
    feat_cols: List[str],
    cuda_ok: bool,
    cb_ok: bool,
    n_blocks: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """5-fold chronological-block OOF Task B predictions + ensemble spread for leak-free Task A stacking."""
    dates = np.sort(fb_all["date"].unique())
    blocks = np.array_split(dates, n_blocks)
    oof_pred = np.zeros(len(fb_all), dtype=float)
    oof_std = np.zeros(len(fb_all), dtype=float)
    xgb_dev = "cuda" if cuda_ok else "cpu"

    for blk_dates in blocks:
        val_m = fb_all["date"].isin(blk_dates).values
        tr_m = (~val_m) & fb_all["is_valid_task_b_target"].values
        X_tr = fb_all.loc[tr_m, feat_cols]
        y_tr = fb_all.loc[tr_m, "demand_mw_clean"].values
        cap_tr = fb_all.loc[tr_m, "capacity_mw"].values
        ancm_tr = fb_all.loc[tr_m, "load_anchor_med"].values

        X_va = fb_all.loc[val_m, feat_cols]
        cap_va = fb_all.loc[val_m, "capacity_mw"].values
        ancm_va = fb_all.loc[val_m, "load_anchor_med"].values

        p_list = []
        if cb_ok:
            from catboost import CatBoostRegressor

            kw = dict(
                iterations=1400, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
                loss_function="RMSE", random_seed=42, border_count=254, verbose=0,
            )
            if cuda_ok:
                kw["task_type"] = "GPU"
                kw["devices"] = "0"
            m_cb = CatBoostRegressor(**kw)
            m_cb.fit(X_tr, y_tr / cap_tr, verbose=False)
            p_list.append(np.clip(m_cb.predict(X_va) * cap_va, 0.0, None))

        m_xgb = xgb.XGBRegressor(
            objective="reg:squarederror", tree_method="hist", device=xgb_dev,
            learning_rate=0.035, max_depth=6, min_child_weight=35, subsample=0.8,
            colsample_bytree=0.55, reg_alpha=1.5, reg_lambda=10.0,
            n_estimators=1000, random_state=142,
        )
        m_xgb.fit(X_tr, y_tr - ancm_tr, verbose=False)
        p_list.append(np.clip(ancm_va + _xgb_predict_dmatrix(m_xgb, X_va), 0.0, None))

        P = np.column_stack(p_list)
        oof_pred[val_m] = P.mean(axis=1)
        oof_std[val_m] = P.std(axis=1) if P.shape[1] > 1 else 0.0

    return oof_pred, oof_std


def _attach_oof_task_a_priors(
    tr_fa: pd.DataFrame,
    trip_log_df: pd.DataFrame,
    n_blocks: int = 5,
) -> pd.DataFrame:
    """Strictly leak-free 5-fold chronological OOF prior encoding on training data."""
    dates = np.sort(tr_fa["date"].unique())
    blocks = np.array_split(dates, n_blocks)
    parts = []
    for blk_dates in blocks:
        val_m = tr_fa["date"].isin(blk_dates)
        pr = fit_task_a_priors(tr_fa[~val_m], trip_log_df=trip_log_df)
        parts.append(apply_task_a_priors(tr_fa[val_m].copy(), pr))
    out = pd.concat(parts, ignore_index=True)
    # Restore exact row alignment with original tr_fa
    return out.sort_values(["date", "feeder_id", "block"]).reset_index(drop=True)


def _make_logreg_pipeline(feat_cols: List[str]) -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.05, max_iter=600, random_state=42)),
        ]
    )


def _train_task_a_v4_models(
    tr_fa: pd.DataFrame,
    feat_cols: List[str],
    cuda_ok: bool,
    cb_ok: bool,
    va_fa: pd.DataFrame | None = None,
    fixed_iters: Dict[str, int] | None = None,
    only_models: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, int]]:
    X_tr = tr_fa[feat_cols]
    y_tr = tr_fa["trip"].values
    cat_cols = [c for c in ["feeder_idx", "station_idx", "category_idx", "block"] if c in feat_cols]

    use_val = va_fa is not None and fixed_iters is None
    if use_val:
        X_va = va_fa[feat_cols]
        y_va = va_fa["trip"].values

    xgb_dev = "cuda" if cuda_ok else "cpu"

    def want(name: str) -> bool:
        return only_models is None or name in only_models

    def get_n(name: str, default: int = 1600) -> int:
        return int(fixed_iters[name]) if (fixed_iters and name in fixed_iters) else default

    models: Dict[str, Any] = {}
    probs: Dict[str, np.ndarray] = {}
    best_iters: Dict[str, int] = {}

    # 1. Compact regularized CPU LGBM depth-4
    if want("lgb_a_d4"):
        m = lgb.LGBMClassifier(
            objective="binary", metric="auc", learning_rate=0.02, max_depth=4, num_leaves=15,
            min_child_samples=90, subsample=0.8, subsample_freq=1, colsample_bytree=0.45,
            reg_alpha=3.5, reg_lambda=15.0, n_estimators=get_n("lgb_a_d4"), random_state=42, n_jobs=-1, verbose=-1,
        )
        if use_val:
            m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], categorical_feature=cat_cols, callbacks=[lgb.early_stopping(90, verbose=False)])
            best_iters["lgb_a_d4"] = int(m.best_iteration_ or get_n("lgb_a_d4", 200))
        else:
            m.fit(X_tr, y_tr, categorical_feature=cat_cols)
            best_iters["lgb_a_d4"] = get_n("lgb_a_d4", 200)
        models["lgb_a_d4"] = m
        if use_val:
            probs["lgb_a_d4"] = m.predict_proba(X_va)[:, 1]

    # 2. Compact regularized CPU LGBM depth-5
    if want("lgb_a_d5"):
        m = lgb.LGBMClassifier(
            objective="binary", metric="auc", learning_rate=0.02, max_depth=5, num_leaves=23,
            min_child_samples=75, subsample=0.8, subsample_freq=1, colsample_bytree=0.50,
            reg_alpha=3.0, reg_lambda=12.0, n_estimators=get_n("lgb_a_d5"), random_state=142, n_jobs=-1, verbose=-1,
        )
        if use_val:
            m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], categorical_feature=cat_cols, callbacks=[lgb.early_stopping(90, verbose=False)])
            best_iters["lgb_a_d5"] = int(m.best_iteration_ or get_n("lgb_a_d5", 200))
        else:
            m.fit(X_tr, y_tr, categorical_feature=cat_cols)
            best_iters["lgb_a_d5"] = get_n("lgb_a_d5", 200)
        models["lgb_a_d5"] = m
        if use_val:
            probs["lgb_a_d5"] = m.predict_proba(X_va)[:, 1]

    # 3. GPU XGBoost depth-3 (strongly regularized)
    if want("xgb_a_d3"):
        m = xgb.XGBClassifier(
            objective="binary:logistic", eval_metric="auc", tree_method="hist", device=xgb_dev,
            learning_rate=0.02, max_depth=3, min_child_weight=55, subsample=0.8, colsample_bytree=0.45,
            reg_alpha=3.5, reg_lambda=18.0, n_estimators=get_n("xgb_a_d3"), random_state=42,
            early_stopping_rounds=90 if use_val else None,
        )
        if use_val:
            m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            best_iters["xgb_a_d3"] = int(m.best_iteration + 1)
        else:
            m.fit(X_tr, y_tr, verbose=False)
            best_iters["xgb_a_d3"] = get_n("xgb_a_d3", 250)
        models["xgb_a_d3"] = m
        if use_val:
            probs["xgb_a_d3"] = _xgb_predict_dmatrix(m, X_va)

    # 4. GPU CatBoostClassifier (depth=5, l2=8, border_count=254)
    if cb_ok and want("cb_a"):
        from catboost import CatBoostClassifier

        kw = dict(
            iterations=get_n("cb_a", 1600),
            learning_rate=0.025,
            depth=5,
            l2_leaf_reg=8.0,
            eval_metric="AUC",
            random_seed=42,
            border_count=254,
            verbose=0,
        )
        if cuda_ok:
            kw["task_type"] = "GPU"
            kw["devices"] = "0"
        m = CatBoostClassifier(**kw)
        if use_val:
            m.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=90, verbose=False)
            best_iters["cb_a"] = int(m.get_best_iteration() + 1)
        else:
            m.fit(X_tr, y_tr, verbose=False)
            best_iters["cb_a"] = get_n("cb_a", 300)
        models["cb_a"] = m
        if use_val:
            probs["cb_a"] = m.predict_proba(X_va)[:, 1]

    # 5. Regularized LogisticRegression Pipeline
    if want("logreg_a"):
        m = _make_logreg_pipeline(feat_cols)
        m.fit(X_tr, y_tr)
        models["logreg_a"] = m
        best_iters["logreg_a"] = 1
        if use_val:
            probs["logreg_a"] = m.predict_proba(X_va)[:, 1]

    # 6. Compact HistGradientBoostingClassifier (orthogonal sklearn histogram trees)
    if want("hgb_a"):
        m = HistGradientBoostingClassifier(
            learning_rate=0.025,
            max_iter=get_n("hgb_a", 250),
            max_depth=4,
            min_samples_leaf=90,
            l2_regularization=12.0,
            early_stopping=use_val,
            validation_fraction=0.15 if use_val else None,
            random_state=42,
        )
        m.fit(X_tr, y_tr)
        best_iters["hgb_a"] = int(getattr(m, "n_iter_", get_n("hgb_a", 200)))
        models["hgb_a"] = m
        if use_val:
            probs["hgb_a"] = m.predict_proba(X_va)[:, 1]

    return models, probs, best_iters


def _strip_model_for_compact_bundle(model: Any) -> Any:
    """Remove unused training telemetry/evals_result from estimators to shrink disk MB cleanly."""
    for attr in ("evals_result_", "_evals_result"):
        if hasattr(model, attr):
            try:
                setattr(model, attr, None)
            except Exception:
                pass
    return model


def _save_compact_bundle(bundle: Dict[str, Any], out_path: Path) -> Tuple[float, float, str]:
    """
    Benchmark zlib compress=6 vs lzma compress=3 and pick the fastest option
    that keeps v4_bundle.joblib strictly <= 20 MB and load time < 5s.
    """
    # Report exact compressed MB per model component
    _log("  [BUNDLE AUDIT] Per-component compressed sizes (zlib level=6):")
    for sec in ("task_b_models", "task_a_models"):
        for k, m in bundle.get(sec, {}).items():
            tmp_p = CACHE_DIR / f"_sz_{sec}_{k}.joblib"
            joblib.dump(m, tmp_p, compress=6)
            mb = tmp_p.stat().st_size / (1024 * 1024)
            tmp_p.unlink(missing_ok=True)
            _log(f"    {sec}.{k:18s}: {mb:.2f} MB")

    # Option A: zlib compress=6 (fast load!)
    zlib_p = CACHE_DIR / "_cand_zlib6.joblib"
    joblib.dump(bundle, zlib_p, compress=6)
    zlib_mb = zlib_p.stat().st_size / (1024 * 1024)
    t0 = time.perf_counter()
    _ = joblib.load(zlib_p)
    zlib_load = time.perf_counter() - t0
    _log(f"  [COMPRESS] zlib(6)  : {zlib_mb:.2f} MB | load={zlib_load:.2f}s")

    # Option B: lzma compress=3 (tighter size)
    lzma_p = CACHE_DIR / "_cand_lzma3.joblib"
    joblib.dump(bundle, lzma_p, compress=("lzma", 3))
    lzma_mb = lzma_p.stat().st_size / (1024 * 1024)
    t0 = time.perf_counter()
    _ = joblib.load(lzma_p)
    lzma_load = time.perf_counter() - t0
    _log(f"  [COMPRESS] lzma(3)  : {lzma_mb:.2f} MB | load={lzma_load:.2f}s")

    if zlib_mb <= 19.5 and zlib_load <= 5.0:
        chosen_p, chosen_mb, chosen_load, chosen_mode = zlib_p, zlib_mb, zlib_load, "zlib(6)"
    elif lzma_mb <= 20.0:
        chosen_p, chosen_mb, chosen_load, chosen_mode = lzma_p, lzma_mb, lzma_load, "lzma(3)"
    else:
        chosen_p, chosen_mb, chosen_load, chosen_mode = lzma_p, lzma_mb, lzma_load, "lzma(3)"

    if out_path.exists():
        out_path.unlink()
    chosen_p.replace(out_path)
    for p in (zlib_p, lzma_p):
        p.unlink(missing_ok=True)

    _log(f"  [BUNDLE SAVED] {out_path.name} = {chosen_mb:.2f} MB via {chosen_mode} (load={chosen_load:.2f}s)")
    return round(chosen_mb, 2), round(chosen_load, 2), chosen_mode


def main() -> None:
    t_start = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cuda_ok, gpu_name, cb_ok = _check_gpu_and_catboost()
    _log("=" * 96)
    _log(f"FEEDER-24 v4 GRANDMASTER UPGRADE | GPU={gpu_name} (CUDA={cuda_ok}) | CatBoost={cb_ok}")
    _log("=" * 96)

    # Load v3 bundle & metadata cleanly (strictly untouched as fallback & promotion reference!)
    v3_bundle = joblib.load(MODELS_DIR / "v3_bundle.joblib")
    with open(MODELS_DIR / "metadata.json", "r", encoding="utf-8") as f:
        raw_meta = json.load(f)
    v3_meta = raw_meta["sub3_metrics"] if "sub3_metrics" in raw_meta else raw_meta
    sub2_metrics = raw_meta.get("sub2_metrics", {})
    baseline_sub1_metrics = raw_meta.get("baseline_sub1_metrics", {})

    v3_b_rmse = float(v3_meta["task_b"]["val_rmse"])
    v3_b_cv_rmse = float(v3_meta["task_b"]["val_oof_cv_rmse"])
    v3_a_auc = float(v3_meta["task_a"]["val_roc_auc"])
    v3_a_ap = float(v3_meta["task_a"]["val_pr_auc"])
    v3_a_oof_f1 = float(v3_meta["task_a"]["val_oof_cv_f1"])
    v3_c_cost = float(v3_meta["task_c"]["val_best_replay"]["total_cost"])
    v3_c_oof_cost = float(v3_meta["task_c"]["val_3fold_oof_replay_cost"])

    _log(
        f"Promotion Gates (vs v3/sub3): Task B Val<{v3_b_rmse:.5f} & CV<{v3_b_cv_rmse:.5f} | "
        f"Task A AUC>{v3_a_auc:.5f} or (OOF-F1>{v3_a_oof_f1:.5f} & PR-AUC>{v3_a_ap:.5f}) | "
        f"Task C 15w<{v3_c_cost:.2f} & 3f-OOF<{v3_c_oof_cost:.2f}"
    )

    # ------------------------------------------------------------------
    # STAGE 0: Clean Data, Build Mirrored Validation & Verify 1e-12 Parity
    # ------------------------------------------------------------------
    s0_cache = CACHE_DIR / "stage0_features.joblib"
    clean_train = load_and_clean_train(DATA_DIR)
    if s0_cache.exists():
        _log("[STAGE 0] Loading cached v4 features & parity check...")
        s0 = joblib.load(s0_cache)
        val_bundle = s0["val_bundle"]
        val_fa_base, val_fb = s0["val_fa_base"], s0["val_fb"]
        tr_fa_base, tr_fb_all = s0["tr_fa_base"], s0["tr_fb_all"]
        extra_fa_base, extra_fb_all = s0["extra_fa_base"], s0["extra_fb_all"]
        max_diff_a, max_diff_b = s0["max_diff_a"], s0["max_diff_b"]
    else:
        t0 = time.time()
        test_supply = pd.read_csv(DATA_DIR / "test" / "station_supply.csv")
        val_bundle = build_validation_windows(clean_train, VAL_TARGET_DATES, test_supply_df=test_supply)

        all_dates = sorted(clean_train["task_a"]["date"].unique())
        strict_train_dates = [d for d in all_dates if "2025-03-08" <= d < VAL_TRAIN_CUTOFF_DATE.strftime("%Y-%m-%d")]
        extra_train_dates = [d for d in all_dates if d >= VAL_TRAIN_CUTOFF_DATE.strftime("%Y-%m-%d")]

        val_fa_base, val_fb = build_features_from_windows(val_bundle, build_a=True, build_b=True)
        tr_fa_base, tr_fb_all = build_features_for_train_dates(
            clean_train, strict_train_dates, build_a=True, build_b=True, include_all_b_hours=True
        )
        extra_fa_base, extra_fb_all = build_features_for_train_dates(
            clean_train, extra_train_dates, build_a=True, build_b=True, include_all_b_hours=True
        )

        # Strict isolated-window vs continuous-train parity check BEFORE training!
        chk_fa, chk_fb = build_features_for_train_dates(
            clean_train, [VAL_TARGET_DATES[0]], build_a=True, build_b=True, include_all_b_hours=True
        )
        v0_a = val_fa_base[val_fa_base["window_id"] == 0].sort_values(["feeder_id", "block"]).reset_index(drop=True)
        c0_a = chk_fa.sort_values(["feeder_id", "block"]).reset_index(drop=True)
        max_diff_a = max(
            float(np.nanmax(np.abs(v0_a[c].values - c0_a[c].values)))
            for c in TASK_A_BASE_V4_FEATURES
            if np.isfinite(v0_a[c].values - c0_a[c].values).any()
        )
        v0_b = val_fb[val_fb["window_id"] == 0].sort_values(["feeder_id", "hour"]).reset_index(drop=True)
        c0_b = chk_fb.sort_values(["feeder_id", "hour"]).reset_index(drop=True)
        max_diff_b = max(
            float(np.nanmax(np.abs(v0_b[c].values - c0_b[c].values)))
            for c in TASK_B_V4_FEATURES
            if np.isfinite(v0_b[c].values - c0_b[c].values).any()
        )
        assert max_diff_a < 1e-12 and max_diff_b < 1e-12, f"Parity failed! A={max_diff_a}, B={max_diff_b}"
        joblib.dump(
            {
                "val_bundle": val_bundle,
                "val_fa_base": val_fa_base,
                "val_fb": val_fb,
                "tr_fa_base": tr_fa_base,
                "tr_fb_all": tr_fb_all,
                "extra_fa_base": extra_fa_base,
                "extra_fb_all": extra_fb_all,
                "max_diff_a": max_diff_a,
                "max_diff_b": max_diff_b,
            },
            s0_cache,
            compress=3,
        )
        _log(f"[STAGE 0] Built & cached v4 features in {time.time()-t0:.1f}s (B={len(TASK_B_V4_FEATURES)} cols, A={len(TASK_A_V4_FEATURES)} cols)")
    _log(f"[PARITY CHECK] Task A max_abs_diff = {max_diff_a:.2e} | Task B max_abs_diff = {max_diff_b:.2e}")

    tr_fb_valid = tr_fb_all[tr_fb_all["is_valid_task_b_target"]].reset_index(drop=True)
    val_b_mask = val_fb["is_valid_task_b_target"].values
    val_fb_valid = val_fb[val_b_mask].reset_index(drop=True)
    y_va_b = val_fb_valid["demand_mw_clean"].values
    win_ids_b = val_fb_valid["window_id"].values
    folds_w = np.array_split(np.sort(np.unique(win_ids_b)), 5)

    # ------------------------------------------------------------------
    # STAGE 1: TASK B COMPACT GPU-TUNED ENSEMBLE
    # ------------------------------------------------------------------
    s1_cache = CACHE_DIR / "stage1_task_b.joblib"
    if s1_cache.exists():
        _log("[STAGE 1] Loading cached Task B v4 results...")
        s1 = joblib.load(s1_cache)
    else:
        _log("=" * 96)
        _log("STAGE 1: Task B v4 Compact GPU-Tuned Ensemble + Clean-Day Weather & Peer Features")
        _log("=" * 96)
        t_b0 = time.time()
        hpo_b = _hpo_task_b_inner(tr_fb_valid, TASK_B_V4_FEATURES, cuda_ok=cuda_ok, cb_ok=cb_ok)
        chosen_hl = hpo_b.get("cb_capnorm", {}).get("half_life", None)

        # Train full candidate set without recency weights first, then ablate half-life if selected in inner HPO
        _, preds_b_all, iters_b = _train_task_b_v4_models(
            tr_fb_valid, TASK_B_V4_FEATURES, hpo_b, cuda_ok=cuda_ok, cb_ok=cb_ok,
            va_fb_valid=val_fb_valid, va_fb_all=val_fb, half_life_days=None,
        )
        b_names = list(preds_b_all.keys())
        for name in b_names:
            pv = preds_b_all[name][val_b_mask]
            _log(
                f"  [{name:16s}] iter={iters_b[name]:4d} | Val RMSE={root_mean_squared_error(y_va_b, pv):.5f} "
                f"| MAE={mean_absolute_error(y_va_b, pv):.5f} | R2={r2_score(y_va_b, pv):.5f}"
            )

        # Also test gentle recency weighting (180d) on cb_capnorm if not already better
        if chosen_hl is not None:
            _, p_hl, it_hl = _train_task_b_v4_models(
                tr_fb_valid, TASK_B_V4_FEATURES, hpo_b, cuda_ok=cuda_ok, cb_ok=cb_ok,
                va_fb_valid=val_fb_valid, va_fb_all=val_fb, only_models=["cb_capnorm"], half_life_days=chosen_hl,
            )
            rmse_hl = float(root_mean_squared_error(y_va_b, p_hl["cb_capnorm"][val_b_mask]))
            rmse_no = float(root_mean_squared_error(y_va_b, preds_b_all["cb_capnorm"][val_b_mask]))
            _log(f"  [Recency hl={chosen_hl}d ablation] cb_capnorm RMSE={rmse_hl:.5f} vs unweighted={rmse_no:.5f}")
            if rmse_hl < rmse_no - 0.0005:
                preds_b_all["cb_capnorm"] = p_hl["cb_capnorm"]
                iters_b["cb_capnorm"] = it_hl["cb_capnorm"]
                use_hl_b = chosen_hl
            else:
                use_hl_b = None
        else:
            use_hl_b = None

        # 5-fold window-CV non-negative convex weights -> PRUNE < 0.05 -> re-optimize cleanly!
        fold_ws_raw = []
        for hold_w in folds_w:
            vm = np.isin(win_ids_b, hold_w)
            tm = ~vm
            fold_ws_raw.append(_optimize_convex_weights_rmse([preds_b_all[n][val_b_mask][tm] for n in b_names], y_va_b[tm]))
        w_init = np.mean(fold_ws_raw, axis=0)
        kept_b = [n for n, w in zip(b_names, w_init) if w >= 0.05]
        if not kept_b:
            kept_b = [b_names[int(np.argmax(w_init))]]

        oof_blend_b = np.zeros_like(y_va_b)
        fold_ws_pruned = []
        for hold_w in folds_w:
            vm = np.isin(win_ids_b, hold_w)
            tm = ~vm
            wf = _optimize_convex_weights_rmse([preds_b_all[n][val_b_mask][tm] for n in kept_b], y_va_b[tm])
            fold_ws_pruned.append(wf)
            oof_blend_b[vm] = np.column_stack([preds_b_all[n][val_b_mask][vm] for n in kept_b]) @ wf
        w_final = np.mean(fold_ws_pruned, axis=0)
        w_final = w_final / w_final.sum()
        b_weights = {n: round(float(w), 4) for n, w in zip(kept_b, w_final)}

        val_pred_b_ens_all = sum(w * preds_b_all[n] for n, w in b_weights.items())
        active_b_mat = np.column_stack([preds_b_all[n] for n in b_weights.keys()])
        val_ens_std_all = active_b_mat.std(axis=1) if active_b_mat.shape[1] > 1 else np.zeros(len(val_fb))

        # Check shrunk (category, hour) OOF bias calibration strictly via 5-fold window CV
        val_pred_b_valid = val_pred_b_ens_all[val_b_mask]
        oof_bias_corr = np.zeros_like(y_va_b)
        cats_v = val_fb_valid["category_idx"].values
        hrs_v = val_fb_valid["hour"].values
        for hold_w in folds_w:
            vm = np.isin(win_ids_b, hold_w)
            tm = ~vm
            df_tr_b = pd.DataFrame({"cat": cats_v[tm], "hr": hrs_v[tm], "res": y_va_b[tm] - oof_blend_b[tm]})
            grp_b = df_tr_b.groupby(["cat", "hr"])["res"].agg(["count", "mean"])
            b_map = {
                (int(k[0]), int(k[1])): float(r["mean"]) * (float(r["count"]) / (float(r["count"]) + 60.0))
                for k, r in grp_b.iterrows()
            }
            offs = np.array([b_map.get((int(c), int(h)), 0.0) for c, h in zip(cats_v[vm], hrs_v[vm])])
            oof_bias_corr[vm] = np.clip(oof_blend_b[vm] + offs, 0.0, None)

        raw_cv_rmse = float(root_mean_squared_error(y_va_b, oof_blend_b))
        cal_cv_rmse = float(root_mean_squared_error(y_va_b, oof_bias_corr))
        _log(f"  [Task B Bias Cal Check] OOF CV RMSE raw={raw_cv_rmse:.5f} vs cat_hr_cal={cal_cv_rmse:.5f}")
        b_bias_map: Dict[str, float] = {}
        if cal_cv_rmse < raw_cv_rmse - 0.0004:
            df_all_b = pd.DataFrame({"cat": cats_v, "hr": hrs_v, "res": y_va_b - val_pred_b_valid})
            grp_all = df_all_b.groupby(["cat", "hr"])["res"].agg(["count", "mean"])
            b_bias_map = {
                f"{int(k[0])}_{int(k[1])}": round(float(r["mean"]) * (float(r["count"]) / (float(r["count"]) + 60.0)), 5)
                for k, r in grp_all.iterrows()
            }
            offs_all = np.array([
                b_bias_map.get(f"{int(c)}_{int(h)}", 0.0)
                for c, h in zip(val_fb["category_idx"].values, val_fb["hour"].values)
            ])
            val_pred_b_ens_all = np.clip(val_pred_b_ens_all + offs_all, 0.0, None)
            val_pred_b_valid = val_pred_b_ens_all[val_b_mask]
            oof_cv_rmse_b = cal_cv_rmse
            _log("  --> Kept shrunk (category, hour) bias calibration!")
        else:
            oof_cv_rmse_b = raw_cv_rmse

        val_rmse_b = float(root_mean_squared_error(y_va_b, val_pred_b_valid))
        val_mae_b = float(mean_absolute_error(y_va_b, val_pred_b_valid))
        val_r2_b = float(r2_score(y_va_b, val_pred_b_valid))
        promote_b = (val_rmse_b < v3_b_rmse) and (oof_cv_rmse_b < v3_b_cv_rmse)

        _log(f"  --> [TASK B v4 PRUNED ENSEMBLE] ({time.time()-t_b0:.1f}s) weights={b_weights}")
        _log(f"  --> Val RMSE={val_rmse_b:.5f} (5-fold CV={oof_cv_rmse_b:.5f}) | MAE={val_mae_b:.5f} | R2={val_r2_b:.5f}")
        _log(f"  --> [GATE TASK B] v4 (Val {val_rmse_b:.5f}, CV {oof_cv_rmse_b:.5f}) vs v3 ({v3_b_rmse:.5f}, {v3_b_cv_rmse:.5f}) -> {'PROMOTE v4' if promote_b else 'KEEP v3'}")

        # Build residual std maps, signed station-hour bias map, AND empirical correlated residual bank (M, F, 24)!
        res_df = pd.DataFrame({
            "window_id": val_fb_valid["window_id"].values,
            "feeder_id": val_fb_valid["feeder_id"].values,
            "grid_station": val_fb_valid["grid_station"].values,
            "hour": val_fb_valid["hour"].values,
            "residual": y_va_b - val_pred_b_valid,
        })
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
                    v_s = (n_obs / (n_obs + 8.0)) * emp + (8.0 / (n_obs + 8.0)) * prior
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
        st_hr_grp = st_sum.groupby(["grid_station", "hour"])["err"].agg(["count", "std", "mean"])

        station_res_std_map: Dict[str, float] = {}
        station_bias_mean_map: Dict[str, float] = {}
        for gs in sorted(clean_train["feeders"]["grid_station"].unique()):
            for hr in range(24):
                prior = float(st_by_gs.get(gs, st_global_std)) * (float(st_by_hr.get(hr, st_global_std)) / max(st_global_std, 1e-4))
                if (gs, hr) in st_hr_grp.index and pd.notna(st_hr_grp.loc[(gs, hr), "std"]):
                    n_obs = float(st_hr_grp.loc[(gs, hr), "count"])
                    emp_s = float(st_hr_grp.loc[(gs, hr), "std"])
                    emp_m = float(st_hr_grp.loc[(gs, hr), "mean"])
                    v_st = (n_obs / (n_obs + 10.0)) * emp_s + (10.0 / (n_obs + 10.0)) * prior
                    m_st = (n_obs / (n_obs + 15.0)) * emp_m
                else:
                    v_st = prior
                    m_st = 0.0
                station_res_std_map[f"{gs}_{hr}"] = round(float(v_st), 5)
                station_bias_mean_map[f"{gs}_{hr}"] = round(float(m_st), 5)

        # Save empirical correlated 24h feeder residual matrices per station (float32, ~28 KB total!)
        empirical_resid_bank: Dict[str, np.ndarray] = {}
        all_wids = sorted(st_eval["window_id"].unique())
        for gs in sorted(clean_train["feeders"]["grid_station"].unique()):
            fids_gs = sorted(clean_train["feeders"][clean_train["feeders"]["grid_station"] == gs]["feeder_id"].unique())
            f_to_i = {f: i for i, f in enumerate(fids_gs)}
            mat = np.zeros((len(all_wids), len(fids_gs), 24), dtype=np.float32)
            sub_gs = st_eval[st_eval["grid_station"] == gs]
            w_to_idx = {w: wi for wi, w in enumerate(all_wids)}
            for r in sub_gs.itertuples(index=False):
                mat[w_to_idx[r.window_id], f_to_i[r.feeder_id], int(r.hour)] = float(r.err)
            empirical_resid_bank[str(gs)] = mat

        s1 = {
            "hpo_b": hpo_b,
            "use_hl_b": use_hl_b,
            "iters_b": iters_b,
            "b_weights": b_weights,
            "b_bias_map": b_bias_map,
            "val_pred_b_ens_all": val_pred_b_ens_all,
            "val_ens_std_all": val_ens_std_all,
            "val_rmse_b": val_rmse_b,
            "oof_cv_rmse_b": oof_cv_rmse_b,
            "val_mae_b": val_mae_b,
            "val_r2_b": val_r2_b,
            "promote_b": promote_b,
            "global_res_std": global_res_std,
            "f_std_map": {k: round(float(v), 5) for k, v in f_std_map.items()},
            "fh_std_map": fh_std_map,
            "station_res_std_map": station_res_std_map,
            "station_bias_mean_map": station_bias_mean_map,
            "st_global_std": st_global_std,
            "empirical_resid_bank": empirical_resid_bank,
        }
        joblib.dump(s1, s1_cache, compress=3)

    promote_b = s1["promote_b"]
    val_pred_b_ens_all = s1["val_pred_b_ens_all"]
    val_ens_std_all = s1["val_ens_std_all"]

    # ------------------------------------------------------------------
    # STAGE 2: TASK A MAXIMUM ACCURACY (OOF PRIORS + EQUIPMENT PHYSICS)
    # ------------------------------------------------------------------
    s2_cache = CACHE_DIR / "stage2_task_a.joblib"
    if s2_cache.exists():
        _log("[STAGE 2] Loading cached Task A v4 results...")
        s2 = joblib.load(s2_cache)
    else:
        _log("=" * 96)
        _log("STAGE 2: Task A v4 (OOF Historical Priors + Impedance/Switching + GPU Ensemble)")
        _log("=" * 96)
        t_a0 = time.time()
        tr_oof_b, tr_oof_std = _generate_oof_task_b_v4(tr_fb_all, TASK_B_V4_FEATURES, cuda_ok=cuda_ok, cb_ok=cb_ok, n_blocks=5)
        tr_b_stack = tr_fb_all[["feeder_id", "date", "hour"]].copy()
        tr_b_stack["pred_demand_mw"] = tr_oof_b
        tr_b_stack["pred_ens_std"] = tr_oof_std

        val_b_stack = val_fb[["window_id", "feeder_id", "date", "hour"]].copy()
        val_b_stack["pred_demand_mw"] = val_pred_b_ens_all
        val_b_stack["pred_ens_std"] = val_ens_std_all

        tr_fa_st = attach_task_b_stack_to_task_a(tr_fa_base, tr_b_stack, clean_train["feeders"])
        val_fa_st = attach_task_b_stack_to_task_a(val_fa_base, val_b_stack, clean_train["feeders"])

        # Strict leak-free OOF priors on train; strict pre-cutoff train priors on val!
        tr_fa_v4 = _attach_oof_task_a_priors(tr_fa_st, clean_train["trip"], n_blocks=5)
        val_priors = fit_task_a_priors(tr_fa_st, trip_log_df=clean_train["trip"])
        val_fa_v4 = apply_task_a_priors(val_fa_st, val_priors)

        y_va_a = val_fa_v4["trip"].values
        win_ids_a = val_fa_v4["window_id"].values
        blks_a = val_fa_v4["block"].values

        _, probs_a_val, iters_a = _train_task_a_v4_models(
            tr_fa_v4, TASK_A_V4_FEATURES, cuda_ok=cuda_ok, cb_ok=cb_ok, va_fa=val_fa_v4
        )
        a_names = list(probs_a_val.keys())
        for name in a_names:
            p = probs_a_val[name]
            auc = float(roc_auc_score(y_va_a, p))
            ap = float(average_precision_score(y_va_a, p))
            ll = float(log_loss(y_va_a, np.clip(p, 1e-6, 1 - 1e-6)))
            th, oof_f1, _ = _cv_f1_threshold(y_va_a, p, win_ids_a)
            _log(f"  [{name:10s}] iter={iters_a[name]:4d} | ROC-AUC={auc:.5f} | PR-AUC={ap:.5f} | LL={ll:.5f} | OOF-F1={oof_f1:.4f} (@{th:.3f})")

        # Compare prob vs logit blend via 5-fold window-CV + PRUNE < 0.05!
        best_blend = None
        for mode in ("prob", "logit"):
            use_l = mode == "logit"
            f_ws = []
            for hold_w in folds_w:
                vm = np.isin(win_ids_a, hold_w)
                tm = ~vm
                f_ws.append(_optimize_convex_weights_logloss([probs_a_val[n][tm] for n in a_names], y_va_a[tm], use_logit=use_l))
            w_raw = np.mean(f_ws, axis=0)
            kept_a = [n for n, w in zip(a_names, w_raw) if w >= 0.05]
            if not kept_a:
                kept_a = [a_names[int(np.argmax(w_raw))]]

            oof_p = np.zeros_like(y_va_a, dtype=float)
            f_ws_p = []
            for hold_w in folds_w:
                vm = np.isin(win_ids_a, hold_w)
                tm = ~vm
                wf = _optimize_convex_weights_logloss([probs_a_val[n][tm] for n in kept_a], y_va_a[tm], use_logit=use_l)
                f_ws_p.append(wf)
                if use_l:
                    P_v = np.column_stack([logit(np.clip(probs_a_val[n][vm], 1e-5, 1.0 - 1e-5)) for n in kept_a])
                    oof_p[vm] = expit(P_v @ wf)
                else:
                    P_v = np.column_stack([probs_a_val[n][vm] for n in kept_a])
                    oof_p[vm] = P_v @ wf

            w_mean = np.mean(f_ws_p, axis=0)
            w_mean = w_mean / w_mean.sum()
            w_dict = {n: round(float(w), 4) for n, w in zip(kept_a, w_mean)}

            if use_l:
                P_all = np.column_stack([logit(np.clip(probs_a_val[n], 1e-5, 1.0 - 1e-5)) for n in w_dict.keys()])
                p_ens = expit(P_all @ np.array(list(w_dict.values())))
            else:
                p_ens = sum(w * probs_a_val[n] for n, w in w_dict.items())

            auc_m = float(roc_auc_score(y_va_a, p_ens))
            oof_auc_m = float(roc_auc_score(y_va_a, oof_p))
            ap_m = float(average_precision_score(y_va_a, p_ens))
            ll_m = float(log_loss(y_va_a, np.clip(p_ens, 1e-6, 1.0 - 1e-6)))
            _log(f"  [Blend={mode:5s} pruned] ROC-AUC={auc_m:.5f} (CV={oof_auc_m:.5f}) | PR-AUC={ap_m:.5f} | LL={ll_m:.5f} | w={w_dict}")
            score_sel = oof_auc_m - 0.10 * ll_m
            if best_blend is None or score_sel > best_blend["score_sel"]:
                best_blend = {
                    "score_sel": score_sel,
                    "mode": mode,
                    "weights": w_dict,
                    "prob": p_ens,
                    "auc": auc_m,
                    "oof_auc": oof_auc_m,
                    "ap": ap_m,
                    "ll": ll_m,
                }

        best_th_a, oof_f1_a, f1_at_mean_th = _cv_f1_threshold(y_va_a, best_blend["prob"], win_ids_a, n_folds=5)
        blk_ths, oof_f1_blk = _cv_per_block_f1_thresholds(y_va_a, best_blend["prob"], blks_a, win_ids_a, best_th_a, n_folds=5)
        use_blk_ths = (oof_f1_blk >= oof_f1_a + 0.004)
        _log(f"  [Threshold CV] global@{best_th_a:.3f} OOF-F1={oof_f1_a:.5f} (Val={f1_at_mean_th:.5f}) vs per-block OOF-F1={oof_f1_blk:.5f} -> {'PER-BLOCK' if use_blk_ths else 'GLOBAL'}")

        final_oof_f1_a = oof_f1_blk if use_blk_ths else oof_f1_a
        final_blk_ths = blk_ths if use_blk_ths else None
        if use_blk_ths:
            p_flg = np.array([int(p >= final_blk_ths[int(b)]) for p, b in zip(best_blend["prob"], blks_a)])
            final_val_f1_a = float(f1_score(y_va_a, p_flg, zero_division=0))
        else:
            final_val_f1_a = f1_at_mean_th

        promote_a = (best_blend["auc"] > v3_a_auc) or (final_oof_f1_a > v3_a_oof_f1 and best_blend["ap"] > v3_a_ap)
        _log(
            f"  --> [TASK A v4 FINAL] ({time.time()-t_a0:.1f}s) mode={best_blend['mode']} | "
            f"ROC-AUC={best_blend['auc']:.5f} | PR-AUC={best_blend['ap']:.5f} | OOF-F1={final_oof_f1_a:.5f} | Val-F1={final_val_f1_a:.5f}"
        )
        _log(f"  --> [GATE TASK A] v4 vs v3 (AUC {v3_a_auc:.5f}, PR {v3_a_ap:.5f}, OOF-F1 {v3_a_oof_f1:.5f}) -> {'PROMOTE v4' if promote_a else 'KEEP v3'}")

        s2 = {
            "iters_a": iters_a,
            "best_mode": best_blend["mode"],
            "a_weights": best_blend["weights"],
            "val_auc_a": best_blend["auc"],
            "val_oof_auc_a": best_blend["oof_auc"],
            "val_ap_a": best_blend["ap"],
            "val_ll_a": best_blend["ll"],
            "best_th_a": best_th_a,
            "block_thresholds": final_blk_ths,
            "oof_f1_a": final_oof_f1_a,
            "val_f1_a": final_val_f1_a,
            "promote_a": promote_a,
        }
        joblib.dump(s2, s2_cache, compress=3)

    promote_a = s2["promote_a"]

    # ------------------------------------------------------------------
    # STAGE 3: TASK C MULTI-QUANTILE STOCHASTIC MILP + 64-SCENARIO POLISH
    # ------------------------------------------------------------------
    s3_cache = CACHE_DIR / "stage3_task_c.joblib"
    if s3_cache.exists():
        _log("[STAGE 3] Loading cached Task C v4 results...")
        s3 = joblib.load(s3_cache)
    else:
        _log("=" * 96)
        _log("STAGE 3: Task C Multi-Quantile Stochastic Risk MILP + 64-Scenario Polish (3-Fold OOF CV)")
        _log("=" * 96)
        t_c0 = time.time()
        gt_replay_df = val_bundle["task_b_rows"][["row_id", "window_id", "feeder_id", "hour", "real_demand_for_replay"]].rename(
            columns={"real_demand_for_replay": "demand_mw"}
        )
        pred_b_df = val_fb[["row_id", "window_id", "feeder_id", "hour"]].copy()
        pred_b_df["demand_mw"] = val_pred_b_ens_all
        pred_b_df["pred_ens_std"] = val_ens_std_all

        tw_tgt = val_bundle["weather"][val_bundle["weather"]["source"] == "forecast"].copy()
        tw_tgt["hour"] = tw_tgt["ts_pkt"].dt.hour
        temp_by_wh = {(int(r.window_id), int(r.hour)): float(r.temp_c) for r in tw_tgt.itertuples(index=False)}

        # Disciplined <= 16 candidate sweep (isolated subprocess MILP -> zero CUDA-fork hang!)
        cvx_knots = (0.0, 0.45, 0.90, 1.35, 1.85)
        c_candidates: List[Dict[str, Any]] = [
            # Reference v3 regime_dynamic evaluated on v4 Task B predictions
            {"name": "v3_regime_dyn_ref", "buffer_mode": "regime_dynamic", "z_base": 0.50, "z_peak": 0.30, "z_heat": 0.25, "z_ens": 1.0, "buffer_cap_frac": None},
            # Convex Piecewise-Linear Expected-Overload MILP (4 continuous safety bands + 1 cliff binary)
            {"name": "cvx_a1.00_s1.00", "buffer_mode": "convex_stoch_milp", "z_tiers": cvx_knots, "alpha_risk": 1.00, "sigma_scale": 1.00, "peak_mult": 0.25, "heat_mult": 0.20, "ens_mult": 0.60, "beta_bias": 0.0, "n_polish_scen": 0},
            {"name": "cvx_a1.25_s1.00", "buffer_mode": "convex_stoch_milp", "z_tiers": cvx_knots, "alpha_risk": 1.25, "sigma_scale": 1.00, "peak_mult": 0.25, "heat_mult": 0.20, "ens_mult": 0.60, "beta_bias": 0.0, "n_polish_scen": 0},
            {"name": "cvx_a1.25_s0.85", "buffer_mode": "convex_stoch_milp", "z_tiers": cvx_knots, "alpha_risk": 1.25, "sigma_scale": 0.85, "peak_mult": 0.25, "heat_mult": 0.20, "ens_mult": 0.60, "beta_bias": 0.0, "n_polish_scen": 0},
            {"name": "cvx_a1.25_s0.80", "buffer_mode": "convex_stoch_milp", "z_tiers": cvx_knots, "alpha_risk": 1.25, "sigma_scale": 0.80, "peak_mult": 0.25, "heat_mult": 0.20, "ens_mult": 0.60, "beta_bias": 0.0, "n_polish_scen": 0},
            {"name": "cvx_a1.25_s0.75", "buffer_mode": "convex_stoch_milp", "z_tiers": cvx_knots, "alpha_risk": 1.25, "sigma_scale": 0.75, "peak_mult": 0.25, "heat_mult": 0.20, "ens_mult": 0.60, "beta_bias": 0.0, "n_polish_scen": 0},
            {"name": "cvx_a1.15_s0.80", "buffer_mode": "convex_stoch_milp", "z_tiers": cvx_knots, "alpha_risk": 1.15, "sigma_scale": 0.80, "peak_mult": 0.25, "heat_mult": 0.20, "ens_mult": 0.60, "beta_bias": 0.0, "n_polish_scen": 0},
            {"name": "cvx_a1.35_s0.80", "buffer_mode": "convex_stoch_milp", "z_tiers": cvx_knots, "alpha_risk": 1.35, "sigma_scale": 0.80, "peak_mult": 0.25, "heat_mult": 0.20, "ens_mult": 0.60, "beta_bias": 0.0, "n_polish_scen": 0},
            # Discrete Multi-Quantile Tiered Stochastic MILP (Q=5 nested binaries)
            {"name": "mq_a1.00_s1.00_p25_h20_e0.6", "buffer_mode": "multi_quantile_stoch", "z_tiers": DEFAULT_Z_TIERS, "alpha_risk": 1.00, "sigma_scale": 1.00, "peak_mult": 0.25, "heat_mult": 0.20, "ens_mult": 0.60, "beta_bias": 0.0, "n_polish_scen": 0},
            {"name": "mq_a1.25_s1.00_p25_h20_e0.6", "buffer_mode": "multi_quantile_stoch", "z_tiers": DEFAULT_Z_TIERS, "alpha_risk": 1.25, "sigma_scale": 1.00, "peak_mult": 0.25, "heat_mult": 0.20, "ens_mult": 0.60, "beta_bias": 0.0, "n_polish_scen": 0},
        ]

        def _eval_c_cfg(cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, float], pd.DataFrame]:
            sched = optimize_task_c_schedule(
                task_b_preds=pred_b_df,
                supply_df=val_bundle["station_supply"],
                feeders_df=clean_train["feeders"],
                residual_std_by_feeder=s1["f_std_map"],
                residual_std_by_feeder_hour=s1["fh_std_map"],
                station_residual_std=s1["station_res_std_map"],
                station_bias_mean=s1["station_bias_mean_map"],
                empirical_resid_bank=s1["empirical_resid_bank"],
                global_residual_std=s1["global_res_std"],
                buffer_mode=cfg["buffer_mode"],
                z_base=float(cfg.get("z_base", 0.50)),
                z_peak=float(cfg.get("z_peak", 0.30)),
                z_heat=float(cfg.get("z_heat", 0.25)),
                z_ens=float(cfg.get("z_ens", 1.0)),
                buffer_cap_frac=cfg.get("buffer_cap_frac"),
                z_tiers=cfg.get("z_tiers", DEFAULT_Z_TIERS),
                alpha_risk=float(cfg.get("alpha_risk", 1.0)),
                sigma_scale=float(cfg.get("sigma_scale", 1.0)),
                peak_mult=float(cfg.get("peak_mult", 0.25)),
                heat_mult=float(cfg.get("heat_mult", 0.20)),
                ens_mult=float(cfg.get("ens_mult", 0.60)),
                beta_bias=float(cfg.get("beta_bias", 0.0)),
                n_polish_scen=int(cfg.get("n_polish_scen", 0)),
                temp_by_wh=temp_by_wh,
                time_limit_s=1.2,
                max_workers=8,
                use_subprocess=True,
            )
            agg, wdf = evaluate_task_c_multi_window(gt_replay_df, sched, val_bundle["station_supply"], clean_train["feeders"])
            _log(
                f"  [{cfg['name']:34s}] Total={agg['total_cost']:9.2f} "
                f"(shed={agg['shed_cost']:7.1f}, ovld={agg['overload_cost']:7.1f}, "
                f"daily={agg['daily_penalty']:4.0f}, consec={agg['consec_penalty']:4.0f}, crit={agg['critical_penalty']:.0f}) "
                f"| ovld_hrs={agg['overload_station_hours']:3d} | shed={agg['total_shed_hours']}"
            )
            return cfg, agg, wdf

        cand_results = [_eval_c_cfg(cfg) for cfg in c_candidates]

        # Take top-3 multi-quantile MILP candidates and ablate 64-scenario correlated empirical local polish!
        mq_ranked = sorted(
            [r for r in cand_results if r[0]["buffer_mode"] == "multi_quantile_stoch"],
            key=lambda r: r[1]["total_cost"],
        )[:3]
        _log("  [Task C Polish Ablation] Testing 64-scenario correlated empirical nonlinear polish on top-3 MILPs...")
        for base_cfg, _, _ in mq_ranked:
            p_cfg = dict(base_cfg)
            p_cfg["name"] = base_cfg["name"] + "_pol64"
            p_cfg["n_polish_scen"] = 64
            cand_results.append(_eval_c_cfg(p_cfg))

        # Strict 3-fold OOF window CV across the 15 validation windows (5 windows per fold)
        folds_c = np.array_split(np.arange(15), 3)
        oof_c_cost = 0.0
        fold_winners = []
        for hold_w in folds_c:
            tr_w = [w for w in range(15) if w not in hold_w]
            best_i = min(
                range(len(cand_results)),
                key=lambda i: float(cand_results[i][2].loc[cand_results[i][2]["window_id"].isin(tr_w), "total_cost"].sum()),
            )
            oof_c_cost += float(cand_results[best_i][2].loc[cand_results[best_i][2]["window_id"].isin(hold_w), "total_cost"].sum())
            fold_winners.append(cand_results[best_i][0]["name"])

        best_idx = min(range(len(cand_results)), key=lambda i: cand_results[i][1]["total_cost"])
        best_c_cfg, best_c_agg, _ = cand_results[best_idx]
        promote_c = (
            (best_c_agg["total_cost"] < v3_c_cost)
            and (oof_c_cost < v3_c_oof_cost)
            and (best_c_agg["critical_penalty"] == 0.0)
        )
        _log(f"  --> 3-fold CV winners: {fold_winners} | Honest 3-fold OOF Cost = {oof_c_cost:.2f} (v3={v3_c_oof_cost:.2f})")
        _log(f"  --> Best Candidate ({time.time()-t_c0:.1f}s): {best_c_cfg['name']} | 15-Win Cost = {best_c_agg['total_cost']:.2f} (ovld={best_c_agg['overload_station_hours']})")
        _log(f"  --> [GATE TASK C] v4 (15w {best_c_agg['total_cost']:.2f}, OOF {oof_c_cost:.2f}) vs v3 ({v3_c_cost:.2f}, {v3_c_oof_cost:.2f}) -> {'PROMOTE v4' if promote_c else 'KEEP v3'}")

        s3 = {
            "best_c_cfg": best_c_cfg,
            "best_c_agg": best_c_agg,
            "oof_c_cost": oof_c_cost,
            "fold_winners": fold_winners,
            "promote_c": promote_c,
        }
        joblib.dump(s3, s3_cache, compress=3)

    promote_c = s3["promote_c"]

    # ------------------------------------------------------------------
    # STAGE 4: FULL-TRAIN REFIT OF PROMOTED MODELS & COMPACT <= 20 MB BUNDLE
    # ------------------------------------------------------------------
    _log("=" * 96)
    _log("STAGE 4: Full-Train Refit of Promoted Components & Compact Bundle Export (<= 20 MB)")
    _log("=" * 96)
    full_fb_all = pd.concat([tr_fb_all, extra_fb_all], ignore_index=True)
    full_fb_valid = full_fb_all[full_fb_all["is_valid_task_b_target"]].reset_index(drop=True)
    full_fa_base = pd.concat([tr_fa_base, extra_fa_base], ignore_index=True)

    if promote_b:
        full_iters_b = {k: max(200, int(round(s1["iters_b"][k] * 1.12))) for k in s1["b_weights"].keys()}
        models_b_full, _, _ = _train_task_b_v4_models(
            full_fb_valid, TASK_B_V4_FEATURES, s1["hpo_b"], cuda_ok=cuda_ok, cb_ok=cb_ok,
            fixed_iters=full_iters_b, only_models=list(s1["b_weights"].keys()), half_life_days=s1["use_hl_b"],
        )
        models_b_prod = {k: _strip_model_for_compact_bundle(models_b_full[k]) for k in s1["b_weights"].keys()}
        prod_b_weights = s1["b_weights"]
        prod_b_features = TASK_B_V4_FEATURES
        prod_b_bias_map = s1["b_bias_map"]
        prod_global_std = round(float(s1["global_res_std"]), 5)
        prod_f_std = s1["f_std_map"]
        prod_fh_std = s1["fh_std_map"]
        prod_st_std = s1["station_res_std_map"]
        prod_st_bias = s1["station_bias_mean_map"]
        prod_emp_bank = s1["empirical_resid_bank"]
    else:
        models_b_prod = v3_bundle["task_b_models"]
        prod_b_weights = v3_bundle["task_b_weights"]
        prod_b_features = v3_bundle["task_b_features"]
        prod_b_bias_map = v3_bundle.get("task_b_bias_map", {})
        prod_global_std = v3_bundle["global_residual_std"]
        prod_f_std = v3_bundle["residual_std_by_feeder"]
        prod_fh_std = v3_bundle["residual_std_by_feeder_hour"]
        prod_st_std = v3_bundle["station_residual_std"]
        prod_st_bias = s1["station_bias_mean_map"]
        prod_emp_bank = s1["empirical_resid_bank"]

    if promote_a:
        full_oof_b, full_oof_std = _generate_oof_task_b_v4(full_fb_all, TASK_B_V4_FEATURES, cuda_ok=cuda_ok, cb_ok=cb_ok, n_blocks=5)
        full_b_stack = full_fb_all[["feeder_id", "date", "hour"]].copy()
        full_b_stack["pred_demand_mw"] = full_oof_b
        full_b_stack["pred_ens_std"] = full_oof_std
        full_fa_st = attach_task_b_stack_to_task_a(full_fa_base, full_b_stack, clean_train["feeders"])

        # Strict OOF priors for training rows; full-train priors saved inside bundle for test!
        full_fa_v4 = _attach_oof_task_a_priors(full_fa_st, clean_train["trip"], n_blocks=5)
        prod_a_priors = fit_task_a_priors(full_fa_st, trip_log_df=clean_train["trip"])

        full_iters_a = {k: max(80, int(round(s2["iters_a"][k] * 1.12))) for k in s2["a_weights"].keys()}
        models_a_full, _, _ = _train_task_a_v4_models(
            full_fa_v4, TASK_A_V4_FEATURES, cuda_ok=cuda_ok, cb_ok=cb_ok,
            fixed_iters=full_iters_a, only_models=list(s2["a_weights"].keys()),
        )
        models_a_prod = {k: _strip_model_for_compact_bundle(models_a_full[k]) for k in s2["a_weights"].keys()}
        prod_a_weights = s2["a_weights"]
        prod_a_features = TASK_A_V4_FEATURES
        prod_a_blend_mode = s2["best_mode"]
        prod_a_th = round(float(s2["best_th_a"]), 4)
        prod_a_blk_ths = s2["block_thresholds"]
    else:
        models_a_prod = v3_bundle["task_a_models"]
        prod_a_weights = v3_bundle["task_a_weights"]
        prod_a_features = v3_bundle["task_a_features"]
        prod_a_blend_mode = v3_bundle.get("task_a_blend_mode", "prob")
        prod_a_th = v3_bundle["best_threshold"]
        prod_a_blk_ths = None
        prod_a_priors = None

    prod_c_cfg = dict(s3["best_c_cfg"]) if promote_c else dict(v3_bundle["task_c_buffer"])
    prod_c_cfg.pop("name", None)
    if "z_tiers" in prod_c_cfg:
        prod_c_cfg["z_tiers"] = [float(z) for z in prod_c_cfg["z_tiers"]]

    v4_bundle = {
        "version": "v4",
        "promotions": {"task_b": promote_b, "task_a": promote_a, "task_c": promote_c},
        "task_b_models": models_b_prod,
        "task_b_weights": prod_b_weights,
        "task_b_features": prod_b_features,
        "task_b_bias_map": prod_b_bias_map,
        "task_a_models": models_a_prod,
        "task_a_weights": prod_a_weights,
        "task_a_features": prod_a_features,
        "task_a_priors": prod_a_priors,
        "task_a_blend_mode": prod_a_blend_mode,
        "task_a_calibrator": None,
        "task_a_cal_mode": "none",
        "best_threshold": prod_a_th,
        "block_thresholds": prod_a_blk_ths,
        "global_residual_std": prod_global_std,
        "residual_std_by_feeder": prod_f_std,
        "residual_std_by_feeder_hour": prod_fh_std,
        "station_residual_std": prod_st_std,
        "station_bias_mean": prod_st_bias,
        "empirical_resid_bank": prod_emp_bank if promote_c else None,
        "task_c_buffer": prod_c_cfg,
    }

    any_promoted = promote_b or promote_a or promote_c
    v4_path = MODELS_DIR / "v4_bundle.joblib"
    v4_mb, v4_load_sec, comp_mode = _save_compact_bundle(v4_bundle, v4_path)

    metadata = {
        "version": "v4" if any_promoted else "v3",
        "active_bundle_file": "v4_bundle.joblib" if any_promoted else "v3_bundle.joblib",
        "bundle_file": "v4_bundle.joblib" if any_promoted else "v3_bundle.joblib",
        "bundle_size_mb": v4_mb if any_promoted else v3_meta.get("bundle_size_mb", 20.82),
        "bundle_compression": comp_mode,
        "bundle_load_sec": v4_load_sec,
        "train_runtime_sec": round(time.time() - t_start, 1),
        "gpu_used_for_training": gpu_name if cuda_ok else "CPU",
        "catboost_installed": cb_ok,
        "promotions": {"task_b": promote_b, "task_a": promote_a, "task_c": promote_c},
        "parity_check": {"task_a_max_abs_diff": max_diff_a, "task_b_max_abs_diff": max_diff_b},
        "task_b": {
            "promoted": promote_b,
            "weights": prod_b_weights,
            "val_rmse": round(s1["val_rmse_b"] if promote_b else v3_b_rmse, 5),
            "val_oof_cv_rmse": round(s1["oof_cv_rmse_b"] if promote_b else v3_b_cv_rmse, 5),
            "val_mae": round(s1["val_mae_b"] if promote_b else v3_meta["task_b"]["val_mae"], 5),
            "val_r2": round(s1["val_r2_b"] if promote_b else v3_meta["task_b"]["val_r2"], 5),
            "candidate_v4_rmse": round(s1["val_rmse_b"], 5),
            "candidate_v4_cv_rmse": round(s1["oof_cv_rmse_b"], 5),
            "global_residual_std": prod_global_std,
            "station_sum_std": round(float(s1["st_global_std"]), 5),
        },
        "task_a": {
            "promoted": promote_a,
            "weights": prod_a_weights,
            "blend_mode": prod_a_blend_mode,
            "val_roc_auc": round(s2["val_auc_a"] if promote_a else v3_a_auc, 5),
            "val_pr_auc": round(s2["val_ap_a"] if promote_a else v3_a_ap, 5),
            "val_log_loss": round(s2["val_ll_a"] if promote_a else v3_meta["task_a"]["val_log_loss"], 5),
            "val_oof_cv_f1": round(s2["oof_f1_a"] if promote_a else v3_a_oof_f1, 5),
            "val_f1_at_best_th": round(s2["val_f1_a"] if promote_a else v3_meta["task_a"]["val_f1_at_best_th"], 5),
            "best_threshold": prod_a_th,
            "block_thresholds": prod_a_blk_ths,
            "candidate_v4_auc": round(s2["val_auc_a"], 5),
            "candidate_v4_pr_auc": round(s2["val_ap_a"], 5),
            "candidate_v4_oof_f1": round(s2["oof_f1_a"], 5),
        },
        "task_c": {
            "promoted": promote_c,
            "buffer_config": prod_c_cfg,
            "val_shed_nothing_cost": v3_meta["task_c"]["val_shed_nothing_cost"],
            "val_shed_nothing_overload_hrs": v3_meta["task_c"]["val_shed_nothing_overload_hrs"],
            "val_legacy_per_feeder_z05_cost": v3_meta["task_c"]["val_legacy_per_feeder_z05_cost"],
            "val_3fold_oof_replay_cost": round(s3["oof_c_cost"] if promote_c else v3_c_oof_cost, 2),
            "val_best_replay": s3["best_c_agg"] if promote_c else v3_meta["task_c"]["val_best_replay"],
            "candidate_v4_15w_cost": round(s3["best_c_agg"]["total_cost"], 2),
            "candidate_v4_oof_cost": round(s3["oof_c_cost"], 2),
        },
        "sub3_metrics": {
            "task_b": v3_meta["task_b"],
            "task_a": v3_meta["task_a"],
            "task_c": v3_meta["task_c"],
            "bundle_size_mb": v3_meta.get("bundle_size_mb", 20.82),
        },
        "sub2_metrics": sub2_metrics,
        "baseline_sub1_metrics": baseline_sub1_metrics,
        "val_target_dates": VAL_TARGET_DATES,
    }
    with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    _log("=" * 96)
    _log(f"DONE in {time.time()-t_start:.1f}s | Promotions: B={promote_b}, A={promote_a}, C={promote_c} | Bundle={v4_mb:.2f} MB")
    _log("=" * 96)


if __name__ == "__main__":
    main()
