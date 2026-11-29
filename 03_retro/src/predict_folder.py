"""
Technoverse 5.0 "FEEDER-24" — Hybrid CPU + GPU Folder Inference & Strict Validator.

Exposes reusable API for both CLI and Streamlit Control Room MVP:
  - detect_hardware()
  - load_bundle(models_dir)
  - run_inference_folder(input_dir, bundle, root_data_dir=None, progress_callback=None)
  - validate_submissions_dfs(sub_a, sub_b, sub_c, data_bundle)

Hybrid Execution:
  - XGBoost: automatic CUDA detection + warning-free `xgb.DMatrix` device routing
    (benchmarks CUDA vs multi-core CPU once on load and picks the fastest path
    with zero mismatched-device fallback warnings).
  - LightGBM: multi-core CPU inference (`n_jobs=-1`).
  - Task C HiGHS MILP: multi-threaded `ThreadPoolExecutor` across independent
    (window_id, grid_station) station-days (GIL-free C++ HiGHS, Streamlit-safe).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
DEFAULT_MODELS_DIR = PROJECT_DIR / "models"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scipy.special import expit, logit

from cleaning import load_and_clean_test_folder
from features import apply_task_a_priors, attach_task_b_stack_to_task_a, build_features_from_windows
from optimize_c import DEFAULT_Z_TIERS, optimize_task_c_schedule
from replay_task_c import CLPU_MAX_K, CLPU_RATE, evaluate_task_c_multi_window


def detect_hardware() -> Dict[str, Any]:
    """
    Detect CUDA GPU and CPU thread counts cleanly without importing heavy PyTorch
    DLLs inside Streamlit worker threads (avoids Windows torch/Streamlit watcher crashes
    and saves ~2.5s startup latency). Falls back to torch.cuda only if nvidia-smi is absent.
    """
    import subprocess

    cpu_count = int(os.cpu_count() or 4)
    cuda_available = False
    gpu_name = "CPU Fallback"

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        if out:
            gpu_name = out.splitlines()[0].strip()
            cuda_available = True
    except Exception:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                gpu_name = str(torch.cuda.get_device_name(0))
        except Exception:
            cuda_available = False

    return {
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "cpu_count": cpu_count,
        "milp_workers": min(max(1, cpu_count // 2), 8),
    }


def _configure_and_benchmark_xgb(bundle: Dict[str, Any], hw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Configure LightGBM models for all CPU cores and benchmark XGBoost DMatrix
    inference on CUDA vs CPU (14,400 rows) to choose the fastest warning-free device.
    """
    cpu_threads = hw["cpu_count"]

    # Ensure LightGBM uses all CPU threads
    for key in ["task_b_models", "task_a_models"]:
        for m in bundle.get(key, {}).values():
            if hasattr(m, "set_params") and m.__class__.__name__.startswith("LGBM"):
                try:
                    m.set_params(n_jobs=-1)
                except Exception:
                    pass

    # Benchmark XGBoost on 14,400 synthetic rows.
    # On Windows, initializing XGBoost CUDA inside an ephemeral non-main thread
    # (such as Streamlit's ScriptRunner thread) can abort on thread teardown;
    # route non-main threads safely to multi-core CPU DMatrix (~55ms, zero warnings).
    import threading

    in_main_thread = threading.current_thread() is threading.main_thread()
    chosen_xgb_b = "cpu"
    chosen_xgb_a = "cpu"
    bench = {"xgb_b_cpu_ms": None, "xgb_b_cuda_ms": None}

    xgb_b = bundle.get("task_b_models", {}).get("xgb_resid") or next(
        (m for m in bundle.get("task_b_models", {}).values() if isinstance(m, xgb.XGBModel)),
        None,
    )
    if xgb_b is not None:
        fnames = bundle["task_b_features"]
        X_syn = pd.DataFrame(np.zeros((14400, len(fnames)), dtype=np.float32), columns=fnames)
        bst = xgb_b.get_booster()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bst.set_param({"device": "cpu", "nthread": cpu_threads})
            t0 = time.perf_counter()
            _ = bst.predict(xgb.DMatrix(X_syn))
            bench["xgb_b_cpu_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

            if hw["cuda_available"] and in_main_thread:
                try:
                    bst.set_param({"device": "cuda"})
                    _ = bst.predict(xgb.DMatrix(X_syn))  # warmup
                    t0 = time.perf_counter()
                    _ = bst.predict(xgb.DMatrix(X_syn))
                    bench["xgb_b_cuda_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                    if bench["xgb_b_cuda_ms"] < bench["xgb_b_cpu_ms"]:
                        chosen_xgb_b = "cuda"
                except Exception:
                    chosen_xgb_b = "cpu"

    # Set optimal warning-free booster device parameters
    for m in bundle.get("task_b_models", {}).values():
        if isinstance(m, xgb.XGBModel):
            bst = m.get_booster()
            if chosen_xgb_b == "cuda":
                bst.set_param({"device": "cuda"})
            else:
                bst.set_param({"device": "cpu", "nthread": cpu_threads})

    # Task A has 2,400 rows where CPU DMatrix (~9ms) has zero GPU transfer overhead
    for m in bundle.get("task_a_models", {}).values():
        if isinstance(m, xgb.XGBModel):
            m.get_booster().set_param({"device": chosen_xgb_a, "nthread": cpu_threads})

    hw["xgb_b_device"] = chosen_xgb_b
    hw["xgb_a_device"] = chosen_xgb_a
    hw["xgb_benchmark"] = bench
    return hw


def load_bundle(models_dir: Path | str = DEFAULT_MODELS_DIR) -> Dict[str, Any]:
    """Load saved production bundle (auto-prefers v4_bundle.joblib -> v3 -> v2)."""
    models_dir = Path(models_dir)
    meta_path = models_dir / "metadata.json"
    metadata = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    bundle_path = None
    active_name = metadata.get("active_bundle_file")
    if active_name and (models_dir / active_name).exists():
        bundle_path = models_dir / active_name
    else:
        for cand in ("v4_bundle.joblib", "v3_bundle.joblib", "v2_bundle.joblib"):
            if (models_dir / cand).exists():
                bundle_path = models_dir / cand
                break
    if bundle_path is None:
        raise FileNotFoundError(f"No saved bundle (v4/v3/v2) found in {models_dir}")

    bundle = joblib.load(bundle_path)

    hw = detect_hardware()
    hw = _configure_and_benchmark_xgb(bundle, hw)

    bundle["_hardware"] = hw
    bundle["_metadata"] = metadata
    bundle["_bundle_size_mb"] = round(bundle_path.stat().st_size / (1024 * 1024), 2)
    bundle["_bundle_file"] = bundle_path.name
    bundle["_models_dir"] = str(models_dir)
    return bundle


def _predict_xgb_dmatrix(model: xgb.XGBModel, X: pd.DataFrame) -> np.ndarray:
    """Warning-free XGBoost booster inference using explicit DMatrix."""
    dmat = xgb.DMatrix(X)
    return model.get_booster().predict(dmat)


def _predict_task_b_ensemble(bundle: Dict[str, Any], feat_b: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Return (ensemble_pred_mw, per_row_ensemble_std) supporting v2 & v3 model targets."""
    feats_b = bundle["task_b_features"]
    X = feat_b[feats_b]
    anc = feat_b["load_anchor"].values
    anc_med = feat_b["load_anchor_med"].values if "load_anchor_med" in feat_b.columns else anc
    cap = feat_b["capacity_mw"].values

    pred = np.zeros(len(feat_b), dtype=float)
    model_preds = []
    for name, w in bundle["task_b_weights"].items():
        if w <= 0:
            continue
        m = bundle["task_b_models"][name]
        raw_p = _predict_xgb_dmatrix(m, X) if isinstance(m, xgb.XGBModel) else m.predict(X)
        if "resid_capnorm" in name:
            p = np.clip(anc_med + raw_p * cap, 0.0, None)
        elif "capnorm" in name:
            p = np.clip(raw_p * cap, 0.0, None)
        elif "resid_med" in name:
            p = np.clip(anc_med + raw_p, 0.0, None)
        elif "resid" in name:
            p = np.clip(anc + raw_p, 0.0, None)
        elif "logratio" in name:
            lr_p = np.clip(raw_p, -3.0, 2.5)
            p = np.clip((np.clip(anc, 0.0, None) + 0.05) * np.exp(lr_p) - 0.05, 0.0, None)
        else:
            p = np.clip(raw_p, 0.0, None)
        model_preds.append(p)
        pred += float(w) * p

    b_bias_map = bundle.get("task_b_bias_map") or {}
    if b_bias_map and "category_idx" in feat_b.columns:
        offs = np.array(
            [
                float(b_bias_map.get(f"{int(c)}_{int(h)}", 0.0))
                for c, h in zip(feat_b["category_idx"].values, feat_b["hour"].values)
            ],
            dtype=float,
        )
        pred = pred + offs

    ens_std = np.column_stack(model_preds).std(axis=1) if len(model_preds) > 1 else np.zeros(len(feat_b), dtype=float)
    return np.clip(pred, 0.0, None), ens_std


def _predict_task_a_ensemble(bundle: Dict[str, Any], feat_a: pd.DataFrame) -> np.ndarray:
    feats_a = bundle["task_a_features"]
    X = feat_a[feats_a]
    blend_mode = bundle.get("task_a_blend_mode", "prob")

    if blend_mode == "logit":
        acc = np.zeros(len(feat_a), dtype=float)
        for name, w in bundle["task_a_weights"].items():
            if w <= 0:
                continue
            m = bundle["task_a_models"][name]
            p = _predict_xgb_dmatrix(m, X) if isinstance(m, xgb.XGBModel) else m.predict_proba(X)[:, 1]
            acc += float(w) * logit(np.clip(p, 1e-5, 1.0 - 1e-5))
        prob = expit(acc)
    else:
        prob = np.zeros(len(feat_a), dtype=float)
        for name, w in bundle["task_a_weights"].items():
            if w <= 0:
                continue
            m = bundle["task_a_models"][name]
            p = _predict_xgb_dmatrix(m, X) if isinstance(m, xgb.XGBModel) else m.predict_proba(X)[:, 1]
            prob += float(w) * p

    prob = np.clip(prob, 1e-6, 1.0 - 1e-6)
    if bundle.get("task_a_cal_mode") == "platt" and bundle.get("task_a_calibrator") is not None:
        logits = np.log(prob / (1.0 - prob)).reshape(-1, 1)
        prob = bundle["task_a_calibrator"].predict_proba(logits)[:, 1]
    return np.clip(prob, 0.0, 1.0)


def compute_effective_post_shed_load(
    tb_ref: pd.DataFrame,
    sub_b: pd.DataFrame,
    sub_c: pd.DataFrame,
    feeders: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute exact per-(window_id, feeder_id, hour) post-shedding state:
      - demand_mw (unconstrained)
      - shed (0/1)
      - prev_k (consecutive shed streak before hour h, capped at 3)
      - pickup_mult (1 + 0.12*k when ON after shed, else 1.0)
      - is_pickup_surge (True when ON and prev_k >= 1)
      - effective_load_mw (0 if shed, else demand_mw * pickup_mult)
      - status_label ('Critical Locked', 'Shed', 'Pick-up Surge', 'ON')
    """
    fmeta = feeders[["feeder_id", "grid_station", "category", "critical", "capacity_mw", "priority_weight"]].drop_duplicates("feeder_id")
    df = (
        tb_ref[["row_id", "window_id", "feeder_id", "date", "hour"]]
        .merge(sub_b, on="row_id", how="inner")
        .merge(sub_c, on="row_id", how="inner")
        .merge(fmeta, on="feeder_id", how="left")
        .sort_values(["window_id", "feeder_id", "hour"])
        .reset_index(drop=True)
    )

    prev_k_arr = np.zeros(len(df), dtype=int)
    mult_arr = np.ones(len(df), dtype=float)
    eff_arr = np.zeros(len(df), dtype=float)
    status_arr = []

    for _, g in df.groupby(["window_id", "feeder_id"], sort=False):
        k = 0
        for idx, r in zip(g.index, g.itertuples(index=False)):
            shed = int(r.shed)
            crit = int(r.critical)
            d = float(r.demand_mw)
            if shed == 1 and crit == 0:
                prev_k_arr[idx] = k
                mult_arr[idx] = 0.0
                eff_arr[idx] = 0.0
                status_arr.append("Shed")
                k += 1
            else:
                pk = min(k, CLPU_MAX_K)
                m = 1.0 + CLPU_RATE * pk
                prev_k_arr[idx] = pk
                mult_arr[idx] = m
                eff_arr[idx] = d * m
                if crit == 1:
                    status_arr.append("Critical Locked")
                elif pk >= 1:
                    status_arr.append(f"Pick-up Surge (+{int(round(12 * pk))}%)")
                else:
                    status_arr.append("ON")
                k = 0

    df["prev_shed_k"] = prev_k_arr
    df["pickup_mult"] = mult_arr
    df["effective_load_mw"] = np.round(eff_arr, 4)
    df["is_pickup_surge"] = (df["shed"] == 0) & (df["prev_shed_k"] >= 1)
    df["status"] = status_arr
    return df


def validate_submissions_dfs(
    sub_a: pd.DataFrame,
    sub_b: pd.DataFrame,
    sub_c: pd.DataFrame,
    data_bundle: Dict[str, Any],
) -> Dict[str, Any]:
    """Run strict validation checks on submission DataFrames and return diagnostic report."""
    ta_ref = data_bundle["task_a_rows"]
    tb_ref = data_bundle["task_b_rows"]
    feeders = data_bundle["feeders"]
    crit_fids = set(feeders[feeders["critical"] == 1]["feeder_id"])

    assert list(sub_a.columns) == ["row_id", "trip_prob", "trip_flag"], f"Bad sub_a cols: {list(sub_a.columns)}"
    assert list(sub_b.columns) == ["row_id", "demand_mw"], f"Bad sub_b cols: {list(sub_b.columns)}"
    assert list(sub_c.columns) == ["row_id", "shed"], f"Bad sub_c cols: {list(sub_c.columns)}"

    assert len(sub_a) == len(ta_ref), f"sub_a length {len(sub_a)} != {len(ta_ref)}"
    assert len(sub_b) == len(tb_ref), f"sub_b length {len(sub_b)} != {len(tb_ref)}"
    assert len(sub_c) == len(tb_ref), f"sub_c length {len(sub_c)} != {len(tb_ref)}"
    assert np.array_equal(sub_a["row_id"].values, ta_ref["row_id"].values), "sub_a row_id mismatch!"
    assert np.array_equal(sub_b["row_id"].values, tb_ref["row_id"].values), "sub_b row_id mismatch!"
    assert np.array_equal(sub_c["row_id"].values, tb_ref["row_id"].values), "sub_c row_id mismatch!"

    for name, df in [("submission_a", sub_a), ("submission_b", sub_b), ("submission_c", sub_c)]:
        assert not df.isna().any().any(), f"{name} contains NaN!"
        num_vals = df.select_dtypes(include=[np.number]).values
        assert np.isfinite(num_vals).all(), f"{name} contains Inf!"

    assert (sub_a["trip_prob"] >= 0.0).all() and (sub_a["trip_prob"] <= 1.0).all(), "trip_prob out of [0,1]!"
    assert np.issubdtype(sub_a["trip_flag"].dtype, np.integer), f"trip_flag must be integer, got {sub_a['trip_flag'].dtype}"
    assert set(sub_a["trip_flag"].unique()).issubset({0, 1}), f"Invalid trip_flag: {sub_a['trip_flag'].unique()}"
    assert (sub_b["demand_mw"] >= 0.0).all(), "Negative demand_mw detected!"
    assert np.issubdtype(sub_c["shed"].dtype, np.integer), f"shed must be integer, got {sub_c['shed'].dtype}"
    assert set(sub_c["shed"].unique()).issubset({0, 1}), f"Invalid shed: {sub_c['shed'].unique()}"

    sc_m = tb_ref[["row_id", "window_id", "feeder_id", "hour"]].merge(sub_c, on="row_id", how="inner")
    crit_shed = int(sc_m[sc_m["feeder_id"].isin(crit_fids)]["shed"].sum())
    assert crit_shed == 0, f"CRITICAL VIOLATION: {crit_shed} critical feeder hours shed!"

    # Compute max daily & max consecutive shed hours per feeder
    daily_sheds = sc_m.groupby(["window_id", "feeder_id"])["shed"].sum()
    max_consec = 0
    for _, g in sc_m.sort_values(["window_id", "feeder_id", "hour"]).groupby(["window_id", "feeder_id"], sort=False):
        cur = 0
        for s in g["shed"].values:
            cur = cur + 1 if s == 1 else 0
            if cur > max_consec:
                max_consec = cur

    pred_dem_df = tb_ref[["row_id", "window_id", "feeder_id", "hour"]].merge(sub_b, on="row_id")
    agg_pred, _ = evaluate_task_c_multi_window(pred_dem_df, sc_m, data_bundle["station_supply"], feeders)
    shed_zero = sc_m.copy()
    shed_zero["shed"] = 0
    agg_zero, _ = evaluate_task_c_multi_window(pred_dem_df, shed_zero, data_bundle["station_supply"], feeders)

    return {
        "passed": True,
        "rows_a": int(len(sub_a)),
        "rows_b": int(len(sub_b)),
        "rows_c": int(len(sub_c)),
        "nans_total": 0,
        "critical_shed_hours": crit_shed,
        "total_shed_hours": int(sub_c["shed"].sum()),
        "max_daily_shed_per_feeder": int(daily_sheds.max()),
        "max_consec_shed_per_feeder": int(max_consec),
        "flagged_blocks": int(sub_a["trip_flag"].sum()),
        "flagged_rate_pct": round(100.0 * float(sub_a["trip_flag"].mean()), 2),
        "mean_trip_prob": round(float(sub_a["trip_prob"].mean()), 4),
        "mean_demand_mw": round(float(sub_b["demand_mw"].mean()), 3),
        "task_c_pred_cost": round(float(agg_pred["total_cost"]), 2),
        "task_c_pred_shed_cost": round(float(agg_pred["shed_cost"]), 2),
        "task_c_pred_ovld_cost": round(float(agg_pred["overload_cost"]), 2),
        "task_c_pred_daily_pen": round(float(agg_pred["daily_penalty"]), 2),
        "task_c_pred_consec_pen": round(float(agg_pred["consec_penalty"]), 2),
        "task_c_pred_ovld_hrs": int(agg_pred["overload_station_hours"]),
        "task_c_shed_nothing_cost": round(float(agg_zero["total_cost"]), 2),
        "task_c_shed_nothing_ovld_hrs": int(agg_zero["overload_station_hours"]),
    }


def run_inference_folder(
    input_dir: Path | str,
    bundle: Dict[str, Any],
    root_data_dir: Optional[Path | str] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """
    Run end-to-end leak-free inference on any folder matching data/test layout
    using a pre-loaded bundle (ZERO retraining, ZERO model reload overhead).
    """
    t_total = time.perf_counter()
    timings: Dict[str, float] = {}
    input_dir = Path(input_dir)

    def _notify(pct: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(pct, msg)

    # Stage 1: Cleaning
    _notify(0.10, "Stage 1/4: Cleaning meter readings, logs, weather & timezone alignment (+5h PKT)...")
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data_bundle = load_and_clean_test_folder(input_dir, root_data_dir=root_data_dir)
    timings["cleaning_sec"] = round(time.perf_counter() - t0, 2)

    # Stage 2: Feature engineering & Task B Forecast
    _notify(0.35, "Stage 2/4: Building 7-day window features & running Task B Demand Ensemble...")
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feat_a_base, feat_b = build_features_from_windows(data_bundle, build_a=True, build_b=True)
    feat_b = feat_b.sort_values("row_id").reset_index(drop=True)
    feat_a_base = feat_a_base.sort_values("row_id").reset_index(drop=True)
    timings["features_sec"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    demand_mw, ens_std = _predict_task_b_ensemble(bundle, feat_b)
    sub_b = pd.DataFrame(
        {
            "row_id": feat_b["row_id"].astype(np.int64),
            "demand_mw": np.round(demand_mw, 4),
        }
    )
    timings["task_b_sec"] = round(time.perf_counter() - t0, 2)

    # Stage 3: Task B -> Task A Stacking & Task A Trip Risk Ensemble
    _notify(0.60, "Stage 3/4: Stacking demand peaks & running Task A Trip Risk Ensemble...")
    t0 = time.perf_counter()
    tb_stack = feat_b[["window_id", "feeder_id", "date", "hour"]].copy()
    tb_stack["pred_demand_mw"] = demand_mw
    tb_stack["pred_ens_std"] = ens_std
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feat_a = attach_task_b_stack_to_task_a(feat_a_base, tb_stack, data_bundle["feeders"])
        if bundle.get("task_a_priors"):
            feat_a = apply_task_a_priors(feat_a, bundle["task_a_priors"])
    feat_a = feat_a.sort_values("row_id").reset_index(drop=True)

    trip_prob = _predict_task_a_ensemble(bundle, feat_a)
    best_th = float(bundle["best_threshold"])
    blk_ths = bundle.get("block_thresholds")
    if blk_ths:
        ths_vec = np.array([float(blk_ths.get(int(b), blk_ths.get(str(int(b)), best_th))) for b in feat_a["block"].values])
        trip_flag = (trip_prob >= ths_vec).astype(np.int64)
    else:
        trip_flag = (trip_prob >= best_th).astype(np.int64)
    sub_a = pd.DataFrame(
        {
            "row_id": feat_a["row_id"].astype(np.int64),
            "trip_prob": np.round(trip_prob, 6),
            "trip_flag": trip_flag,
        }
    )
    timings["task_a_sec"] = round(time.perf_counter() - t0, 2)

    # Stage 4: Parallel Multi-Core Task C MILP Optimization
    hw = bundle.get("_hardware", detect_hardware())
    n_workers = int(hw.get("milp_workers", 8))
    _notify(0.78, f"Stage 4/4: Solving Task C station-day MILPs in parallel ({n_workers} CPU workers)...")
    t0 = time.perf_counter()
    buf_cfg = bundle["task_c_buffer"]
    task_b_for_c = feat_b[["row_id", "window_id", "feeder_id", "hour"]].copy()
    task_b_for_c["demand_mw"] = demand_mw
    task_b_for_c["pred_ens_std"] = ens_std

    # Target-day hourly temperatures for regime-aware heatwave buffer
    tw_fc = data_bundle["weather"][data_bundle["weather"]["source"] == "forecast"].copy()
    if len(tw_fc) == 0:
        tw_fc = data_bundle["weather"].copy()
    tw_fc["hour"] = tw_fc["ts_pkt"].dt.hour
    temp_by_wh = {(int(r.window_id), int(r.hour)): float(r.temp_c) for r in tw_fc.itertuples(index=False)}

    sched_c = optimize_task_c_schedule(
        task_b_preds=task_b_for_c,
        supply_df=data_bundle["station_supply"],
        feeders_df=data_bundle["feeders"],
        residual_std_by_feeder=bundle["residual_std_by_feeder"],
        residual_std_by_feeder_hour=bundle["residual_std_by_feeder_hour"],
        station_residual_std=bundle["station_residual_std"],
        station_bias_mean=bundle.get("station_bias_mean"),
        empirical_resid_bank=bundle.get("empirical_resid_bank"),
        global_residual_std=float(bundle["global_residual_std"]),
        buffer_mode=buf_cfg["buffer_mode"],
        safety_z=float(buf_cfg.get("safety_z", 0.5)),
        z_quad=float(buf_cfg.get("z_quad", 1.0)),
        z_corr=float(buf_cfg.get("z_corr", 0.1)),
        z_st=float(buf_cfg.get("z_st", 0.6)),
        z_base=float(buf_cfg.get("z_base", 0.6)),
        z_peak=float(buf_cfg.get("z_peak", 0.0)),
        z_heat=float(buf_cfg.get("z_heat", 0.0)),
        z_ens=float(buf_cfg.get("z_ens", 0.0)),
        buffer_cap_frac=buf_cfg.get("buffer_cap_frac"),
        z_tiers=buf_cfg.get("z_tiers", DEFAULT_Z_TIERS),
        alpha_risk=float(buf_cfg.get("alpha_risk", 1.0)),
        sigma_scale=float(buf_cfg.get("sigma_scale", 1.0)),
        peak_mult=float(buf_cfg.get("peak_mult", 0.25)),
        heat_mult=float(buf_cfg.get("heat_mult", 0.20)),
        ens_mult=float(buf_cfg.get("ens_mult", 0.60)),
        beta_bias=float(buf_cfg.get("beta_bias", 0.0)),
        n_polish_scen=int(buf_cfg.get("n_polish_scen", 0)),
        temp_by_wh=temp_by_wh,
        time_limit_s=1.0,
        max_workers=n_workers,
    )
    sub_c = sched_c[["row_id", "shed"]].copy()
    sub_c["row_id"] = sub_c["row_id"].astype(np.int64)
    sub_c["shed"] = sub_c["shed"].astype(np.int64)
    timings["task_c_milp_sec"] = round(time.perf_counter() - t0, 2)

    # Strict validation & UI-ready enriched views
    _notify(0.95, "Validating constraints & preparing Control Room views...")
    validation_report = validate_submissions_dfs(sub_a, sub_b, sub_c, data_bundle)
    hourly_detail = compute_effective_post_shed_load(
        data_bundle["task_b_rows"], sub_b, sub_c, data_bundle["feeders"]
    )
    risk_detail = (
        feat_a[
            [
                "row_id",
                "window_id",
                "feeder_id",
                "grid_station",
                "category",
                "critical",
                "capacity_mw",
                "date",
                "block",
                "complaints_24h",
                "trips_7d",
                "pred_blk_max_demand",
                "pred_blk_max_cap_ratio",
            ]
        ]
        .merge(sub_a, on="row_id", how="inner")
        .sort_values(["window_id", "grid_station", "feeder_id", "block"])
        .reset_index(drop=True)
    )

    csv_bytes = {
        "a": sub_a.to_csv(index=False).encode("utf-8"),
        "b": sub_b.to_csv(index=False).encode("utf-8"),
        "c": sub_c.to_csv(index=False).encode("utf-8"),
    }

    total_sec = round(time.perf_counter() - t_total, 2)
    timings["total_sec"] = total_sec
    _notify(1.0, f"Complete in {total_sec:.2f}s (all validation checks passed).")

    return {
        "sub_a": sub_a,
        "sub_b": sub_b,
        "sub_c": sub_c,
        "csv_bytes": csv_bytes,
        "validation": validation_report,
        "hourly_detail": hourly_detail,
        "risk_detail": risk_detail,
        "station_supply": data_bundle["station_supply"],
        "feeders": data_bundle["feeders"],
        "runtime_sec": total_sec,
        "stage_timings": timings,
        "hardware": hw,
        "input_dir": str(input_dir),
    }


def predict_folder(
    input_dir: Path,
    output_dir: Path,
    models_dir: Path = DEFAULT_MODELS_DIR,
    root_data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """CLI wrapper: load bundle, run inference, write submission_{a,b,c}.csv, verify on disk."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_bundle(models_dir)
    res = run_inference_folder(input_dir, bundle, root_data_dir=root_data_dir)

    (output_dir / "submission_a.csv").write_bytes(res["csv_bytes"]["a"])
    (output_dir / "submission_b.csv").write_bytes(res["csv_bytes"]["b"])
    (output_dir / "submission_c.csv").write_bytes(res["csv_bytes"]["c"])

    # Re-read from disk to confirm serialized integrity
    sa = pd.read_csv(output_dir / "submission_a.csv")
    sb = pd.read_csv(output_dir / "submission_b.csv")
    sc = pd.read_csv(output_dir / "submission_c.csv")
    assert len(sa) == res["validation"]["rows_a"]
    assert len(sb) == res["validation"]["rows_b"]
    assert len(sc) == res["validation"]["rows_c"]

    hw = res["hardware"]
    v = res["validation"]
    print("\n" + "=" * 96)
    print(f"HYBRID INFERENCE COMPLETE IN {res['runtime_sec']:.2f}s  |  BUNDLE={bundle['_bundle_file']} ({bundle['_bundle_size_mb']} MB)  |  ALL STRICT CHECKS GREEN")
    print("=" * 96)
    print(f"  Hardware       : GPU={hw['gpu_name']} (CUDA={hw['cuda_available']}) | "
          f"XGB_B={hw['xgb_b_device']} (bench: CPU={hw['xgb_benchmark']['xgb_b_cpu_ms']}ms, "
          f"CUDA={hw['xgb_benchmark']['xgb_b_cuda_ms']}ms) | MILP workers={hw['milp_workers']}")
    print(f"  Stage timings  : {res['stage_timings']}")
    print(f"  submission_a   : {v['rows_a']:,} rows | mean prob={v['mean_trip_prob']:.4f} | flagged={v['flagged_blocks']} ({v['flagged_rate_pct']:.2f}%)")
    print(f"  submission_b   : {v['rows_b']:,} rows | mean demand={v['mean_demand_mw']:.3f} MW")
    print(f"  submission_c   : {v['rows_c']:,} rows | shed hrs={v['total_shed_hours']} | crit shed={v['critical_shed_hours']} | "
          f"max daily={v['max_daily_shed_per_feeder']} | max consec={v['max_consec_shed_per_feeder']}")
    print(f"  Task C sanity  : MILP={v['task_c_pred_cost']:.2f} (ovld_hrs={v['task_c_pred_ovld_hrs']}) "
          f"vs shed-nothing={v['task_c_shed_nothing_cost']:.2f} (ovld_hrs={v['task_c_shed_nothing_ovld_hrs']})")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="FEEDER-24 Hybrid CPU+GPU End-to-End Inference.")
    parser.add_argument("--input_dir", type=str, required=True, help="Path to test folder matching data/test layout.")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to write submission_{a,b,c}.csv.")
    parser.add_argument("--models_dir", type=str, default=str(DEFAULT_MODELS_DIR), help="Path to saved models dir.")
    parser.add_argument("--root_data_dir", type=str, default=None, help="Optional dir containing feeders.csv & calendar.csv.")
    args = parser.parse_args()

    predict_folder(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        models_dir=Path(args.models_dir),
        root_data_dir=Path(args.root_data_dir) if args.root_data_dir else None,
    )


if __name__ == "__main__":
    main()
