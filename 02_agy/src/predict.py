from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src.clean import clean_meter_panel, load_static_tables
from src.features import (
    apply_saved_shape_prior,
    build_daily_history_features,
    build_task_a_features,
    build_task_b_features,
)
from src.nn_models import NumpyResNetInference
from src.optimize_c import optimize_full_plan

_RUNTIME_CACHE: dict = {}


def _load_runtime_artifacts(model_dir: Path) -> dict:
    """Load and cache trained bundles + active GPU models in memory for blazing-fast MVP inference."""
    mdir = model_dir.resolve()
    tb_p = mdir / "task_b_bundle.joblib"
    ta_p = mdir / "task_a_bundle.joblib"
    tc_p = mdir / "task_c_config.json"
    demand_config = mdir / "demand_blend.json"
    sig = (str(mdir), tb_p.stat().st_mtime_ns, ta_p.stat().st_mtime_ns, tc_p.stat().st_mtime_ns,
           demand_config.stat().st_mtime_ns if demand_config.is_file() else None)
    cached = _RUNTIME_CACHE.get(str(mdir))
    if cached is not None and cached["sig"] == sig:
        return cached

    bundle_b = joblib.load(tb_p)
    bundle_a = joblib.load(ta_p)
    with open(tc_p) as f:
        cfg_c = json.load(f)["best_config"]

    gpu_b_models = {}
    gpu_a_models = {}
    nn_b = None
    nn_a = None

    if "super_weights" in bundle_b and "gpu_meta" in bundle_b:
        import xgboost as xgb
        from catboost import CatBoostRegressor

        sw = bundle_b["super_weights"]
        gdir = mdir / bundle_b["gpu_dir"]
        gpu_specs_b = [
            ("xgb_res_gpu", "xgb", "b_xgb_res_f{vf}.ubj", True),
            ("xgb_dir_gpu", "xgb", "b_xgb_dir_f{vf}.ubj", False),
            ("xgb_huber_gpu", "xgb", "b_xgb_huber_f{vf}.ubj", True),
            ("cat_res_gpu", "cat", "b_cat_res_f{vf}.cbm", True),
            ("cat_dir_gpu", "cat", "b_cat_dir_f{vf}.cbm", False),
        ]
        for key, kind, pat, is_res in gpu_specs_b:
            if sw.get(key, 0) > 0:
                ms = []
                for vf in range(5):
                    m = xgb.XGBRegressor() if kind == "xgb" else CatBoostRegressor()
                    m.load_model(str(gdir / pat.format(vf=vf)))
                    ms.append(m)
                gpu_b_models[key] = (ms, is_res)
        if sw.get("resnet_res_gpu", 0) > 0:
            nn_b = NumpyResNetInference(dict(np.load(gdir / "nn_task_b.npz")))

    if "super_weights" in bundle_a and "gpu_meta" in bundle_a:
        import xgboost as xgb
        from catboost import CatBoostClassifier

        sw = bundle_a["super_weights"]
        gdir = mdir / bundle_a["gpu_dir"]
        gpu_specs_a = [
            ("xgb_a_gpu", "xgb", "a_xgb_f{vf}.ubj"),
            ("xgb_a_d3_gpu", "xgb", "a_xgb_d3_f{vf}.ubj"),
            ("cat_a_gpu", "cat", "a_cat_f{vf}.cbm"),
            ("cat_a_d4_gpu", "cat", "a_cat_d4_f{vf}.cbm"),
        ]
        for key, kind, pat in gpu_specs_a:
            if sw.get(key, 0) > 0:
                ms = []
                for vf in range(5):
                    m = xgb.XGBClassifier() if kind == "xgb" else CatBoostClassifier()
                    m.load_model(str(gdir / pat.format(vf=vf)))
                    ms.append(m)
                gpu_a_models[key] = ms
        if sw.get("resnet_a_gpu", 0) > 0:
            nn_a = NumpyResNetInference(dict(np.load(gdir / "nn_task_a.npz")))

    entry = {
        "sig": sig,
        "bundle_b": bundle_b,
        "bundle_a": bundle_a,
        "cfg_c": cfg_c,
        "demand_blend": json.loads(demand_config.read_text()) if demand_config.is_file() else None,
        "gpu_b_models": gpu_b_models,
        "gpu_a_models": gpu_a_models,
        "nn_b": nn_b,
        "nn_a": nn_a,
    }
    _RUNTIME_CACHE[str(mdir)] = entry
    return entry


def _predict_single_local_b(m_name: str, models: list, X: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    m_preds = []
    for m in models:
        raw = m.predict(X)
        if m_name.endswith("_res"):
            p = anchors + raw
        elif m_name.endswith("_ratio"):
            p = anchors * raw
        else:
            p = raw
        m_preds.append(np.clip(p, 0.02, None))
    return np.mean(m_preds, axis=0)


def _predict_task_b(df_b: pd.DataFrame, rt: dict, *, include_trip_input: bool = False):
    """Return demand and uncertainty, optionally with the original blend used to train Task A."""
    bundle_b = rt["bundle_b"]
    df_in = apply_saved_shape_prior(df_b, bundle_b["shape_store"]) if "shape_store" in bundle_b else df_b
    feat_cols = bundle_b["feat_cols"]
    X = df_in[feat_cols].to_numpy(dtype=np.float32)
    anchors = np.maximum(df_in["anchor_hr"].to_numpy(dtype=np.float64), 0.1)
    comp = {}

    if "super_weights" in bundle_b and "gpu_meta" in bundle_b:
        sw = bundle_b["super_weights"]
        gmeta = bundle_b["gpu_meta"]
        df_g = apply_saved_shape_prior(df_b, gmeta["shape_store"]) if "shape_store" in gmeta else df_in
        Xg = df_g[gmeta["feat_b"]].to_numpy(dtype=np.float32)

        if "lgb_local_ens" in sw and sw.get("lgb_local_ens", 0) > 0:
            pred_loc = np.zeros(len(df_in), dtype=np.float64)
            for m_name, w in bundle_b["weights"].items():
                if w > 0 and m_name in bundle_b["models"]:
                    pred_loc += w * _predict_single_local_b(m_name, bundle_b["models"][m_name], X, anchors)
            comp["lgb_local_ens"] = pred_loc
        else:
            for m_name, models in bundle_b["models"].items():
                if sw.get(m_name, 0) > 0:
                    comp[m_name] = _predict_single_local_b(m_name, models, X, anchors)

        for key, (ms, is_res) in rt["gpu_b_models"].items():
            if sw.get(key, 0) > 0:
                ps = [np.clip(anchors + m.predict(Xg) if is_res else m.predict(Xg), 0.02, None) for m in ms]
                comp[key] = np.mean(ps, axis=0)

        if sw.get("resnet_res_gpu", 0) > 0 and rt["nn_b"] is not None:
            cat_cols = gmeta["cat_cols_b"]
            Xcat = np.column_stack([df_g[c].fillna(0).to_numpy(dtype=np.int64) for c in cat_cols])
            Xcat[:, 0] = np.clip(Xcat[:, 0] - 1, 0, 44)
            comp["resnet_res_gpu"] = np.clip(anchors + rt["nn_b"].predict(Xg, Xcat), 0.02, None)

        pred_ens = np.zeros(len(df_in), dtype=np.float64)
        w_sum = 0.0
        for k, w in sw.items():
            if w > 0 and k in comp:
                pred_ens += w * comp[k]
                w_sum += w
        if w_sum > 0:
            pred_ens /= w_sum
    else:
        pred_ens = np.zeros(len(df_in), dtype=np.float64)
        for m_name, w in bundle_b["weights"].items():
            if w > 0 and m_name in bundle_b["models"]:
                pred_ens += w * _predict_single_local_b(m_name, bundle_b["models"][m_name], X, anchors)

    trip_input = np.clip(pred_ens, 0.02, None)
    if rt.get("demand_blend"):
        config = rt["demand_blend"]
        missing = set(config["components"]).difference(comp)
        if missing:
            raise ValueError(f"Demand blend requires missing model components: {sorted(missing)}")
        matrix = np.column_stack([comp[name] for name in config["components"]])
        group = (2 * df_in["category_num"] + df_in["is_offday"]).to_numpy()
        pred_ens = trip_input.copy()
        for key, values in config["weights"].items():
            idx = group == int(key)
            pred_ens[idx] = matrix[idx] @ values

    sigma_df = pd.DataFrame(bundle_b["sigma_table"])
    sig_series = (
        df_b[["feeder_id", "hour"]]
        .merge(sigma_df, on=["feeder_id", "hour"], how="left")["sigma_mw"]
        .fillna(bundle_b["global_std"])
        .to_numpy(dtype=np.float64)
    )
    demand = np.clip(pred_ens, 0.02, None)
    return (demand, sig_series, trip_input) if include_trip_input else (demand, sig_series)


def _predict_task_a(df_a: pd.DataFrame, rt: dict) -> Tuple[np.ndarray, np.ndarray]:
    bundle_a = rt["bundle_a"]
    full_te = bundle_a["full_te"]
    prior = full_te["prior"]
    f_te = full_te["f_te"]
    fb_te = full_te["fb_te"]

    df_in = df_a.copy()
    df_in["te_feeder_trip"] = df_in["feeder_id"].map(f_te).fillna(prior)
    df_in["te_feeder_blk_trip"] = [
        fb_te.get((f, b), f_te.get(f, prior)) for f, b in zip(df_in["feeder_id"], df_in["block"])
    ]
    X = df_in[bundle_a["feat_cols"]].to_numpy(dtype=np.float32)

    if "super_weights" in bundle_a and "gpu_meta" in bundle_a:
        sw = bundle_a["super_weights"]
        gmeta = bundle_a["gpu_meta"]
        g_te = gmeta["full_te"]
        g_fb = g_te["fb_te"]
        df_g = df_a.copy()
        df_g["te_feeder_trip"] = df_g["feeder_id"].map(g_te["f_te"]).fillna(g_te["prior"])
        df_g["te_feeder_blk_trip"] = [
            g_fb.get(f"{f}|{b}", g_te["f_te"].get(f, g_te["prior"]))
            for f, b in zip(df_g["feeder_id"], df_g["block"])
        ]
        Xg = df_g[gmeta["feat_a"]].to_numpy(dtype=np.float32)
        comp = {}

        if "lgb_local_ens" in sw and sw.get("lgb_local_ens", 0) > 0:
            lt_loc = np.zeros(len(df_in), dtype=np.float64)
            for m_name, w in bundle_a["weights"].items():
                if w > 0 and m_name in bundle_a["models"]:
                    pm = np.mean([m.predict_proba(X)[:, 1] for m in bundle_a["models"][m_name]], axis=0)
                    lt_loc += w * logit(np.clip(pm, 1e-6, 1.0 - 1e-6))
            comp["lgb_local_ens"] = expit(lt_loc)
        else:
            for m_name, models in bundle_a["models"].items():
                if sw.get(m_name, 0) > 0:
                    comp[m_name] = np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)

        for key, ms in rt["gpu_a_models"].items():
            if sw.get(key, 0) > 0:
                comp[key] = np.mean([m.predict_proba(Xg)[:, 1] for m in ms], axis=0)

        if sw.get("resnet_a_gpu", 0) > 0 and rt["nn_a"] is not None:
            cat_cols = gmeta["cat_cols_a"]
            Xcat = np.column_stack([df_g[c].fillna(0).to_numpy(dtype=np.int64) for c in cat_cols])
            Xcat[:, 0] = np.clip(Xcat[:, 0] - 1, 0, 44)
            comp["resnet_a_gpu"] = expit(rt["nn_a"].predict(Xg, Xcat))

        logit_ens = np.zeros(len(df_in), dtype=np.float64)
        w_sum = 0.0
        for k, w in sw.items():
            if w > 0 and k in comp:
                logit_ens += w * logit(np.clip(comp[k], 1e-6, 1.0 - 1e-6))
                w_sum += w
        if w_sum > 0:
            logit_ens /= w_sum
        probs = expit(logit_ens)
    else:
        logit_local = np.zeros(len(df_in), dtype=np.float64)
        for m_name, w in bundle_a["weights"].items():
            if w > 0 and m_name in bundle_a["models"]:
                p_mean = np.mean([m.predict_proba(X)[:, 1] for m in bundle_a["models"][m_name]], axis=0)
                logit_local += w * logit(np.clip(p_mean, 1e-6, 1.0 - 1e-6))
        probs = expit(logit_local)

    flags = (probs >= float(bundle_a["threshold"])).astype(np.int8)
    return probs, flags


def _submission_order(frame: pd.DataFrame, input_dir: Path, task: str) -> pd.DataFrame:
    sample = input_dir / f"sample_submission_{task}.csv"
    if not sample.is_file():
        return frame.sort_values("row_id").reset_index(drop=True)
    order = pd.Index(pd.read_csv(sample, usecols=["row_id"])["row_id"])
    indexed = frame.set_index("row_id")
    if not indexed.index.is_unique or not order.is_unique:
        raise ValueError(f"Task {task.upper()} row IDs must be unique")
    if len(order) != len(frame) or not order.isin(indexed.index).all():
        raise ValueError(f"Task {task.upper()} sample and prediction row IDs differ")
    return indexed.loc[order].reset_index()


def run_inference(
    input_dir: str | Path,
    model_dir: str | Path,
    output_dir: str | Path,
    static_dir: str | Path | None = None,
) -> dict:
    """Run full end-to-end live inference on any folder matching data/test layout."""
    t0 = time.time()
    idir = Path(input_dir)
    mdir = Path(model_dir)
    odir = Path(output_dir)
    odir.mkdir(parents=True, exist_ok=True)

    s_root = None
    for cand in [idir, idir.parent, Path(static_dir) if static_dir else None, mdir]:
        if cand is not None and (cand / "feeders.csv").exists() and (cand / "calendar.csv").exists():
            s_root = cand
            break
    if s_root is None:
        raise FileNotFoundError("Could not locate feeders.csv and calendar.csv in input_dir, parent, or model_dir.")

    feeders, calendar = load_static_tables(s_root)
    rt = _load_runtime_artifacts(mdir)
    bundle_a = rt["bundle_a"]
    cfg_c = rt["cfg_c"]

    panel, shed_df, trip_df, weather_df = clean_meter_panel(idir, feeders, is_test=True)

    tb_rows = pd.read_csv(idir / "task_b_rows.csv")
    tb_rows["date"] = pd.to_datetime(tb_rows["date"]).dt.normalize()
    ta_rows = pd.read_csv(idir / "task_a_rows.csv")
    ta_rows["date"] = pd.to_datetime(ta_rows["date"]).dt.normalize()
    ta_rows["block"] = ta_rows["block"].astype(np.int8)
    ta_rows["complaints_00"] = ta_rows["complaints_24h"]
    supply_df = pd.read_csv(idir / "station_supply.csv")

    daily_hist = build_daily_history_features(panel, shed_df, trip_df, weather_df, feeders, tb_rows)

    df_b = build_task_b_features(panel, daily_hist, weather_df, feeders, calendar, tb_rows)
    pred_b, sigma_b, trip_input = _predict_task_b(df_b, rt, include_trip_input=True)

    sub_b = pd.DataFrame({"row_id": tb_rows["row_id"].to_numpy(), "demand_mw": np.round(pred_b, 4)})
    sub_b = _submission_order(sub_b, idir, "b")

    pred_b_full = tb_rows[["row_id", "window_id", "feeder_id", "date", "hour"]].copy()
    pred_b_full["pred_demand_mw"] = trip_input
    pred_b_full["demand_mw"] = pred_b
    pred_b_full["sigma_mw"] = sigma_b

    df_a = build_task_a_features(
        ta_rows,
        daily_hist,
        weather_df,
        feeders,
        calendar,
        pred_b_full[["window_id", "feeder_id", "date", "hour", "pred_demand_mw"]],
        feeder_complaints_base=bundle_a["feeder_complaints_base"],
    )
    prob_a, flag_a = _predict_task_a(df_a, rt)
    sub_a = pd.DataFrame(
        {
            "row_id": ta_rows["row_id"].to_numpy(),
            "trip_prob": np.round(prob_a, 6),
            "trip_flag": flag_a.astype(int),
        }
    )
    sub_a = _submission_order(sub_a, idir, "a")

    plan_c = optimize_full_plan(
        pred_b_full[["row_id", "window_id", "feeder_id", "date", "hour", "demand_mw", "sigma_mw"]],
        supply_df,
        feeders,
        alpha_demand=float(cfg_c.get("alpha_demand", 0.0)),
        z_station=float(cfg_c.get("z_station", 0.0)),
        rho_corr=float(cfg_c["rho_corr"]),
        use_mc_polish=bool(cfg_c["use_mc_polish"]),
        n_scenarios=int(cfg_c.get("n_scenarios", 400)),
        solver=str(cfg_c.get("solver", "v2")),
        sigma_scale=float(cfg_c.get("sigma_scale", 1.0)),
        risk_mult=float(cfg_c.get("risk_mult", 1.0)),
    )
    sub_c = plan_c[["row_id", "shed"]].copy()
    sub_c["shed"] = sub_c["shed"].astype(int)
    sub_c = _submission_order(sub_c, idir, "c")

    assert len(sub_a) == len(ta_rows) and not sub_a.isna().any().any()
    assert len(sub_b) == len(tb_rows) and not sub_b.isna().any().any()
    assert len(sub_c) == len(tb_rows) and not sub_c.isna().any().any()
    assert (sub_a["trip_prob"].between(0.0, 1.0)).all()
    assert set(sub_a["trip_flag"].unique()).issubset({0, 1})
    assert (sub_b["demand_mw"] > 0.0).all()
    assert set(sub_c["shed"].unique()).issubset({0, 1})
    crit_ids = set(feeders.loc[feeders["critical"] == 1, "feeder_id"])
    crit_shed = plan_c[plan_c["feeder_id"].isin(crit_ids)]["shed"].sum()
    assert crit_shed == 0, f"Critical feeder violation: {crit_shed}"

    sub_a.to_csv(odir / "submission_a.csv", index=False)
    sub_b.to_csv(odir / "submission_b.csv", index=False)
    sub_c.to_csv(odir / "submission_c.csv", index=False)

    elapsed = round(time.time() - t0, 2)
    summary = {
        "elapsed_sec": elapsed,
        "n_windows": int(tb_rows["window_id"].nunique()),
        "task_a": {
            "rows": int(len(sub_a)),
            "mean_prob": float(sub_a["trip_prob"].mean()),
            "flagged_count": int(sub_a["trip_flag"].sum()),
            "flagged_rate": float(sub_a["trip_flag"].mean()),
        },
        "task_b": {
            "rows": int(len(sub_b)),
            "mean_mw": float(sub_b["demand_mw"].mean()),
            "min_mw": float(sub_b["demand_mw"].min()),
            "max_mw": float(sub_b["demand_mw"].max()),
        },
        "task_c": {
            "rows": int(len(sub_c)),
            "total_shed_feeder_hours": int(sub_c["shed"].sum()),
            "shed_rate": float(sub_c["shed"].mean()),
            "critical_shed_violations": int(crit_shed),
        },
    }
    with open(odir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Predict] Done in {elapsed}s -> {odir}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="/home/soban/Projects/hackathon/Start/data/test")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--output-dir", default="submissions/latest")
    parser.add_argument("--static-dir", default=None)
    args = parser.parse_args()
    run_inference(args.input_dir, args.model_dir, args.output_dir, args.static_dir)
