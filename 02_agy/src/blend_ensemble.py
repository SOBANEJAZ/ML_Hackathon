from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, f1_score, log_loss, r2_score, roc_auc_score, root_mean_squared_error

from src.clean import load_static_tables
from src.train_a import _find_best_f1_threshold, _optimize_logit_blend
from src.train_b import _optimize_weights
from src.validation import FOLD_BOUNDS, get_slice_masks


def build_super_ensemble(
    data_dir: str,
    model_dir: str,
    gpu_zip: str = "",
) -> dict:
    """Jointly blend ALL local CPU models + ALL Colab T4 GPU models for Task B & Task A.

    Uses strictly aligned 5-fold temporal OOF predictions, verifies nested-CV meta-weight generalization,
    computes tight per-(feeder, hour) empirical sigma_mw + station correlation rho for Task C, and saves
    unified inference bundles into model_dir.
    """
    t0 = time.time()
    mdir = Path(model_dir)
    gpu_dir = mdir / "gpu"
    gpu_dir.mkdir(parents=True, exist_ok=True)

    if gpu_zip and Path(gpu_zip).exists():
        with zipfile.ZipFile(gpu_zip, "r") as zf:
            zf.extractall(gpu_dir)

    with open(gpu_dir / "gpu_meta.json") as f:
        gpu_meta = json.load(f)

    feeders, _ = load_static_tables(data_dir)
    bundle_b_local = joblib.load(mdir / "task_b_bundle.joblib")
    oof_b_local = pd.read_pickle(mdir / "task_b_oof.pkl")
    gpu_oof_b_npz = np.load(gpu_dir / "gpu_task_b_oof.npz")

    # ================= 1. JOINT SUPER-ENSEMBLE TASK B =================
    first_gpu_b = gpu_meta["b_names"][0]
    assert len(oof_b_local) == len(gpu_oof_b_npz[first_gpu_b]), "Row alignment mismatch between local & GPU Task B!"

    b_preds_all: Dict[str, np.ndarray] = {}
    local_b_names = bundle_b_local.get("local_model_names", [])
    if local_b_names and all(f"oof_{m}" in oof_b_local.columns for m in local_b_names):
        for m in local_b_names:
            b_preds_all[m] = oof_b_local[f"oof_{m}"].to_numpy(dtype=np.float64)
    else:
        b_preds_all["lgb_local_ens"] = oof_b_local["pred_demand_mw"].to_numpy(dtype=np.float64)

    gpu_b_required = {
        "xgb_res_gpu": "b_xgb_res_f0.ubj",
        "xgb_dir_gpu": "b_xgb_dir_f0.ubj",
        "xgb_huber_gpu": "b_xgb_huber_f0.ubj",
        "cat_res_gpu": "b_cat_res_f0.cbm",
        "cat_dir_gpu": "b_cat_dir_f0.cbm",
        "resnet_res_gpu": "nn_task_b.npz",
    }
    for k in gpu_meta["b_names"]:
        req_f = gpu_b_required.get(k)
        if req_f is None or (gpu_dir / req_f).exists():
            b_preds_all[k] = gpu_oof_b_npz[k].astype(np.float64)
        else:
            print(f"  [Info] Skipping {k} (model artifact not locally present)", flush=True)

    valid_mask = (oof_b_local["fold"] >= 0) & (oof_b_local["is_pure_clean"] == 1)
    for k, arr in b_preds_all.items():
        valid_mask &= np.isfinite(arr)

    ev = valid_mask.to_numpy()
    y_b = oof_b_local["load_mw"].to_numpy(dtype=np.float64)[ev]
    folds_b_ev = oof_b_local["fold"].to_numpy()[ev]
    b_preds_eval = {k: v[ev] for k, v in b_preds_all.items()}

    # Global OOF simplex weights + drop only truly zero/negligible (< 0.005) weights so accuracy is NEVER sacrificed!
    w_b_raw = _optimize_weights(b_preds_eval, y_b)
    kept_b = [k for k, v in w_b_raw.items() if v >= 0.005]
    if not kept_b:
        kept_b = [max(w_b_raw, key=w_b_raw.get)]
    w_b_pruned = _optimize_weights({k: b_preds_eval[k] for k in kept_b}, y_b)
    w_b = {k: w_b_pruned.get(k, 0.0) for k in b_preds_all}

    nested_b = np.zeros(len(y_b), dtype=np.float64)
    for vf in range(len(FOLD_BOUNDS)):
        in_f = folds_b_ev == vf
        w_f = _optimize_weights({k: b_preds_eval[k][~in_f] for k in kept_b}, y_b[~in_f])
        for k, wf in w_f.items():
            nested_b[in_f] += wf * b_preds_eval[k][in_f]
    nested_b_rmse = float(root_mean_squared_error(y_b, nested_b))

    fallback = oof_b_local["pred_demand_mw"].to_numpy(dtype=np.float64)
    oof_b_super = np.zeros(len(oof_b_local), dtype=np.float64)
    for k, w in w_b.items():
        if w > 0:
            oof_b_super += w * np.where(np.isfinite(b_preds_all[k]), b_preds_all[k], fallback)

    slices_b = get_slice_masks(oof_b_local.loc[ev, "date"])
    y_pred_b = oof_b_super[ev]
    b_metrics = {
        "weights": w_b,
        "nested_meta_rmse": nested_b_rmse,
        "individual": {
            k: {"rmse": float(root_mean_squared_error(y_b, b_preds_eval[k])), "r2": float(r2_score(y_b, b_preds_eval[k]))}
            for k in b_preds_all
        },
        "super_ensemble": {},
    }
    for sname, sm in slices_b.items():
        b_metrics["super_ensemble"][sname] = {
            "rmse": float(root_mean_squared_error(y_b[sm], y_pred_b[sm])),
            "r2": float(r2_score(y_b[sm], y_pred_b[sm])),
            "n": int(sm.sum()),
        }

    eval_df = oof_b_local.loc[ev, ["feeder_id", "date", "hour"]].copy()
    eval_df = eval_df.merge(feeders[["feeder_id", "grid_station"]], on="feeder_id", how="left")
    eval_df["y_true"] = y_b
    eval_df["y_pred"] = y_pred_b
    eval_df["resid"] = eval_df["y_true"] - eval_df["y_pred"]

    for fid_chk in ["F40", "F12"]:
        sub = eval_df[(eval_df["feeder_id"] == fid_chk) & (eval_df["date"] >= "2026-02-08")]
        if len(sub) > 0:
            b_metrics["super_ensemble"][f"{fid_chk}_post_split"] = {
                "rmse": float(root_mean_squared_error(sub["y_true"], sub["y_pred"])),
                "bias": float(sub["resid"].mean()),
            }

    fh_std = eval_df.groupby(["feeder_id", "hour"])["resid"].std().reset_index().rename(columns={"resid": "sigma_mw"})
    global_std = float(eval_df["resid"].std())
    fh_std["sigma_mw"] = fh_std["sigma_mw"].fillna(global_std).clip(lower=0.03)

    rhos = []
    for _, gdf in eval_df.groupby("grid_station"):
        piv = gdf.pivot_table(index=["date", "hour"], columns="feeder_id", values="resid")
        corr = piv.corr().to_numpy()
        off = corr[~np.eye(corr.shape[0], dtype=bool)]
        off = off[np.isfinite(off)]
        if len(off):
            rhos.append(float(np.mean(off)))
    emp_rho = float(np.clip(np.mean(rhos), 0.05, 0.85)) if rhos else 0.25

    print("=== V2 SUPER-ENSEMBLE TASK B ===", flush=True)
    print("Weights:", {k: round(v, 3) for k, v in w_b.items() if v > 0.001}, flush=True)
    for k, v in b_metrics["individual"].items():
        print(f"  {k:16s}: RMSE={v['rmse']:.5f} R2={v['r2']:.5f}", flush=True)
    print(
        f"  SUPER ENSEMBLE  : ALL RMSE={b_metrics['super_ensemble']['all']['rmse']:.5f} (nested={nested_b_rmse:.5f}) "
        f"R2={b_metrics['super_ensemble']['all']['r2']:.5f} | "
        f"Jul-Oct={b_metrics['super_ensemble']['jul_oct_2025']['rmse']:.5f} | "
        f"PostSplit26={b_metrics['super_ensemble']['post_split_2026']['rmse']:.5f} | rho={emp_rho:.3f}",
        flush=True,
    )

    oof_b_local["pred_demand_mw"] = oof_b_super
    oof_b_local.to_pickle(mdir / "task_b_oof.pkl")

    # Prune zero-weight local models from saved inference bundle for minimum disk size & RAM!
    pruned_local_b = {k: v for k, v in bundle_b_local["models"].items() if w_b.get(k, 0.0) > 0}
    bundle_b_local["models"] = pruned_local_b
    bundle_b_local["super_weights"] = {k: v for k, v in w_b.items() if v > 0}
    bundle_b_local["gpu_meta"] = gpu_meta
    bundle_b_local["gpu_dir"] = "gpu"
    bundle_b_local["sigma_table"] = fh_std.to_dict(orient="records")
    bundle_b_local["global_std"] = global_std
    bundle_b_local["empirical_rho"] = emp_rho
    joblib.dump(bundle_b_local, mdir / "task_b_bundle.joblib", compress=3)
    with open(mdir / "task_b_metrics.json", "w") as f:
        json.dump(b_metrics, f, indent=2)

    # Remove unused GPU Task B model files from models/gpu/
    gpu_b_file_map = {
        "xgb_res_gpu": "b_xgb_res_f{vf}.ubj",
        "xgb_dir_gpu": "b_xgb_dir_f{vf}.ubj",
        "xgb_huber_gpu": "b_xgb_huber_f{vf}.ubj",
        "cat_res_gpu": "b_cat_res_f{vf}.cbm",
        "cat_dir_gpu": "b_cat_dir_f{vf}.cbm",
    }
    for k, pat in gpu_b_file_map.items():
        if w_b.get(k, 0.0) <= 0:
            for vf in range(5):
                fp = gpu_dir / pat.format(vf=vf)
                if fp.exists():
                    fp.unlink()
    if w_b.get("resnet_res_gpu", 0.0) <= 0 and (gpu_dir / "nn_task_b.npz").exists():
        (gpu_dir / "nn_task_b.npz").unlink()

    # ================= 2. JOINT SUPER-ENSEMBLE TASK A =================
    bundle_a_local = joblib.load(mdir / "task_a_bundle.joblib")
    oof_a_local = pd.read_pickle(mdir / "task_a_oof.pkl")
    gpu_oof_a_npz = np.load(gpu_dir / "gpu_task_a_oof.npz")

    first_gpu_a = gpu_meta["a_names"][0]
    assert len(oof_a_local) == len(gpu_oof_a_npz[first_gpu_a]), "Row alignment mismatch between local & GPU Task A!"

    a_preds_all: Dict[str, np.ndarray] = {}
    local_a_names = bundle_a_local.get("local_model_names", [])
    if local_a_names and all(f"oof_{m}" in oof_a_local.columns for m in local_a_names):
        for m in local_a_names:
            a_preds_all[m] = oof_a_local[f"oof_{m}"].to_numpy(dtype=np.float64)
    else:
        a_preds_all["lgb_local_ens"] = oof_a_local["pred_prob"].to_numpy(dtype=np.float64)

    for k in gpu_meta["a_names"]:
        a_preds_all[k] = gpu_oof_a_npz[k].astype(np.float64)

    y_a = oof_a_local["trip"].to_numpy(dtype=np.int8)
    folds_a = oof_a_local["fold"].to_numpy()
    dates_a = oof_a_local["date"]

    w_a_raw = _optimize_logit_blend(a_preds_all, y_a)
    kept_a = [k for k, v in w_a_raw.items() if v >= 0.005]
    if not kept_a:
        kept_a = [max(w_a_raw, key=w_a_raw.get)]
    w_a_pruned = _optimize_logit_blend({k: a_preds_all[k] for k in kept_a}, y_a)
    w_a = {k: w_a_pruned.get(k, 0.0) for k in a_preds_all}

    logit_super = np.zeros(len(y_a), dtype=np.float64)
    for k, w in w_a.items():
        if w > 0:
            logit_super += w * logit(np.clip(a_preds_all[k], 1e-6, 1.0 - 1e-6))
    prob_super = expit(logit_super)

    # Nested-CV check for BOTH meta-weights AND F1 threshold!
    nested_prob = np.zeros(len(y_a), dtype=np.float64)
    nested_flags = np.zeros(len(y_a), dtype=np.int8)
    fold_thrs = []
    for vf in range(len(FOLD_BOUNDS)):
        in_f = folds_a == vf
        wf = _optimize_logit_blend({k: a_preds_all[k][~in_f] for k in kept_a}, y_a[~in_f])
        lt_in = np.zeros(int((~in_f).sum()), dtype=np.float64)
        lt_va = np.zeros(int(in_f.sum()), dtype=np.float64)
        for k, wv in wf.items():
            if wv > 0:
                lt_in += wv * logit(np.clip(a_preds_all[k][~in_f], 1e-6, 1.0 - 1e-6))
                lt_va += wv * logit(np.clip(a_preds_all[k][in_f], 1e-6, 1.0 - 1e-6))
        p_in, p_va = expit(lt_in), expit(lt_va)
        nested_prob[in_f] = p_va
        t_opt, _ = _find_best_f1_threshold(y_a[~in_f], p_in)
        fold_thrs.append(t_opt)
        nested_flags[in_f] = (p_va >= t_opt).astype(np.int8)

    nested_auc = float(roc_auc_score(y_a, nested_prob))
    nested_f1 = float(f1_score(y_a, nested_flags))
    final_thr = float(np.median(fold_thrs))

    slices_a = get_slice_masks(dates_a)
    a_metrics = {
        "weights": w_a,
        "nested_meta_auc": nested_auc,
        "individual": {k: {"auc": float(roc_auc_score(y_a, v)), "logloss": float(log_loss(y_a, v))} for k, v in a_preds_all.items()},
        "super_ensemble": {},
        "threshold": {"fold_thresholds": [round(x, 4) for x in fold_thrs], "median_threshold": final_thr, "nested_oof_f1": nested_f1},
    }
    for sname, sm in slices_a.items():
        a_metrics["super_ensemble"][sname] = {
            "auc": float(roc_auc_score(y_a[sm], prob_super[sm])),
            "ap": float(average_precision_score(y_a[sm], prob_super[sm])),
            "f1_nested": float(f1_score(y_a[sm], nested_flags[sm])),
            "logloss": float(log_loss(y_a[sm], prob_super[sm])),
        }

    print("=== V2 SUPER-ENSEMBLE TASK A ===", flush=True)
    print("Weights:", {k: round(v, 3) for k, v in w_a.items() if v > 0.001}, flush=True)
    for k, v in a_metrics["individual"].items():
        print(f"  {k:16s}: AUC={v['auc']:.5f} LogLoss={v['logloss']:.5f}", flush=True)
    print(
        f"  SUPER ENSEMBLE  : ALL AUC={a_metrics['super_ensemble']['all']['auc']:.5f} (nested={nested_auc:.5f}) "
        f"NestedF1={nested_f1:.5f} (thr={final_thr:.3f}) | "
        f"Jul-Oct AUC={a_metrics['super_ensemble']['jul_oct_2025']['auc']:.5f} | "
        f"PostSplit26 AUC={a_metrics['super_ensemble']['post_split_2026']['auc']:.5f}",
        flush=True,
    )

    pruned_local_a = {k: v for k, v in bundle_a_local["models"].items() if w_a.get(k, 0.0) > 0}
    bundle_a_local["models"] = pruned_local_a
    bundle_a_local["super_weights"] = {k: v for k, v in w_a.items() if v > 0}
    bundle_a_local["gpu_meta"] = gpu_meta
    bundle_a_local["gpu_dir"] = "gpu"
    bundle_a_local["threshold"] = final_thr
    joblib.dump(bundle_a_local, mdir / "task_a_bundle.joblib", compress=3)
    with open(mdir / "task_a_metrics.json", "w") as f:
        json.dump(a_metrics, f, indent=2)

    gpu_a_file_map = {
        "xgb_a_gpu": "a_xgb_f{vf}.ubj",
        "xgb_a_d3_gpu": "a_xgb_d3_f{vf}.ubj",
        "cat_a_gpu": "a_cat_f{vf}.cbm",
        "cat_a_d4_gpu": "a_cat_d4_f{vf}.cbm",
    }
    for k, pat in gpu_a_file_map.items():
        if w_a.get(k, 0.0) <= 0:
            for vf in range(5):
                fp = gpu_dir / pat.format(vf=vf)
                if fp.exists():
                    fp.unlink()
    if w_a.get("resnet_a_gpu", 0.0) <= 0 and (gpu_dir / "nn_task_a.npz").exists():
        (gpu_dir / "nn_task_a.npz").unlink()

    # Compute honest active inference bundle size (excluding training OOF caches)
    inf_bytes = sum(
        (mdir / fn).stat().st_size for fn in ["task_a_bundle.joblib", "task_b_bundle.joblib", "task_c_config.json"] if (mdir / fn).exists()
    ) + sum(fp.stat().st_size for fp in gpu_dir.iterdir() if fp.is_file() and not fp.name.endswith("_oof.npz"))
    print(f"[Super-Ensemble V2] Pruned & saved in {time.time()-t0:.1f}s! Active inference bundle: {inf_bytes / (1024*1024):.2f} MB", flush=True)
    return {"task_b": b_metrics, "task_a": a_metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/home/soban/Projects/hackathon/Start/data")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--gpu-zip", default="/tmp/gpu_artifacts_v2.zip")
    args = parser.parse_args()
    build_super_ensemble(args.data_dir, args.model_dir, args.gpu_zip)
