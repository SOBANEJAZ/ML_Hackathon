from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.clean import clean_meter_panel, load_static_tables, load_train_task_a_leakfree
from src.features import build_daily_history_features, build_task_a_features, get_task_a_feature_cols
from src.validation import FOLD_BOUNDS, assign_temporal_folds, get_purged_fold_masks, get_slice_masks


def _fit_lgb_clf(X_tr, y_tr, X_va, y_va, params: dict | None = None):
    cfg = {
        "n_estimators": 2000,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "max_bin": 127,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.65,
        "reg_alpha": 1.0,
        "reg_lambda": 6.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    if params:
        cfg.update(params)
    model = lgb.LGBMClassifier(**cfg)
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(70, verbose=False)],
    )
    return model


def _fit_logreg_clf(X_tr, y_tr, C: float = 0.08):
    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(C=C, max_iter=600, solver="lbfgs")),
        ]
    )
    pipe.fit(X_tr, y_tr)
    return pipe


def _add_te_features(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    y_tr: np.ndarray,
    smooth: float = 25.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compute strictly fold-internal smoothed feeder & (feeder, block) trip rate encodings."""
    prior = float(np.mean(y_tr))
    tmp = df_tr[["feeder_id", "block"]].copy()
    tmp["y"] = y_tr

    f_agg = tmp.groupby("feeder_id")["y"].agg(["sum", "count"])
    f_te = ((f_agg["sum"] + smooth * prior) / (f_agg["count"] + smooth)).to_dict()

    fb_agg = tmp.groupby(["feeder_id", "block"])["y"].agg(["sum", "count"])
    fb_te = ((fb_agg["sum"] + smooth * prior) / (fb_agg["count"] + smooth)).to_dict()

    tr_out = df_tr.copy()
    va_out = df_va.copy()
    tr_out["te_feeder_trip"] = tr_out["feeder_id"].map(f_te).fillna(prior)
    va_out["te_feeder_trip"] = va_out["feeder_id"].map(f_te).fillna(prior)

    tr_out["te_feeder_blk_trip"] = [fb_te.get((f, b), f_te.get(f, prior)) for f, b in zip(tr_out["feeder_id"], tr_out["block"])]
    va_out["te_feeder_blk_trip"] = [fb_te.get((f, b), f_te.get(f, prior)) for f, b in zip(va_out["feeder_id"], va_out["block"])]
    return tr_out, va_out, {"prior": prior, "f_te": f_te, "fb_te": fb_te}


def _find_best_f1_threshold(y_true: np.ndarray, prob: np.ndarray) -> Tuple[float, float]:
    best_t, best_f1 = 0.15, 0.0
    for t in np.linspace(0.05, 0.60, 221):
        score = f1_score(y_true, (prob >= t).astype(np.int8), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return best_t, best_f1


def _optimize_logit_blend(preds_dict: Dict[str, np.ndarray], y_true: np.ndarray) -> Dict[str, float]:
    names = list(preds_dict.keys())
    if len(names) == 1:
        return {names[0]: 1.0}
    L = np.column_stack([logit(np.clip(preds_dict[k], 1e-6, 1.0 - 1e-6)) for k in names])

    def loss(w):
        w = np.maximum(w, 0.0)
        s = w.sum()
        if s <= 0:
            return 1e9
        w = w / s
        p = expit(L @ w)
        return float(log_loss(y_true, p))

    init = np.ones(len(names)) / len(names)
    res = minimize(loss, init, bounds=[(0.0, 1.0)] * len(names), method="SLSQP")
    w = np.maximum(res.x, 0.0)
    w = w / w.sum()
    return {n: float(val) for n, val in zip(names, w)}


def load_training_rows(data_dir: str, model_dir: Path):
    feeders, calendar = load_static_tables(data_dir)
    panel, shed_df, trip_df, weather_df = clean_meter_panel(Path(data_dir) / "train", feeders, is_test=False)
    ta_raw = load_train_task_a_leakfree(Path(data_dir) / "train")
    ta_raw["window_id"] = -1

    oof_b = pd.read_pickle(model_dir / "task_b_oof.pkl")

    daily_hist = build_daily_history_features(panel, shed_df, trip_df, weather_df, feeders, ta_raw)
    valid_c = ta_raw.dropna(subset=["complaints_00"])
    feeder_c_base = valid_c.groupby("feeder_id")["complaints_00"].median().to_dict()

    df = build_task_a_features(
        ta_raw,
        daily_hist,
        weather_df,
        feeders,
        calendar,
        oof_b[["window_id", "feeder_id", "date", "hour", "pred_demand_mw"]],
        feeder_complaints_base=feeder_c_base,
    )
    df["fold"] = assign_temporal_folds(df["date"])
    valid_mask = (df["fold"] >= 0) & (df["hist_days_avail"] >= 5) & df["complaints_00"].notna()
    return df.loc[valid_mask].reset_index(drop=True), feeder_c_base, trip_df


def train_task_a(data_dir: str, model_dir: str, mode: str = "v2") -> dict:
    t0 = time.time()
    mdir = Path(model_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    df, feeder_c_base, _ = load_training_rows(data_dir, mdir)

    base_feat_cols = get_task_a_feature_cols(df)
    feat_cols = base_feat_cols + ["te_feeder_trip", "te_feeder_blk_trip"]
    print(f"[Task A V2] Valid rows: {len(df):,}, pos rate: {df['trip'].mean():.4f}, features: {len(feat_cols)}", flush=True)

    model_specs = ["lgb_a", "lgb_a_d4", "lgb_a_d3", "logreg_a"]
    oof_probs: Dict[str, np.ndarray] = {m: np.zeros(len(df), dtype=np.float64) for m in model_specs}
    saved_models: Dict[str, List] = {m: [] for m in model_specs}

    y_all = df["trip"].to_numpy(dtype=np.int8)
    folds = df["fold"].to_numpy()

    for val_fold in range(len(FOLD_BOUNDS)):
        tr_mask, va_mask = get_purged_fold_masks(df["date"], folds, val_fold, purge_days=7)
        df_tr, df_va, _ = _add_te_features(df.loc[tr_mask], df.loc[va_mask], y_all[tr_mask])

        X_tr, y_tr = df_tr[feat_cols].to_numpy(dtype=np.float32), y_all[tr_mask]
        X_va, y_va = df_va[feat_cols].to_numpy(dtype=np.float32), y_all[va_mask]

        m1 = _fit_lgb_clf(X_tr, y_tr, X_va, y_va, params={"random_state": 42 + val_fold})
        oof_probs["lgb_a"][va_mask] = m1.predict_proba(X_va)[:, 1]
        saved_models["lgb_a"].append(m1)

        m2 = _fit_lgb_clf(
            X_tr, y_tr, X_va, y_va,
            params={"random_state": 142 + val_fold, "max_depth": 4, "num_leaves": 15, "min_child_samples": 100, "colsample_bytree": 0.58},
        )
        oof_probs["lgb_a_d4"][va_mask] = m2.predict_proba(X_va)[:, 1]
        saved_models["lgb_a_d4"].append(m2)

        m3 = _fit_lgb_clf(
            X_tr, y_tr, X_va, y_va,
            params={
                "random_state": 242 + val_fold,
                "max_depth": 3,
                "num_leaves": 7,
                "min_child_samples": 120,
                "colsample_bytree": 0.55,
                "reg_alpha": 2.0,
                "reg_lambda": 15.0,
                "learning_rate": 0.025,
            },
        )
        oof_probs["lgb_a_d3"][va_mask] = m3.predict_proba(X_va)[:, 1]
        saved_models["lgb_a_d3"].append(m3)

        mlr = _fit_logreg_clf(X_tr, y_tr, C=0.05)
        oof_probs["logreg_a"][va_mask] = mlr.predict_proba(X_va)[:, 1]
        saved_models["logreg_a"].append(mlr)

        f_msg = " | ".join(f"{k}={roc_auc_score(y_va, oof_probs[k][va_mask]):.4f}" for k in model_specs)
        print(f"  Fold {val_fold}: AUC {f_msg}", flush=True)

    weights = _optimize_logit_blend(oof_probs, y_all)
    logit_ens = np.zeros(len(df), dtype=np.float64)
    for k, w in weights.items():
        logit_ens += w * logit(np.clip(oof_probs[k], 1e-6, 1.0 - 1e-6))
    oof_ens = expit(logit_ens)

    nested_preds = np.zeros(len(df), dtype=np.int8)
    fold_thresholds = []
    for vf in range(len(FOLD_BOUNDS)):
        in_f = (folds == vf)
        t_opt, _ = _find_best_f1_threshold(y_all[~in_f], oof_ens[~in_f])
        fold_thresholds.append(t_opt)
        nested_preds[in_f] = (oof_ens[in_f] >= t_opt).astype(np.int8)

    nested_f1 = float(f1_score(y_all, nested_preds))
    global_t, global_f1 = _find_best_f1_threshold(y_all, oof_ens)
    final_threshold = float(np.median(fold_thresholds))

    _, _, full_te = _add_te_features(df, df.iloc[:1], y_all)

    slices = get_slice_masks(df["date"])
    metrics = {
        "mode": mode,
        "weights": weights,
        "models": {k: {"auc": float(roc_auc_score(y_all, oof_probs[k])), "logloss": float(log_loss(y_all, oof_probs[k]))} for k in model_specs},
        "ensemble": {},
        "threshold": {
            "fold_thresholds": [round(x, 4) for x in fold_thresholds],
            "median_threshold": final_threshold,
            "global_oof_threshold": global_t,
            "nested_oof_f1": nested_f1,
            "global_oof_f1": global_f1,
        },
    }
    for sname, smask in slices.items():
        metrics["ensemble"][sname] = {
            "auc": float(roc_auc_score(y_all[smask], oof_ens[smask])),
            "ap": float(average_precision_score(y_all[smask], oof_ens[smask])),
            "f1_nested": float(f1_score(y_all[smask], nested_preds[smask])),
            "logloss": float(log_loss(y_all[smask], oof_ens[smask])),
            "n": int(smask.sum()),
        }

    print(f"[Task A V2] Local Weights: { {k: round(v, 3) for k, v in weights.items()} }", flush=True)
    print(
        f"[Task A V2] OOF ALL AUC={metrics['ensemble']['all']['auc']:.5f} NestedF1={nested_f1:.5f} (thr={final_threshold:.3f}) | "
        f"Jul-Oct AUC={metrics['ensemble']['jul_oct_2025']['auc']:.5f} F1={metrics['ensemble']['jul_oct_2025']['f1_nested']:.5f} | "
        f"PostSplit26 AUC={metrics['ensemble']['post_split_2026']['auc']:.5f} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    oof_a_df = df[["window_id", "feeder_id", "date", "block", "trip", "fold"]].copy()
    oof_a_df["pred_prob"] = oof_ens
    for k in model_specs:
        oof_a_df[f"oof_{k}"] = oof_probs[k]
    oof_a_df.to_pickle(mdir / "task_a_oof.pkl")

    bundle = {
        "mode": mode,
        "version": "v2",
        "feat_cols": feat_cols,
        "local_model_names": model_specs,
        "weights": weights,
        "models": saved_models,
        "full_te": full_te,
        "feeder_complaints_base": feeder_c_base,
        "threshold": final_threshold,
    }
    joblib.dump(bundle, mdir / "task_a_bundle.joblib", compress=3)
    with open(mdir / "task_a_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/home/soban/Projects/hackathon/Start/data")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--mode", default="v2")
    args = parser.parse_args()
    train_task_a(args.data_dir, args.model_dir, args.mode)
