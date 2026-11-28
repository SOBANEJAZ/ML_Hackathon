from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import expit
from sklearn.metrics import log_loss, r2_score, roc_auc_score, root_mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, "/content")

from src.clean import clean_meter_panel, load_static_tables, load_train_task_a_leakfree
from src.features import (
    add_oof_shape_prior,
    build_daily_history_features,
    build_task_a_features,
    build_task_b_features,
    get_task_a_feature_cols,
    get_task_b_feature_cols,
)
from src.nn_models import save_torch_fold_to_dict
from src.validation import FOLD_BOUNDS, assign_temporal_folds, get_purged_fold_masks


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.act = nn.SiLU()

    def forward(self, x):
        h = self.drop(self.fc1(self.act(self.ln1(x))))
        h = self.drop(self.fc2(self.act(self.ln2(h))))
        return x + h


class TabularResNet(nn.Module):
    def __init__(self, n_num: int, cat_cards: List[int], dim: int = 192, dropout: float = 0.15):
        super().__init__()
        self.embs = nn.ModuleList(
            [nn.Embedding(c, min(16, max(4, (c + 1) // 2))) for c in cat_cards]
        )
        emb_dim = sum(e.embedding_dim for e in self.embs)
        self.in_proj = nn.Linear(n_num + emb_dim, dim)
        self.in_ln = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([ResBlock(dim, dropout), ResBlock(dim, dropout)])
        self.out_ln = nn.LayerNorm(dim)
        self.out_head = nn.Linear(dim, 1)
        self.act = nn.SiLU()

    def forward(self, x_num, x_cat):
        parts = [x_num] + [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        h = self.act(self.in_ln(self.in_proj(torch.cat(parts, dim=1))))
        for blk in self.blocks:
            h = blk(h)
        return self.out_head(self.act(self.out_ln(h))).squeeze(-1)


def _train_torch_fold(
    X_num_tr: np.ndarray,
    X_cat_tr: np.ndarray,
    y_tr: np.ndarray,
    X_num_va: np.ndarray,
    X_cat_va: np.ndarray,
    y_va: np.ndarray,
    cat_cards: List[int],
    w_tr: np.ndarray | None = None,
    task: str = "reg",
    epochs: int = 20,
    batch_size: int = 1024,
    lr: float = 2e-3,
    dim: int = 192,
    dropout: float = 0.15,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mean = np.nanmean(X_num_tr, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    Xtr = np.where(np.isfinite(X_num_tr), X_num_tr, mean)
    Xva = np.where(np.isfinite(X_num_va), X_num_va, mean)
    std = np.std(Xtr, axis=0).astype(np.float32)
    std = np.where(std < 1e-5, 1.0, std)

    Xtr_s = np.clip((Xtr - mean) / std, -8.0, 8.0).astype(np.float32)
    Xva_s = np.clip((Xva - mean) / std, -8.0, 8.0).astype(np.float32)
    w_arr = np.ones(len(y_tr), dtype=np.float32) if w_tr is None else w_tr.astype(np.float32)

    ds_tr = TensorDataset(
        torch.from_numpy(Xtr_s),
        torch.from_numpy(X_cat_tr.astype(np.int64)),
        torch.from_numpy(y_tr.astype(np.float32)),
        torch.from_numpy(w_arr),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    model = TabularResNet(Xtr_s.shape[1], cat_cards, dim=dim, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    xva_nt = torch.from_numpy(Xva_s).to(device)
    xva_ct = torch.from_numpy(X_cat_va.astype(np.int64)).to(device)

    best_score = 1e9 if task == "reg" else -1e9
    best_state = None

    for _ in range(epochs):
        model.train()
        for bn, bc, by, bw in dl_tr:
            bn, bc, by, bw = bn.to(device), bc.to(device), by.to(device), bw.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(bn, bc)
            if task == "reg":
                loss = torch.mean(bw * (out - by) ** 2)
            else:
                loss = nn.functional.binary_cross_entropy_with_logits(out, by, weight=bw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(Xva_s), 4096):
                preds.append(model(xva_nt[i : i + 4096], xva_ct[i : i + 4096]).cpu().numpy())
            p_va = np.concatenate(preds)

        if task == "reg":
            sc = float(root_mean_squared_error(y_va, p_va))
            if sc < best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            p_prob = expit(p_va)
            sc = float(roc_auc_score(y_va, p_prob))
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, mean, std, best_score


def _predict_torch(model, mean, std, X_num: np.ndarray, X_cat: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    Xn = np.where(np.isfinite(X_num), X_num, mean)
    Xn = np.clip((Xn - mean) / std, -8.0, 8.0).astype(np.float32)
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xn), 4096):
            bn = torch.from_numpy(Xn[i : i + 4096]).to(device)
            bc = torch.from_numpy(X_cat[i : i + 4096].astype(np.int64)).to(device)
            preds.append(model(bn, bc).cpu().numpy())
    return np.concatenate(preds)


def main():
    t0 = time.time()
    print(f"[Colab GPU V2] CUDA={torch.cuda.is_available()}, device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)

    import xgboost as xgb
    from catboost import CatBoostClassifier, CatBoostRegressor, Pool

    data_dir = Path("/content/data")
    out_dir = Path("/content/gpu_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    feeders, calendar = load_static_tables(data_dir)
    panel, shed_df, trip_df, weather_df = clean_meter_panel(data_dir / "train", feeders, is_test=False)

    # ================= TASK B V2 (GPU XGB x3 + GPU CatBoost x2 + PyTorch ResNet) =================
    target_rows = panel[["window_id", "feeder_id", "date", "hour", "load_mw", "is_pure_clean"]].copy()
    daily_hist_b = build_daily_history_features(panel, shed_df, trip_df, weather_df, feeders, target_rows)
    df_b = build_task_b_features(panel, daily_hist_b, weather_df, feeders, calendar, target_rows)
    df_b["fold"] = assign_temporal_folds(df_b["date"])

    valid_b = (df_b["fold"] >= 0) & (df_b["hist_days_avail"] >= 5) & df_b["anchor_hr"].notna()
    clean_b = valid_b & (df_b["is_pure_clean"] == 1)

    base_feat_b = get_task_b_feature_cols(df_b)
    shape_cols = ["oof_shape_ratio", "oof_shape_prior_mw", "oof_ram_prior_mw", "anchor_vs_shape_prior"]
    feat_b = base_feat_b + shape_cols

    cat_cols_b = ["feeder_num", "gs_num", "category_num", "hour", "dow"]
    cat_cards_b = [45, 6, 5, 24, 7]
    Xcat_b = np.column_stack([df_b[c].fillna(0).to_numpy(dtype=np.int64) for c in cat_cols_b])
    Xcat_b[:, 0] = np.clip(Xcat_b[:, 0] - 1, 0, 44)

    anchors = np.maximum(df_b["anchor_hr"].to_numpy(dtype=np.float64), 0.1)
    y_b = df_b["load_mw"].to_numpy(dtype=np.float64)
    folds_b = df_b["fold"].to_numpy()
    f12_pre_split = ((df_b["feeder_id"] == "F12") & (df_b["date"] < pd.Timestamp("2026-02-01"))).to_numpy()
    w_b_all = np.where(f12_pre_split, 0.15, 1.0).astype(np.float64)

    b_names = ["xgb_res_gpu", "xgb_dir_gpu", "xgb_huber_gpu", "cat_res_gpu", "cat_dir_gpu", "resnet_res_gpu"]
    oof_b = {k: np.full(len(df_b), np.nan, dtype=np.float64) for k in b_names}
    nn_b_weights: Dict[str, np.ndarray] = {"n_folds": np.array([len(FOLD_BOUNDS)], dtype=np.int32)}

    print(f"[GPU Task B V2] clean_rows={clean_b.sum():,}, features={len(feat_b)}", flush=True)
    for vf in range(len(FOLD_BOUNDS)):
        tf = time.time()
        tr_base, va_base = get_purged_fold_masks(df_b["date"], folds_b, vf, purge_days=7)
        tr_i = tr_base & clean_b.to_numpy()
        va_c = va_base & clean_b.to_numpy()
        va_all = va_base & valid_b.to_numpy()

        # Strictly fold-internal shape prior!
        dtr_s, dva_all_s, _ = add_oof_shape_prior(df_b.loc[tr_i], df_b.loc[va_all], y_b[tr_i])
        va_clean_loc = (df_b.loc[va_all, "is_pure_clean"].to_numpy() == 1)

        Xtr = dtr_s[feat_b].to_numpy(dtype=np.float32)
        ytr = y_b[tr_i]
        atr = anchors[tr_i]
        wtr = w_b_all[tr_i]

        Xva_all = dva_all_s[feat_b].to_numpy(dtype=np.float32)
        ava_all = anchors[va_all]

        Xvac = Xva_all[va_clean_loc]
        yvac = y_b[va_all][va_clean_loc]
        avac = ava_all[va_clean_loc]
        wvac = w_b_all[va_all][va_clean_loc]

        # 1. XGBoost GPU L2 Residual
        m_xr = xgb.XGBRegressor(
            n_estimators=3200, learning_rate=0.025, max_depth=7, min_child_weight=25,
            subsample=0.8, colsample_bytree=0.70, reg_alpha=0.5, reg_lambda=3.0,
            tree_method="hist", device="cuda", early_stopping_rounds=80,
            eval_metric="rmse", random_state=42 + vf,
        )
        m_xr.fit(Xtr, ytr - atr, sample_weight=wtr, eval_set=[(Xvac, yvac - avac)], sample_weight_eval_set=[wvac], verbose=False)
        oof_b["xgb_res_gpu"][va_all] = np.clip(ava_all + m_xr.predict(Xva_all), 0.02, None)
        m_xr.save_model(str(out_dir / f"b_xgb_res_f{vf}.ubj"))
        print(f"    [B f{vf}] xgb_res={root_mean_squared_error(yvac, oof_b['xgb_res_gpu'][va_c]):.5f} ({time.time()-tf:.1f}s)", flush=True)

        # 2. XGBoost GPU Direct
        m_xd = xgb.XGBRegressor(
            n_estimators=3200, learning_rate=0.025, max_depth=8, min_child_weight=30,
            subsample=0.8, colsample_bytree=0.68, reg_alpha=1.0, reg_lambda=4.0,
            tree_method="hist", device="cuda", early_stopping_rounds=80,
            eval_metric="rmse", random_state=142 + vf,
        )
        m_xd.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xvac, yvac)], sample_weight_eval_set=[wvac], verbose=False)
        oof_b["xgb_dir_gpu"][va_all] = np.clip(m_xd.predict(Xva_all), 0.02, None)
        m_xd.save_model(str(out_dir / f"b_xgb_dir_f{vf}.ubj"))
        print(f"    [B f{vf}] xgb_dir={root_mean_squared_error(yvac, oof_b['xgb_dir_gpu'][va_c]):.5f} ({time.time()-tf:.1f}s)", flush=True)

        # 3. XGBoost GPU Pseudo-Huber Residual (tail-robust diversity!)
        m_xh = xgb.XGBRegressor(
            n_estimators=3200, learning_rate=0.025, max_depth=7, min_child_weight=30,
            subsample=0.8, colsample_bytree=0.70, reg_alpha=0.5, reg_lambda=3.5,
            objective="reg:pseudohubererror", huber_slope=0.6,
            tree_method="hist", device="cuda", early_stopping_rounds=80,
            eval_metric="rmse", random_state=242 + vf,
        )
        m_xh.fit(Xtr, ytr - atr, sample_weight=wtr, eval_set=[(Xvac, yvac - avac)], sample_weight_eval_set=[wvac], verbose=False)
        oof_b["xgb_huber_gpu"][va_all] = np.clip(ava_all + m_xh.predict(Xva_all), 0.02, None)
        m_xh.save_model(str(out_dir / f"b_xgb_huber_f{vf}.ubj"))
        print(f"    [B f{vf}] xgb_hub={root_mean_squared_error(yvac, oof_b['xgb_huber_gpu'][va_c]):.5f} ({time.time()-tf:.1f}s)", flush=True)

        # 4. CatBoost GPU Residual
        tr_pool_r = Pool(Xtr, ytr - atr, weight=wtr)
        va_pool_r = Pool(Xvac, yvac - avac, weight=wvac)
        m_cr = CatBoostRegressor(
            iterations=4500, learning_rate=0.035, depth=7, l2_leaf_reg=5.0,
            loss_function="RMSE", task_type="GPU", random_seed=42 + vf, verbose=False,
        )
        m_cr.fit(tr_pool_r, eval_set=va_pool_r, early_stopping_rounds=120, verbose=False)
        oof_b["cat_res_gpu"][va_all] = np.clip(ava_all + m_cr.predict(Xva_all), 0.02, None)
        m_cr.save_model(str(out_dir / f"b_cat_res_f{vf}.cbm"))
        print(f"    [B f{vf}] cat_res={root_mean_squared_error(yvac, oof_b['cat_res_gpu'][va_c]):.5f} ({time.time()-tf:.1f}s)", flush=True)

        # 5. CatBoost GPU Direct
        tr_pool_d = Pool(Xtr, ytr, weight=wtr)
        va_pool_d = Pool(Xvac, yvac, weight=wvac)
        m_cd = CatBoostRegressor(
            iterations=4500, learning_rate=0.035, depth=8, l2_leaf_reg=6.0,
            loss_function="RMSE", task_type="GPU", random_seed=142 + vf, verbose=False,
        )
        m_cd.fit(tr_pool_d, eval_set=va_pool_d, early_stopping_rounds=120, verbose=False)
        oof_b["cat_dir_gpu"][va_all] = np.clip(m_cd.predict(Xva_all), 0.02, None)
        m_cd.save_model(str(out_dir / f"b_cat_dir_f{vf}.cbm"))
        print(f"    [B f{vf}] cat_dir={root_mean_squared_error(yvac, oof_b['cat_dir_gpu'][va_c]):.5f} ({time.time()-tf:.1f}s)", flush=True)

        # 6. PyTorch CUDA Tabular ResNet Residual
        nn_m, mu, sd, _ = _train_torch_fold(
            Xtr, Xcat_b[tr_i], ytr - atr,
            Xvac, Xcat_b[va_c], yvac - avac,
            cat_cards=cat_cards_b, w_tr=wtr, task="reg", epochs=20, batch_size=1024, lr=2e-3, dim=192, dropout=0.15, seed=42 + vf,
        )
        oof_b["resnet_res_gpu"][va_all] = np.clip(ava_all + _predict_torch(nn_m, mu, sd, Xva_all, Xcat_b[va_all]), 0.02, None)
        save_torch_fold_to_dict(nn_b_weights, f"f{vf}_", nn_m, mu, sd)

        msg = " | ".join(f"{k}={root_mean_squared_error(yvac, oof_b[k][va_c]):.5f}" for k in b_names)
        print(f"  [GPU Task B V2] Fold {vf}: {msg} [{time.time()-tf:.1f}s]", flush=True)

    eval_b = clean_b.to_numpy()
    b_summary = {
        k: {
            "rmse": float(root_mean_squared_error(y_b[eval_b], oof_b[k][eval_b])),
            "r2": float(r2_score(y_b[eval_b], oof_b[k][eval_b])),
        }
        for k in b_names
    }
    print("[GPU Task B V2] Overall OOF:", json.dumps(b_summary, indent=2), flush=True)

    full_clean_b = clean_b.to_numpy() & (~f12_pre_split)
    _, _, full_shape_store = add_oof_shape_prior(df_b.loc[full_clean_b], df_b.iloc[:1], y_b[full_clean_b])

    np.savez_compressed(out_dir / "nn_task_b.npz", **nn_b_weights)
    np.savez_compressed(out_dir / "gpu_task_b_oof.npz", **{k: oof_b[k].astype(np.float32) for k in b_names})
    oof_b_df = df_b[["window_id", "feeder_id", "date", "hour", "load_mw", "is_pure_clean", "fold"]].copy()
    oof_b_df["gpu_b_ens"] = np.mean([oof_b[k] for k in b_names], axis=0)
    oof_b_df["gpu_b_ens"] = oof_b_df["gpu_b_ens"].fillna(df_b["anchor_hr"]).fillna(df_b["load_mw"])

    # ================= TASK A V2 (GPU XGB x2 + GPU CatBoost x2 + PyTorch ResNet) =================
    ta_raw = load_train_task_a_leakfree(data_dir / "train")
    ta_raw["window_id"] = -1
    daily_hist_a = build_daily_history_features(panel, shed_df, trip_df, weather_df, feeders, ta_raw)
    valid_c = ta_raw.dropna(subset=["complaints_00"])
    feeder_c_base = valid_c.groupby("feeder_id")["complaints_00"].median().to_dict()

    pred_b_for_a = oof_b_df[["window_id", "feeder_id", "date", "hour", "gpu_b_ens"]].rename(columns={"gpu_b_ens": "pred_demand_mw"})
    df_a = build_task_a_features(ta_raw, daily_hist_a, weather_df, feeders, calendar, pred_b_for_a, feeder_complaints_base=feeder_c_base)
    df_a["fold"] = assign_temporal_folds(df_a["date"])
    df_a = df_a[(df_a["fold"] >= 0) & (df_a["hist_days_avail"] >= 5) & df_a["complaints_00"].notna()].reset_index(drop=True)

    base_feat_a = get_task_a_feature_cols(df_a)
    feat_a = base_feat_a + ["te_feeder_trip", "te_feeder_blk_trip"]
    y_a = df_a["trip"].to_numpy(dtype=np.int8)
    folds_a = df_a["fold"].to_numpy()

    cat_cols_a = ["feeder_num", "gs_num", "category_num", "block", "dow"]
    cat_cards_a = [45, 6, 5, 4, 7]
    Xcat_a = np.column_stack([df_a[c].fillna(0).to_numpy(dtype=np.int64) for c in cat_cols_a])
    Xcat_a[:, 0] = np.clip(Xcat_a[:, 0] - 1, 0, 44)

    a_names = ["xgb_a_gpu", "xgb_a_d3_gpu", "cat_a_gpu", "cat_a_d4_gpu", "resnet_a_gpu"]
    oof_a = {k: np.zeros(len(df_a), dtype=np.float64) for k in a_names}
    nn_a_weights: Dict[str, np.ndarray] = {"n_folds": np.array([len(FOLD_BOUNDS)], dtype=np.int32)}

    def add_te(df_tr, df_va, yt, smooth=25.0):
        prior = float(np.mean(yt))
        tmp = df_tr[["feeder_id", "block"]].copy()
        tmp["y"] = yt
        f_agg = tmp.groupby("feeder_id")["y"].agg(["sum", "count"])
        f_te = ((f_agg["sum"] + smooth * prior) / (f_agg["count"] + smooth)).to_dict()
        fb_agg = tmp.groupby(["feeder_id", "block"])["y"].agg(["sum", "count"])
        fb_te = ((fb_agg["sum"] + smooth * prior) / (fb_agg["count"] + smooth)).to_dict()
        tr_o, va_o = df_tr.copy(), df_va.copy()
        tr_o["te_feeder_trip"] = tr_o["feeder_id"].map(f_te).fillna(prior)
        va_o["te_feeder_trip"] = va_o["feeder_id"].map(f_te).fillna(prior)
        tr_o["te_feeder_blk_trip"] = [fb_te.get((f, b), f_te.get(f, prior)) for f, b in zip(tr_o["feeder_id"], tr_o["block"])]
        va_o["te_feeder_blk_trip"] = [fb_te.get((f, b), f_te.get(f, prior)) for f, b in zip(va_o["feeder_id"], va_o["block"])]
        return tr_o, va_o, {"prior": prior, "f_te": f_te, "fb_te": {f"{k[0]}|{k[1]}": float(v) for k, v in fb_te.items()}}

    print(f"[GPU Task A V2] rows={len(df_a):,}, features={len(feat_a)}", flush=True)
    for vf in range(len(FOLD_BOUNDS)):
        tf = time.time()
        tr_m, va_m = get_purged_fold_masks(df_a["date"], folds_a, vf, purge_days=7)
        dtr, dva, _ = add_te(df_a.loc[tr_m], df_a.loc[va_m], y_a[tr_m])
        Xtr, Xva = dtr[feat_a].to_numpy(dtype=np.float32), dva[feat_a].to_numpy(dtype=np.float32)
        ytr, yva = y_a[tr_m], y_a[va_m]

        mx = xgb.XGBClassifier(
            n_estimators=2500, learning_rate=0.02, max_depth=5, min_child_weight=30,
            subsample=0.8, colsample_bytree=0.65, reg_alpha=1.0, reg_lambda=6.0,
            tree_method="hist", device="cuda", early_stopping_rounds=80,
            eval_metric="logloss", random_state=42 + vf,
        )
        mx.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        oof_a["xgb_a_gpu"][va_m] = mx.predict_proba(Xva)[:, 1]
        mx.save_model(str(out_dir / f"a_xgb_f{vf}.ubj"))

        mx3 = xgb.XGBClassifier(
            n_estimators=3000, learning_rate=0.02, max_depth=3, min_child_weight=50,
            subsample=0.8, colsample_bytree=0.58, reg_alpha=2.0, reg_lambda=12.0,
            tree_method="hist", device="cuda", early_stopping_rounds=90,
            eval_metric="logloss", random_state=142 + vf,
        )
        mx3.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        oof_a["xgb_a_d3_gpu"][va_m] = mx3.predict_proba(Xva)[:, 1]
        mx3.save_model(str(out_dir / f"a_xgb_d3_f{vf}.ubj"))

        mc = CatBoostClassifier(
            iterations=3200, learning_rate=0.025, depth=6, l2_leaf_reg=8.0,
            loss_function="Logloss", eval_metric="Logloss", task_type="GPU",
            random_seed=42 + vf, verbose=False,
        )
        mc.fit(Xtr, ytr, eval_set=(Xva, yva), early_stopping_rounds=100, verbose=False)
        oof_a["cat_a_gpu"][va_m] = mc.predict_proba(Xva)[:, 1]
        mc.save_model(str(out_dir / f"a_cat_f{vf}.cbm"))

        mc4 = CatBoostClassifier(
            iterations=3200, learning_rate=0.025, depth=4, l2_leaf_reg=12.0,
            loss_function="Logloss", eval_metric="Logloss", task_type="GPU",
            random_seed=142 + vf, verbose=False,
        )
        mc4.fit(Xtr, ytr, eval_set=(Xva, yva), early_stopping_rounds=100, verbose=False)
        oof_a["cat_a_d4_gpu"][va_m] = mc4.predict_proba(Xva)[:, 1]
        mc4.save_model(str(out_dir / f"a_cat_d4_f{vf}.cbm"))

        nn_a, mu_a, sd_a, _ = _train_torch_fold(
            Xtr, Xcat_a[tr_m], ytr,
            Xva, Xcat_a[va_m], yva,
            cat_cards=cat_cards_a, task="clf", epochs=22, batch_size=512, lr=1.5e-3, dim=128, dropout=0.25, seed=42 + vf,
        )
        oof_a["resnet_a_gpu"][va_m] = expit(_predict_torch(nn_a, mu_a, sd_a, Xva, Xcat_a[va_m]))
        save_torch_fold_to_dict(nn_a_weights, f"f{vf}_", nn_a, mu_a, sd_a)

        msg = " | ".join(f"{k}={roc_auc_score(yva, oof_a[k][va_m]):.4f}" for k in a_names)
        print(f"  [GPU Task A V2] Fold {vf}: AUC {msg} [{time.time()-tf:.1f}s]", flush=True)

    a_summary = {k: {"auc": float(roc_auc_score(y_a, oof_a[k])), "logloss": float(log_loss(y_a, oof_a[k]))} for k in a_names}
    print("[GPU Task A V2] Overall OOF:", json.dumps(a_summary, indent=2), flush=True)

    _, _, full_te = add_te(df_a, df_a.iloc[:1], y_a)
    np.savez_compressed(out_dir / "nn_task_a.npz", **nn_a_weights)
    np.savez_compressed(out_dir / "gpu_task_a_oof.npz", **{k: oof_a[k].astype(np.float32) for k in a_names})

    meta = {
        "version": "v2",
        "feat_b": feat_b,
        "cat_cols_b": cat_cols_b,
        "b_names": b_names,
        "shape_store": full_shape_store,
        "feat_a": feat_a,
        "cat_cols_a": cat_cols_a,
        "a_names": a_names,
        "full_te": full_te,
        "feeder_complaints_base": {k: float(v) for k, v in feeder_c_base.items()},
        "task_b_metrics": b_summary,
        "task_a_metrics": a_summary,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(out_dir / "gpu_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    with zipfile.ZipFile("/content/gpu_artifacts.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in out_dir.iterdir():
            zf.write(fp, fp.name)
    sz = os.path.getsize("/content/gpu_artifacts.zip") / (1024 * 1024)
    print(f"[Colab GPU V2] ALL DONE in {time.time()-t0:.1f}s! Bundle: /content/gpu_artifacts.zip ({sz:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
