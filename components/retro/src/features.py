"""
Technoverse 5.0 "FEEDER-24" — Shared, Leak-Free Feature Engineering Pipeline (v3).

Every feature for a target day `d` uses STRICTLY:
  - Preceding 7 days of cleaned history: [d - 7 days, d - 1 hour]
    (meter_readings, shedding_log, trip_log, observed weather)
  - Target-day weather [d 00:00, d 23:00]
  - Static metadata: feeders.csv, calendar.csv
  - For Task A: 00:00 snapshot `complaints_24h` + stacked OOF/predicted Task B demand

Backward-compatible with v2_bundle.joblib (all v2 feature names preserved) while
adding v3 heatwave/thermal-inertia, Ramadan/holiday-transition, exponentially
weighted trend, pre-midnight short-horizon electrical stress, and equipment-failure
features. Guarantees bit-for-bit parity (max abs diff < 1e-12) between continuous
train/ and isolated validation or unseen test/ folders.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CATEGORY_MAP = {"residential": 0, "commercial": 1, "industrial": 2, "mixed": 3}
LOSS_BAND_MAP = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
STATION_MAP = {"GS1": 0, "GS2": 1, "GS3": 2, "GS4": 3, "GS5": 4}
CAUSE_MAP = {"none": 0, "overload": 1, "equipment": 2, "weather": 3, "unknown": 4}


def _add_static_feeder_features(df: pd.DataFrame, feeders: pd.DataFrame, target_date: pd.Timestamp) -> pd.DataFrame:
    f = feeders[
        [
            "feeder_id",
            "grid_station",
            "category",
            "critical",
            "capacity_mw",
            "transformer_age_years",
            "loss_band",
            "priority_weight",
            "commissioned_dt",
        ]
    ].copy()
    f["feeder_idx"] = f["feeder_id"].str.extract(r"(\d+)").astype(int) - 1
    f["station_idx"] = f["grid_station"].map(STATION_MAP).fillna(-1).astype(int)
    f["category_idx"] = f["category"].map(CATEGORY_MAP).fillna(-1).astype(int)
    f["loss_band_ord"] = f["loss_band"].map(LOSS_BAND_MAP).fillna(-1).astype(int)
    f["commissioned_age_years"] = ((target_date - f["commissioned_dt"]).dt.days / 365.25).clip(lower=0.0)
    f = f.drop(columns=["commissioned_dt"])
    return df.merge(f, on="feeder_id", how="left")


def _build_calendar_lookup(calendar: pd.DataFrame) -> pd.DataFrame:
    cal = calendar[["date", "is_holiday", "ramadan"]].copy()
    cal["date_dt"] = pd.to_datetime(cal["date"])
    cal = cal.sort_values("date_dt").reset_index(drop=True)
    cal["prev_day_is_holiday"] = cal["is_holiday"].shift(1).fillna(0).astype(int)
    cal["next_day_is_holiday"] = cal["is_holiday"].shift(-1).fillna(0).astype(int)
    cal["is_ramadan_prev_day"] = cal["ramadan"].shift(1).fillna(0).astype(int)
    cal["is_ramadan_next_day"] = cal["ramadan"].shift(-1).fillna(0).astype(int)
    cal["is_ramadan_boundary"] = (
        (cal["ramadan"] != cal["is_ramadan_prev_day"]) | (cal["ramadan"] != cal["is_ramadan_next_day"])
    ).astype(int)
    cal["dow"] = cal["date_dt"].dt.dayofweek
    cal["is_friday"] = (cal["dow"] == 4).astype(int)
    cal["is_saturday"] = (cal["dow"] == 5).astype(int)
    cal["is_sunday"] = (cal["dow"] == 6).astype(int)
    cal["is_weekend"] = (cal["dow"] >= 5).astype(int)
    cal["is_offday"] = ((cal["is_holiday"] == 1) | (cal["is_sunday"] == 1)).astype(int)
    cal["month"] = cal["date_dt"].dt.month
    doy = cal["date_dt"].dt.dayofyear
    cal["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    cal["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    return cal


def _enrich_weather_hourly(w: pd.DataFrame) -> pd.DataFrame:
    out = w.sort_values("ts_pkt").copy()
    t = out["temp_c"].values
    h = out["humidity"].values
    extra = {
        "date": out["ts_pkt"].dt.strftime("%Y-%m-%d").values,
        "hour": out["ts_pkt"].dt.hour.values,
        "block": (out["ts_pkt"].dt.hour.values // 6),
        "cdh_22": np.maximum(0.0, t - 22.0),
        "cdh_24": np.maximum(0.0, t - 24.0),
        "cdh_26": np.maximum(0.0, t - 26.0),
        "cdh_30": np.maximum(0.0, t - 30.0),
        "heatwave_sq": np.maximum(0.0, t - 38.0) ** 2,
        "is_heatwave_40": (t >= 40.0).astype(int),
        "hdh_16": np.maximum(0.0, 16.0 - t),
        "temp_x_hum": t * h / 100.0,
        "dew_point_approx": t - (100.0 - h) / 5.0,
        "heat_index": t + 0.08 * h * np.maximum(0.0, t - 20.0) / 10.0,
        # Thermal inertia lags & rolling windows seamlessly across [d-1, d]
        "temp_lag_1h": out["temp_c"].shift(1).bfill().values,
        "temp_lag_3h": out["temp_c"].shift(3).bfill().values,
        "temp_roll3h": out["temp_c"].rolling(3, min_periods=1).mean().values,
        "temp_roll_6h_mean": out["temp_c"].rolling(6, min_periods=1).mean().values,
        "hum_roll3h": out["humidity"].rolling(3, min_periods=1).mean().values,
        "temp_roll24_max": out["temp_c"].rolling(24, min_periods=1).max().values,
        "temp_roll24_min": out["temp_c"].rolling(24, min_periods=1).min().values,
        "temp_roll24_mean": out["temp_c"].rolling(24, min_periods=1).mean().values,
    }
    return pd.concat([out.reset_index(drop=True), pd.DataFrame(extra)], axis=1)


def _ensure_calendar_covers_window(cal_lookup: pd.DataFrame, target_date: pd.Timestamp) -> pd.DataFrame:
    """
    Guarantee cal_lookup covers [target_date - 8d, target_date + 2d] so unseen judge dates
    beyond calendar.csv safely default holiday/Ramadan flags to 0 with exact dow/seasonality.
    Returns cal_lookup unchanged when all dates are already covered (bit-for-bit identical).
    """
    needed = pd.date_range(target_date - pd.Timedelta(days=8), target_date + pd.Timedelta(days=2), freq="D")
    needed_strs = set(needed.strftime("%Y-%m-%d"))
    existing_strs = set(cal_lookup["date"].values)
    if needed_strs.issubset(existing_strs):
        return cal_lookup

    missing_dts = [d for d in needed if d.strftime("%Y-%m-%d") not in existing_strs]
    extra = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in missing_dts],
        "is_holiday": 0,
        "ramadan": 0,
    })
    combined = pd.concat([cal_lookup[["date", "is_holiday", "ramadan"]], extra], ignore_index=True)
    return _build_calendar_lookup(combined)


def _compute_window_features_single(
    hist_meter: pd.DataFrame,
    win_weather: pd.DataFrame,
    hist_trip: pd.DataFrame,
    feeders: pd.DataFrame,
    cal_lookup: pd.DataFrame,
    target_date: pd.Timestamp,
    task_a_target: pd.DataFrame | None = None,
    task_b_target: pd.DataFrame | None = None,
) -> Tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """
    Core single-window feature builder (strictly <= 7-day history + target weather).
    """
    cal_lookup = _ensure_calendar_covers_window(cal_lookup, target_date)
    tdate_str = target_date.strftime("%Y-%m-%d")
    h_start = target_date - pd.Timedelta(days=7)

    hm = hist_meter[(hist_meter["ts_pkt"] >= h_start) & (hist_meter["ts_pkt"] < target_date)].copy()
    hm["hour"] = hm["ts_pkt"].dt.hour
    hm["block"] = hm["hour"] // 6
    hm["date"] = hm["ts_pkt"].dt.strftime("%Y-%m-%d")
    hm["days_ago"] = ((target_date - hm["ts_pkt"].dt.floor("D")).dt.days).astype(int)  # 1..7

    cal_small = cal_lookup[["date", "is_holiday", "ramadan", "is_offday"]]
    hm = hm.merge(cal_small, on="date", how="left")

    t_cal_row = cal_lookup[cal_lookup["date"] == tdate_str]
    target_is_offday = int(t_cal_row["is_offday"].iloc[0]) if len(t_cal_row) else int(target_date.dayofweek == 6)

    hist_dates_df = cal_lookup[(cal_lookup["date_dt"] >= h_start) & (cal_lookup["date_dt"] < target_date)]
    hist7d_holiday_frac = float(hist_dates_df["is_holiday"].mean()) if len(hist_dates_df) else 0.0
    hist7d_ramadan_frac = float(hist_dates_df["ramadan"].mean()) if len(hist_dates_df) else 0.0

    cap_map = feeders.set_index("feeder_id")["capacity_mw"].to_dict()
    gs_map = feeders.set_index("feeder_id")["grid_station"].to_dict()
    cat_map = feeders.set_index("feeder_id")["category"].to_dict()
    hm["cap"] = hm["feeder_id"].map(cap_map)
    hm["grid_station"] = hm["feeder_id"].map(gs_map)
    hm["category"] = hm["feeder_id"].map(cat_map)
    hm["is_overload"] = (hm["load"] > hm["cap"]).astype(float)
    hm["is_highload"] = (hm["load"] > 0.85 * hm["cap"]).astype(float)
    hm["is_last24"] = hm["days_ago"] == 1
    hm["is_last72"] = hm["days_ago"] <= 3
    hm["is_prev4d"] = hm["days_ago"] >= 4
    hm["volt_valid"] = np.where(hm["voltage_kv"] > 1.0, hm["voltage_kv"], np.nan)
    hm["volt_sag_105"] = ((hm["volt_valid"] < 10.5) & hm["volt_valid"].notna()).astype(float)
    hm["volt_sag_102"] = ((hm["volt_valid"] < 10.2) & hm["volt_valid"].notna()).astype(float)
    # Electrical impedance proxy: voltage drop per MW on energized hours (load > 0.2 MW)
    hm["v_drop_per_mw"] = np.where(
        hm["volt_valid"].notna() & (hm["load"] > 0.2),
        (11.0 - hm["volt_valid"]) / np.maximum(hm["load"], 0.2),
        np.nan,
    )
    # Switching / CLPU restoration cycles: 0 -> >0 load transitions per feeder
    hm = hm.sort_values(["feeder_id", "ts_pkt"]).reset_index(drop=True)
    prev_load = hm.groupby("feeder_id")["load"].shift(1)
    hm["is_switch_cycle"] = ((prev_load <= 0.05) & (hm["load"] > 0.05)).astype(float)

    f_vmed = hm.groupby("feeder_id")["volt_valid"].transform("median")
    hm["volt_sag_rel"] = ((hm["volt_valid"] < (f_vmed - 0.30)) & hm["volt_valid"].notna()).astype(float)
    hm["volt_sag_05"] = ((hm["volt_valid"] < (f_vmed - 0.50)) & hm["volt_valid"].notna()).astype(float)

    # Weather features (7d history + target day)
    ww = _enrich_weather_hourly(win_weather)
    w_hist = ww[(ww["ts_pkt"] >= h_start) & (ww["ts_pkt"] < target_date)].copy()
    w_tgt = ww[(ww["ts_pkt"] >= target_date) & (ww["ts_pkt"] < target_date + pd.Timedelta(days=1))].copy()
    w_hist = w_hist.merge(cal_small[["date", "is_offday"]], on="date", how="left")

    hist7d_temp_mean = float(w_hist["temp_c"].mean()) if len(w_hist) else np.nan
    hist7d_temp_max = float(w_hist["temp_c"].max()) if len(w_hist) else np.nan
    hist7d_avg_daily_max = float(w_hist.groupby("date")["temp_c"].max().mean()) if len(w_hist) else np.nan
    hist7d_hum_mean = float(w_hist["humidity"].mean()) if len(w_hist) else np.nan
    hist7d_rain_sum = float(w_hist["rain_mm"].sum()) if len(w_hist) else 0.0
    w_h24 = w_hist[w_hist["ts_pkt"] >= target_date - pd.Timedelta(days=1)]
    hist24h_rain_sum = float(w_h24["rain_mm"].sum()) if len(w_h24) else 0.0
    hist24h_temp_max = float(w_h24["temp_c"].max()) if len(w_h24) else np.nan

    w_hist_hr_temp = w_hist.groupby("hour")["temp_c"].mean()
    w_hist_hr_cdh24 = w_hist.groupby("hour")["cdh_24"].mean()
    w_hist_hr_hum = w_hist.groupby("hour")["humidity"].mean()
    w_hist_dt = w_hist[w_hist["is_offday"] == target_is_offday]
    w_hist_dt_temp = w_hist_dt.groupby("hour")["temp_c"].mean() if len(w_hist_dt) else w_hist_hr_temp
    w_hist_dt_cdh24 = w_hist_dt.groupby("hour")["cdh_24"].mean() if len(w_hist_dt) else w_hist_hr_cdh24
    w_hist_1d_temp = w_h24.set_index("hour")["temp_c"]
    w_hist_7d_temp = w_hist[w_hist["ts_pkt"] < h_start + pd.Timedelta(days=1)].set_index("hour")["temp_c"]

    day_temp_max = float(w_tgt["temp_c"].max()) if len(w_tgt) else np.nan
    day_temp_min = float(w_tgt["temp_c"].min()) if len(w_tgt) else np.nan
    day_temp_mean = float(w_tgt["temp_c"].mean()) if len(w_tgt) else np.nan
    day_temp_range = day_temp_max - day_temp_min
    day_hum_mean = float(w_tgt["humidity"].mean()) if len(w_tgt) else np.nan
    day_rain_sum = float(w_tgt["rain_mm"].sum()) if len(w_tgt) else 0.0
    day_wind_max = float(w_tgt["wind_kmh"].max()) if len(w_tgt) else np.nan

    # Feeder-level 7d, 72h, 24h, 12h, 6h, 3h meter aggregates
    g7 = hm.groupby("feeder_id")
    f_agg_7d = g7.agg(
        f_load_7d_mean=("load_despiked", "mean"),
        f_load_7d_median=("load_despiked", "median"),
        f_load_7d_std=("load_despiked", "std"),
        f_load_7d_max=("load_despiked", "max"),
        f_volt_7d_mean=("volt_valid", "mean"),
        f_volt_7d_min=("volt_valid", "min"),
        f_volt_7d_std=("volt_valid", "std"),
        f_volt_sag_105_7d=("volt_sag_105", "sum"),
        f_volt_sag_rel_7d=("volt_sag_rel", "sum"),
        f_volt_sag_05_7d=("volt_sag_05", "sum"),
        f_volt_7d_med=("volt_valid", "median"),
        v_drop_per_mw_7d_mean=("v_drop_per_mw", "mean"),
        switch_cycles_7d=("is_switch_cycle", "sum"),
        f_stuck_hrs_7d=("is_stuck", "sum"),
        f_missing_hrs_7d=("is_missing", "sum"),
        f_outage_hrs_7d=("is_outage_obs", "sum"),
        f_shed_hrs_7d=("shed_overlap", "sum"),
        f_pickup_cnt_7d=("is_pickup_hour", "sum"),
        f_overload_hrs_7d=("is_overload", "sum"),
        f_highload_hrs_7d=("is_highload", "sum"),
    )
    f_agg_7d["f_load_7d_p95"] = g7["load_despiked"].quantile(0.95)
    f_agg_7d["f_volt_7d_p05"] = g7["volt_valid"].quantile(0.05)
    f_agg_7d["v_drop_per_mw_7d_p90"] = g7["v_drop_per_mw"].quantile(0.90)

    # Peak 18:00-21:00 load ratio per feeder over 7d
    hm_pk = hm[hm["hour"].isin([18, 19, 20, 21])]
    f_pk_mean = hm_pk.groupby("feeder_id")["load_despiked"].mean().rename("f_load_peak18_21_mean")
    f_agg_7d = f_agg_7d.join(f_pk_mean)
    f_agg_7d["feeder_peak_18_21_ratio"] = f_agg_7d["f_load_peak18_21_mean"] / (f_agg_7d["f_load_7d_mean"].abs() + 1e-4)

    g72 = hm[hm["is_last72"]].groupby("feeder_id")
    f_agg_72 = g72.agg(
        f_volt_72h_mean=("volt_valid", "mean"),
        f_volt_72h_min=("volt_valid", "min"),
        f_volt_72h_std=("volt_valid", "std"),
        f_pickup_cnt_72h=("is_pickup_hour", "sum"),
        f_overload_hrs_72h=("is_overload", "sum"),
        switch_cycles_72h=("is_switch_cycle", "sum"),
    )
    f_agg_72["f_volt_72h_p05"] = g72["volt_valid"].quantile(0.05)

    hm_24 = hm[hm["is_last24"]]
    g24 = hm_24.groupby("feeder_id")
    f_agg_24 = g24.agg(
        f_load_24h_mean=("load_despiked", "mean"),
        f_load_24h_max=("load_despiked", "max"),
        f_volt_24h_mean=("volt_valid", "mean"),
        f_volt_24h_min=("volt_valid", "min"),
        f_volt_24h_std=("volt_valid", "std"),
        f_volt_sag_105_24h=("volt_sag_105", "sum"),
        f_volt_sag_102_24h=("volt_sag_102", "sum"),
        f_volt_sag_rel_24h=("volt_sag_rel", "sum"),
        f_volt_sag_05_24h=("volt_sag_05", "sum"),
        v_drop_per_mw_24h_mean=("v_drop_per_mw", "mean"),
        switch_cycles_24h=("is_switch_cycle", "sum"),
        f_stuck_hrs_24h=("is_stuck", "sum"),
        f_missing_hrs_24h=("is_missing", "sum"),
        f_outage_hrs_24h=("is_outage_obs", "sum"),
        f_shed_hrs_24h=("shed_overlap", "sum"),
        f_pickup_cnt_24h=("is_pickup_hour", "sum"),
        f_overload_hrs_24h=("is_overload", "sum"),
        f_highload_hrs_24h=("is_highload", "sum"),
    )
    f_agg_24["f_volt_24h_p05"] = g24["volt_valid"].quantile(0.05)
    f_agg_24["v_drop_per_mw_24h_p90"] = g24["v_drop_per_mw"].quantile(0.90)

    # Pre-midnight short-horizon 12h & 6h electrical stress (targets Block 0 & Block 1 FNs!)
    hm_last12 = hm[hm["ts_pkt"] >= target_date - pd.Timedelta(hours=12)]
    g12 = hm_last12.groupby("feeder_id")
    f_agg_12h = g12.agg(
        f_volt_last12h_mean=("volt_valid", "mean"),
        f_volt_last12h_min=("volt_valid", "min"),
        f_volt_last12h_std=("volt_valid", "std"),
        f_volt_sag105_12h=("volt_sag_105", "sum"),
        f_volt_sag102_12h=("volt_sag_102", "sum"),
        f_volt_sag05_12h=("volt_sag_05", "sum"),
        switch_cycles_12h=("is_switch_cycle", "sum"),
        f_stuck_hrs_12h=("is_stuck", "sum"),
        f_missing_hrs_12h=("is_missing", "sum"),
    )
    f_agg_12h["f_volt_last12h_p05"] = g12["volt_valid"].quantile(0.05)

    hm_last6 = hm[hm["ts_pkt"] >= target_date - pd.Timedelta(hours=6)]
    g6 = hm_last6.groupby("feeder_id")
    f_agg_6h = g6.agg(
        f_load_last6h_mean=("load_despiked", "mean"),
        f_volt_last6h_mean=("volt_valid", "mean"),
        f_volt_last6h_min=("volt_valid", "min"),
        f_volt_last6h_std=("volt_valid", "std"),
        f_volt_sag105_6h=("volt_sag_105", "sum"),
        f_volt_sag05_6h=("volt_sag_05", "sum"),
    )
    f_agg_6h["f_volt_last6h_p05"] = g6["volt_valid"].quantile(0.05)

    hm_last3 = hm[hm["ts_pkt"] >= target_date - pd.Timedelta(hours=3)]
    f_agg_3h = hm_last3.groupby("feeder_id").agg(f_load_last3h_mean=("load_despiked", "mean"))

    # Station-level 24h voltage sag counts (contagion)
    st_sag_24 = hm_24.groupby("grid_station").agg(
        st_volt_sag105_24h=("volt_sag_105", "sum"),
        st_volt_sag05_24h=("volt_sag_05", "sum"),
    ).reset_index()

    f_hist = f_agg_7d.join(f_agg_72).join(f_agg_24).join(f_agg_12h).join(f_agg_6h).join(f_agg_3h).reset_index()
    f_hist["f_volt_drop_24h"] = f_hist["f_volt_24h_mean"] - f_hist["f_volt_7d_mean"]
    f_hist["f_volt_std_12h_to_7d_ratio"] = f_hist["f_volt_last12h_std"] / (f_hist["f_volt_7d_std"].fillna(0.0) + 1e-4)
    f_hist["v_min_6h_minus_7d_med"] = f_hist["f_volt_last6h_min"] - f_hist["f_volt_7d_med"]
    f_hist["v_drop_per_mw_24h_vs_7d_ratio"] = f_hist["v_drop_per_mw_24h_mean"] / (f_hist["v_drop_per_mw_7d_mean"].abs() + 0.05)
    f_hist["f_load_24h_vs_7d"] = f_hist["f_load_24h_mean"] - f_hist["f_load_7d_mean"]
    f_hist["f_load_24h_to_7d_ratio"] = f_hist["f_load_24h_mean"] / (f_hist["f_load_7d_mean"].abs() + 1e-4)
    f_hist["f_missing_frac_7d"] = f_hist["f_missing_hrs_7d"] / 168.0
    f_hist["f_missing_frac_24h"] = f_hist["f_missing_hrs_24h"] / 24.0
    f_hist["f_stuck_frac_7d"] = f_hist["f_stuck_hrs_7d"] / 168.0
    f_hist["f_stuck_frac_24h"] = f_hist["f_stuck_hrs_24h"] / 24.0

    # Leave-one-out peer station & peer category 24h vs 7d demand shift (reveals surge even if feeder was shed!)
    f_peer = f_hist[["feeder_id", "f_load_24h_mean", "f_load_7d_mean"]].copy()
    f_peer["grid_station"] = f_peer["feeder_id"].map(gs_map)
    f_peer["category"] = f_peer["feeder_id"].map(cat_map)
    st_tot_24 = f_peer.groupby("grid_station")["f_load_24h_mean"].transform("sum")
    st_tot_7d = f_peer.groupby("grid_station")["f_load_7d_mean"].transform("sum")
    cat_tot_24 = f_peer.groupby("category")["f_load_24h_mean"].transform("sum")
    cat_tot_7d = f_peer.groupby("category")["f_load_7d_mean"].transform("sum")
    f_hist["peer_st_24h_vs_7d_ratio"] = (
        (st_tot_24 - f_peer["f_load_24h_mean"].fillna(0.0))
        / np.maximum(st_tot_7d - f_peer["f_load_7d_mean"].fillna(0.0), 0.1)
    ).values
    f_hist["peer_cat_24h_vs_7d_ratio"] = (
        (cat_tot_24 - f_peer["f_load_24h_mean"].fillna(0.0))
        / np.maximum(cat_tot_7d - f_peer["f_load_7d_mean"].fillna(0.0), 0.1)
    ).values

    cal_keep = [
        "date", "is_holiday", "ramadan", "prev_day_is_holiday", "next_day_is_holiday",
        "is_ramadan_prev_day", "is_ramadan_next_day", "is_ramadan_boundary",
        "dow", "is_friday", "is_saturday", "is_sunday", "is_weekend",
        "month", "doy_sin", "doy_cos",
    ]

    # ------------------------------------------------------------------
    # TASK B FEATURES (Feeder x Hour)
    # ------------------------------------------------------------------
    feat_b = None
    if task_b_target is not None and len(task_b_target) > 0:
        fb = task_b_target.copy()
        fb = _add_static_feeder_features(fb, feeders, target_date)
        fb = fb.merge(cal_lookup[cal_keep], on="date", how="left")

        w_ts_map = w_hist.set_index("ts_pkt")[["temp_c", "humidity", "cdh_24"]]
        hm_w = hm.merge(w_ts_map, left_on="ts_pkt", right_index=True, how="left")
        hm_clean = hm_w[hm_w["load_despiked"].notna()].copy()
        # Strictly clean non-outage, non-stuck, non-CLPU days for weather alignment & last-clean anchor
        hm_strict = hm_clean[~hm_clean["is_pickup_hour"]].copy()

        # Exponential recency weight over days_ago 1..7 (higher weight on recent d-1..d-3!)
        hm_clean["ewm_w"] = np.exp(-0.35 * (hm_clean["days_ago"].values - 1.0))
        hm_clean["ewm_wl"] = hm_clean["ewm_w"].values * hm_clean["load_despiked"].values

        fh_7d = hm_w.groupby(["feeder_id", "hour"]).agg(
            load_hr_7d_mean=("load_despiked", "mean"),
            load_hr_7d_median=("load_despiked", "median"),
            load_hr_7d_std=("load_despiked", "std"),
            load_hr_7d_min=("load_despiked", "min"),
            load_hr_7d_max=("load_despiked", "max"),
            volt_hr_7d_mean=("volt_valid", "mean"),
            shed_hr_7d_cnt=("is_shed", "sum"),
        ).reset_index()

        fh_ewm = hm_clean.groupby(["feeder_id", "hour"]).agg(
            _ewm_num=("ewm_wl", "sum"),
            _ewm_den=("ewm_w", "sum"),
            clean_obs_temp_7d=("temp_c", "mean"),
            clean_obs_cdh24_7d=("cdh_24", "mean"),
        ).reset_index()
        fh_ewm["load_hr_ewm_7d"] = fh_ewm["_ewm_num"] / np.maximum(fh_ewm["_ewm_den"], 1e-8)
        fh_ewm = fh_ewm.drop(columns=["_ewm_num", "_ewm_den"])

        # Strictly clean (non-CLPU) weather alignment + most recent clean same-hour observation
        if len(hm_strict) > 0:
            fh_strict = hm_strict.groupby(["feeder_id", "hour"]).agg(
                clean_7d_same_hr_temp=("temp_c", "mean"),
                clean_7d_same_hr_hum=("humidity", "mean"),
                clean_7d_same_hr_cnt=("load_despiked", "count"),
                days_since_last_clean_same_hr=("days_ago", "min"),
            ).reset_index()
            hm_strict_last = (
                hm_strict.sort_values("days_ago")
                .groupby(["feeder_id", "hour"], as_index=False)
                .first()[["feeder_id", "hour", "load_despiked", "temp_c"]]
                .rename(columns={"load_despiked": "last_clean_same_hr_load", "temp_c": "last_clean_same_hr_temp"})
            )
            fh_strict = fh_strict.merge(hm_strict_last, on=["feeder_id", "hour"], how="left")
        else:
            fh_strict = pd.DataFrame(
                columns=[
                    "feeder_id", "hour", "clean_7d_same_hr_temp", "clean_7d_same_hr_hum",
                    "clean_7d_same_hr_cnt", "days_since_last_clean_same_hr",
                    "last_clean_same_hr_load", "last_clean_same_hr_temp",
                ]
            )

        fh_3d = (
            hm[hm["is_last72"]]
            .groupby(["feeder_id", "hour"])["load_despiked"]
            .mean()
            .rename("load_hr_3d_mean")
            .reset_index()
        )
        fh_prev4 = (
            hm[hm["is_prev4d"]]
            .groupby(["feeder_id", "hour"])["load_despiked"]
            .mean()
            .rename("load_hr_prev4d_mean")
            .reset_index()
        )
        fh_match = (
            hm_w[hm_w["is_offday"] == target_is_offday]
            .groupby(["feeder_id", "hour"])
            .agg(
                load_hr_daytype_mean=("load_despiked", "mean"),
                load_hr_daytype_median=("load_despiked", "median"),
            )
            .reset_index()
        )
        fh_match_clean_t = (
            hm_clean[hm_clean["is_offday"] == target_is_offday]
            .groupby(["feeder_id", "hour"])
            .agg(clean_obs_temp_dt=("temp_c", "mean"))
            .reset_index()
        )
        fh_work = (
            hm[hm["is_offday"] == 0]
            .groupby(["feeder_id", "hour"])["load_despiked"]
            .mean()
            .rename("load_hr_workday_mean")
            .reset_index()
        )

        lag_piv = hm.pivot_table(index=["feeder_id", "hour"], columns="days_ago", values="load_despiked", aggfunc="first")
        lag_df = pd.DataFrame(index=lag_piv.index)
        for d_lag in [1, 2, 3, 7]:
            lag_df[f"load_lag_{d_lag}d"] = lag_piv[d_lag] if d_lag in lag_piv.columns else np.nan
        lag_df = lag_df.reset_index()

        fh_base_hr = fh_7d[["feeder_id", "hour", "load_hr_7d_mean"]]
        nbrs = {}
        for off, colname in [(-1, "load_prev_hr_7d_mean"), (1, "load_next_hr_7d_mean"), (-2, "load_prev2_hr_7d_mean"), (2, "load_next2_hr_7d_mean")]:
            tmp = fh_base_hr.copy()
            tmp["hour"] = (tmp["hour"] - off) % 24
            nbrs[colname] = tmp.rename(columns={"load_hr_7d_mean": colname})

        fh_st = fh_7d.merge(feeders[["feeder_id", "grid_station"]], on="feeder_id", how="left")
        st_hr = fh_st.groupby(["grid_station", "hour"])["load_hr_7d_mean"].sum().rename("st_load_hr_7d_sum").reset_index()

        # Leave-one-out peer same-hour yesterday vs 7d ratio on same grid station
        fh_peer_hr = fh_st[["feeder_id", "grid_station", "hour", "load_hr_7d_mean"]].merge(
            lag_df[["feeder_id", "hour", "load_lag_1d"]], on=["feeder_id", "hour"], how="left"
        )
        _st_l1 = fh_peer_hr.groupby(["grid_station", "hour"])["load_lag_1d"].transform("sum")
        _st_l7 = fh_peer_hr.groupby(["grid_station", "hour"])["load_hr_7d_mean"].transform("sum")
        fh_peer_hr["peer_st_hr_24h_vs_7d"] = (
            (_st_l1 - fh_peer_hr["load_lag_1d"].fillna(0.0))
            / np.maximum(_st_l7 - fh_peer_hr["load_hr_7d_mean"].fillna(0.0), 0.1)
        )

        fb = fb.merge(fh_7d, on=["feeder_id", "hour"], how="left")
        fb = fb.merge(fh_ewm, on=["feeder_id", "hour"], how="left")
        fb = fb.merge(fh_strict, on=["feeder_id", "hour"], how="left")
        fb = fb.merge(fh_3d, on=["feeder_id", "hour"], how="left")
        fb = fb.merge(fh_prev4, on=["feeder_id", "hour"], how="left")
        fb = fb.merge(fh_match, on=["feeder_id", "hour"], how="left")
        fb = fb.merge(fh_match_clean_t, on=["feeder_id", "hour"], how="left")
        fb = fb.merge(fh_work, on=["feeder_id", "hour"], how="left")
        fb = fb.merge(lag_df, on=["feeder_id", "hour"], how="left")
        fb = fb.merge(fh_peer_hr[["feeder_id", "hour", "peer_st_hr_24h_vs_7d"]], on=["feeder_id", "hour"], how="left")
        for ndf in nbrs.values():
            fb = fb.merge(ndf, on=["feeder_id", "hour"], how="left")
        fb = fb.merge(st_hr, on=["grid_station", "hour"], how="left")
        fb = fb.merge(f_hist, on="feeder_id", how="left")

        w_tgt_s = w_tgt.sort_values("hour").copy()
        w_tgt_s["cum_cdh24_today"] = w_tgt_s["cdh_24"].cumsum()
        peak_temp_hr = int(w_tgt_s.loc[w_tgt_s["temp_c"].idxmax(), "hour"]) if len(w_tgt_s) else 15
        w_tgt_s["hr_minus_peak_temp_hr"] = w_tgt_s["hour"] - peak_temp_hr
        w_tgt_s["temp_hr_vs_7d"] = w_tgt_s["temp_c"] - w_tgt_s["hour"].map(w_hist_hr_temp)
        w_tgt_s["temp_hr_vs_dt"] = w_tgt_s["temp_c"] - w_tgt_s["hour"].map(w_hist_dt_temp)
        w_tgt_s["cdh24_hr_vs_7d"] = w_tgt_s["cdh_24"] - w_tgt_s["hour"].map(w_hist_hr_cdh24)
        w_tgt_s["cdh24_hr_vs_dt"] = w_tgt_s["cdh_24"] - w_tgt_s["hour"].map(w_hist_dt_cdh24)
        w_tgt_s["hum_hr_vs_7d"] = w_tgt_s["humidity"] - w_tgt_s["hour"].map(w_hist_hr_hum)
        w_tgt_s["temp_hr_vs_1d"] = w_tgt_s["temp_c"] - w_tgt_s["hour"].map(w_hist_1d_temp)
        w_tgt_s["temp_hr_vs_lag7d"] = w_tgt_s["temp_c"] - w_tgt_s["hour"].map(w_hist_7d_temp)
        w_cols = [
            "hour", "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct",
            "cdh_22", "cdh_24", "cdh_26", "cdh_30", "heatwave_sq", "is_heatwave_40",
            "hdh_16", "temp_x_hum", "dew_point_approx", "heat_index",
            "cum_cdh24_today", "hr_minus_peak_temp_hr",
            "temp_lag_1h", "temp_lag_3h", "temp_roll3h", "temp_roll_6h_mean", "hum_roll3h",
            "temp_roll24_max", "temp_roll24_min", "temp_roll24_mean",
            "temp_hr_vs_7d", "temp_hr_vs_dt", "cdh24_hr_vs_7d", "cdh24_hr_vs_dt",
            "hum_hr_vs_7d", "temp_hr_vs_1d", "temp_hr_vs_lag7d",
        ]
        fb = fb.merge(w_tgt_s[w_cols], on="hour", how="left")

        # Build all derived columns in a single dictionary -> pd.concat (zero fragmentation!)
        load_anchor = (
            fb["load_hr_daytype_mean"]
            .fillna(fb["load_hr_7d_median"])
            .fillna(fb["load_hr_7d_mean"])
            .fillna(fb["f_load_7d_median"])
            .fillna(0.35 * fb["capacity_mw"])
        )
        load_anchor_med = fb["load_hr_7d_median"].fillna(load_anchor)
        temp_vs_cl_7d = fb["temp_c"] - fb["clean_obs_temp_7d"].fillna(fb["temp_c"] - fb["temp_hr_vs_7d"])
        temp_vs_cl_dt = fb["temp_c"] - fb["clean_obs_temp_dt"].fillna(fb["clean_obs_temp_7d"]).fillna(fb["temp_c"] - fb["temp_hr_vs_dt"])
        cdh24_vs_cl_7d = fb["cdh_24"] - fb["clean_obs_cdh24_7d"].fillna(fb["cdh_24"] - fb["cdh24_hr_vs_7d"])
        temp_minus_strict = fb["temp_c"] - fb["clean_7d_same_hr_temp"].fillna(fb["clean_obs_temp_7d"]).fillna(fb["temp_c"] - fb["temp_hr_vs_7d"])
        hum_minus_strict = fb["humidity"] - fb["clean_7d_same_hr_hum"].fillna(fb["humidity"] - fb["hum_hr_vs_7d"])
        temp_minus_last_cl = fb["temp_c"] - fb["last_clean_same_hr_temp"].fillna(fb["clean_obs_temp_7d"]).fillna(fb["temp_c"] - fb["temp_hr_vs_1d"])
        days_since_cl = fb["days_since_last_clean_same_hr"].fillna(8.0)
        has_clean_168 = fb["load_lag_7d"].notna().astype(int)
        ram_trans = ((fb["is_ramadan_boundary"] == 1) | ((fb["ramadan"] - hist7d_ramadan_frac).abs() > 0.01)).astype(int)

        b_extra = {
            "load_anchor": load_anchor.values,
            "load_anchor_med": load_anchor_med.values,
            "temp_vs_clean_obs_7d": temp_vs_cl_7d.values,
            "temp_vs_clean_obs_dt": temp_vs_cl_dt.values,
            "cdh24_vs_clean_obs_7d": cdh24_vs_cl_7d.values,
            "temp_minus_clean_obs_temp": temp_minus_strict.values,
            "hum_minus_clean_obs_hum": hum_minus_strict.values,
            "temp_minus_last_clean_temp": temp_minus_last_cl.values,
            "days_since_last_clean_same_hr_fill": days_since_cl.values,
            "last_clean_same_hr_load_ratio": (fb["last_clean_same_hr_load"].fillna(load_anchor) / fb["capacity_mw"]).values,
            "temp_minus_clean_obs_temp_x_mean": (temp_minus_strict * fb["load_hr_7d_mean"].fillna(load_anchor)).values,
            "has_clean_168h": has_clean_168.values,
            "load_lag_7d_x_temp_delta_168h": (fb["load_lag_7d"].fillna(load_anchor) * fb["temp_hr_vs_lag7d"]).values,
            "cum_cdh24_x_cap": (fb["cum_cdh24_today"] * fb["capacity_mw"]).values,
            "temp_delta_24h": fb["temp_hr_vs_1d"].values,
            "temp_delta_7d_max": day_temp_max - hist7d_avg_daily_max,
            "day_temp_max": day_temp_max,
            "day_temp_min": day_temp_min,
            "day_temp_mean": day_temp_mean,
            "day_temp_range": day_temp_range,
            "day_hum_mean": day_hum_mean,
            "day_rain_sum": day_rain_sum,
            "day_wind_max": day_wind_max,
            "day_temp_max_vs_7d": day_temp_max - hist7d_temp_max,
            "day_temp_mean_vs_7d": day_temp_mean - hist7d_temp_mean,
            "day_temp_max_vs_24h": day_temp_max - hist24h_temp_max,
            "hist7d_holiday_frac": hist7d_holiday_frac,
            "hist7d_ramadan_frac": hist7d_ramadan_frac,
            "holiday_delta": (fb["is_holiday"] - hist7d_holiday_frac).values,
            "ramadan_delta": (fb["ramadan"] - hist7d_ramadan_frac).values,
            "is_ramadan_transition": ram_trans.values,
            "hour_sin": np.sin(2.0 * np.pi * fb["hour"].values / 24.0),
            "hour_cos": np.cos(2.0 * np.pi * fb["hour"].values / 24.0),
            "hour_sin2": np.sin(4.0 * np.pi * fb["hour"].values / 24.0),
            "hour_cos2": np.cos(4.0 * np.pi * fb["hour"].values / 24.0),
            "ramadan_x_hour": (fb["ramadan"] * (fb["hour"] + 1)).values,
            "ramadan_trans_x_hour": (ram_trans * (fb["hour"] + 1)).values,
            "friday_x_hour": (fb["is_friday"] * (fb["hour"] + 1)).values,
            "holiday_x_hour": (fb["is_holiday"] * (fb["hour"] + 1)).values,
            "sunday_x_hour": (fb["is_sunday"] * (fb["hour"] + 1)).values,
            "cat_x_hour": (fb["category_idx"] * 24 + fb["hour"]).values,
            "cat_x_weekend": (fb["category_idx"] * 2 + fb["is_weekend"]).values,
            "cat_x_holiday": (fb["category_idx"] * 2 + fb["is_holiday"]).values,
            "cat_x_ramadan": (fb["category_idx"] * 2 + fb["ramadan"]).values,
            "load_hr_3d_vs_7d": (fb["load_hr_3d_mean"] - fb["load_hr_7d_mean"]).values,
            "load_hr_rec3_over_prev4": (fb["load_hr_3d_mean"] / (fb["load_hr_prev4d_mean"].abs() + 0.05)).values,
            "load_hr_ewm_ratio": (fb["load_hr_ewm_7d"] / fb["capacity_mw"]).values,
            "load_hr_7d_ratio": (fb["load_hr_7d_mean"] / fb["capacity_mw"]).values,
            "load_anchor_ratio": (load_anchor / fb["capacity_mw"]).values,
            "load_lag_7d_ratio": (fb["load_lag_7d"] / fb["capacity_mw"]).values,
            "f_load_7d_ratio": (fb["f_load_7d_mean"] / fb["capacity_mw"]).values,
            "f_load_24h_max_ratio": (fb["f_load_24h_max"] / fb["capacity_mw"]).values,
            "load_hr_ramp": (fb["load_hr_7d_mean"] - fb["load_prev_hr_7d_mean"]).values,
            "load_hr_curvature": (fb["load_hr_7d_mean"] - 0.5 * (fb["load_prev_hr_7d_mean"] + fb["load_next_hr_7d_mean"])).values,
            "temp_x_cap": (fb["cdh_22"] * fb["capacity_mw"]).values,
            "cdh24_x_cap": (fb["cdh_24"] * fb["capacity_mw"]).values,
            "heatwave_sq_x_cap": (fb["heatwave_sq"] * fb["capacity_mw"]).values,
            "heatwave_sq_x_cat_res": (fb["heatwave_sq"] * (fb["category_idx"] == 0).astype(float)).values,
            "heatwave_sq_x_cat_com": (fb["heatwave_sq"] * (fb["category_idx"] == 1).astype(float)).values,
            "heatwave_sq_x_cat_ind": (fb["heatwave_sq"] * (fb["category_idx"] == 2).astype(float)).values,
            "temp_delta_x_load": (temp_vs_cl_dt * load_anchor).values,
            "temp_delta_24h_x_med": (fb["temp_hr_vs_1d"] * load_anchor_med).values,
            "cdh24_delta_x_load": (cdh24_vs_cl_7d * load_anchor).values,
            "temp_delta_x_cap": (temp_vs_cl_dt * fb["capacity_mw"]).values,
            "temp_x_cat_res": (fb["cdh_24"] * (fb["category_idx"] == 0).astype(float)).values,
            "temp_x_cat_com": (fb["cdh_24"] * (fb["category_idx"] == 1).astype(float)).values,
            "temp_x_cat_ind": (fb["cdh_24"] * (fb["category_idx"] == 2).astype(float)).values,
        }
        feat_b = pd.concat([fb.reset_index(drop=True), pd.DataFrame(b_extra)], axis=1)

    # ------------------------------------------------------------------
    # TASK A FEATURES (Feeder x Block)
    # ------------------------------------------------------------------
    feat_a = None
    if task_a_target is not None and len(task_a_target) > 0:
        fa = task_a_target.copy()
        fa = _add_static_feeder_features(fa, feeders, target_date)
        fa = fa.merge(cal_lookup[cal_keep], on="date", how="left")

        gb = hm.groupby(["feeder_id", "block"])
        fb_7d = gb.agg(
            blk_load_7d_mean=("load_despiked", "mean"),
            blk_load_7d_max=("load_despiked", "max"),
            blk_volt_7d_min=("volt_valid", "min"),
            blk_volt_7d_mean=("volt_valid", "mean"),
            blk_overload_hrs_7d=("is_overload", "sum"),
            blk_highload_hrs_7d=("is_highload", "sum"),
            blk_shed_hrs_7d=("shed_overlap", "sum"),
            blk_outage_hrs_7d=("is_outage_obs", "sum"),
            blk_pickup_cnt_7d=("is_pickup_hour", "sum"),
        ).reset_index()
        fb_7d_p95 = gb["load_despiked"].quantile(0.95).rename("blk_load_7d_p95").reset_index()
        fb_7d = fb_7d.merge(fb_7d_p95, on=["feeder_id", "block"], how="left")

        w_last_b3 = w_hist[w_hist["ts_pkt"] >= target_date - pd.Timedelta(hours=6)]
        w_tgt_b = w_tgt.copy()
        w_tgt_b["rain_pos"] = (w_tgt_b["rain_mm"] > 0.0).astype(float)
        w_tgt_b["wind_hi"] = (w_tgt_b["wind_kmh"] > 20.0).astype(float)
        w_blk = w_tgt_b.groupby("block").agg(
            blk_temp_mean=("temp_c", "mean"),
            blk_temp_max=("temp_c", "max"),
            blk_hum_mean=("humidity", "mean"),
            blk_wind_max=("wind_kmh", "max"),
            blk_wind_mean=("wind_kmh", "mean"),
            blk_rain_sum=("rain_mm", "sum"),
            blk_rain_max=("rain_mm", "max"),
            blk_rain_hrs=("rain_pos", "sum"),
            blk_wind_gt20_hrs=("wind_hi", "sum"),
            blk_cloud_mean=("cloud_pct", "mean"),
            blk_heat_idx_max=("heat_index", "max"),
            blk_cdh26_mean=("cdh_26", "mean"),
        ).reset_index()

        prev_rows = []
        for b in range(4):
            sub_pw = w_last_b3 if b == 0 else w_tgt[w_tgt["block"] == b - 1]
            prev_rows.append(
                {
                    "block": b,
                    "prev_blk_temp_max": float(sub_pw["temp_c"].max()) if len(sub_pw) else np.nan,
                    "prev_blk_wind_max": float(sub_pw["wind_kmh"].max()) if len(sub_pw) else np.nan,
                    "prev_blk_rain_sum": float(sub_pw["rain_mm"].sum()) if len(sub_pw) else 0.0,
                }
            )
        w_prev_blk = pd.DataFrame(prev_rows)

        # Trip history strictly in [h_start, target_date) — including equipment-specific recency & station contagion!
        ht = hist_trip[(hist_trip["trip_ts"] >= h_start) & (hist_trip["trip_ts"] < target_date)].copy()
        all_fids = sorted(feeders["feeder_id"].unique())
        if len(ht) > 0:
            ht["hours_ago"] = (target_date - ht["trip_ts"]).dt.total_seconds() / 3600.0
            ht["trip_block"] = ht["trip_ts"].dt.hour // 6
            ht["grid_station"] = ht["feeder_id"].map(gs_map)
            ht["h_24"] = (ht["hours_ago"] <= 24.0).astype(int)
            ht["h_48"] = (ht["hours_ago"] <= 48.0).astype(int)
            ht["h_72"] = (ht["hours_ago"] <= 72.0).astype(int)
            ht["c_ov"] = (ht["cause"] == "overload").astype(int)
            ht["c_eq"] = (ht["cause"] == "equipment").astype(int)
            ht["c_wx"] = (ht["cause"] == "weather").astype(int)
            ht["c_un"] = (ht["cause"] == "unknown").astype(int)
            ht["eq_24"] = ht["h_24"] * ht["c_eq"]
            ht["eq_72"] = ht["h_72"] * ht["c_eq"]

            t_f = ht.groupby("feeder_id").agg(
                trips_7d=("trip_ts", "count"),
                trips_24h=("h_24", "sum"),
                trips_48h=("h_48", "sum"),
                trips_72h=("h_72", "sum"),
                trips_overload_7d=("c_ov", "sum"),
                trips_equipment_7d=("c_eq", "sum"),
                trips_equip_24h=("eq_24", "sum"),
                trips_equip_72h=("eq_72", "sum"),
                trips_weather_7d=("c_wx", "sum"),
                trips_unknown_7d=("c_un", "sum"),
                hours_since_last_trip=("hours_ago", "min"),
                total_trip_dur_7d=("duration_hr", "sum"),
                max_trip_dur_7d=("duration_hr", "max"),
            ).reset_index()

            ht_eq = ht[ht["c_eq"] == 1]
            if len(ht_eq) > 0:
                eq_rec = ht_eq.groupby("feeder_id")["hours_ago"].min().rename("hours_since_last_equip_trip").reset_index()
                t_f = t_f.merge(eq_rec, on="feeder_id", how="left")
            else:
                t_f["hours_since_last_equip_trip"] = 168.0

            last_t = ht.sort_values("trip_ts").groupby("feeder_id").tail(1)[["feeder_id", "duration_hr", "cause"]].rename(
                columns={"duration_hr": "last_trip_dur_hr", "cause": "last_trip_cause"}
            )
            last_t["last_trip_cause_idx"] = last_t["last_trip_cause"].map(CAUSE_MAP).fillna(4).astype(int)
            last_t["last_trip_is_equipment"] = (last_t["last_trip_cause"] == "equipment").astype(int)
            last_t["last_trip_is_overload"] = (last_t["last_trip_cause"] == "overload").astype(int)
            last_t["last_trip_is_weather"] = (last_t["last_trip_cause"] == "weather").astype(int)
            t_f = t_f.merge(last_t.drop(columns=["last_trip_cause"]), on="feeder_id", how="left")

            t_fb = ht.groupby(["feeder_id", "trip_block"]).size().rename("trips_same_block_7d").reset_index().rename(
                columns={"trip_block": "block"}
            )
            t_st = ht.groupby("grid_station").agg(
                station_trips_7d=("trip_ts", "count"),
                station_trips_72h=("h_72", "sum"),
                station_trips_24h=("h_24", "sum"),
                station_equip_trips_7d=("c_eq", "sum"),
                station_equip_trips_72h=("eq_72", "sum"),
                station_equip_trips_24h=("eq_24", "sum"),
            ).reset_index()
            fleet_trips_7d = int(len(ht))
            fleet_trips_24h = int(ht["h_24"].sum())
        else:
            t_f = pd.DataFrame({"feeder_id": all_fids})
            for col in [
                "trips_7d", "trips_24h", "trips_48h", "trips_72h",
                "trips_overload_7d", "trips_equipment_7d", "trips_equip_24h", "trips_equip_72h",
                "trips_weather_7d", "trips_unknown_7d",
                "total_trip_dur_7d", "max_trip_dur_7d", "last_trip_dur_hr",
                "last_trip_cause_idx", "last_trip_is_equipment", "last_trip_is_overload", "last_trip_is_weather",
            ]:
                t_f[col] = 0.0
            t_f["hours_since_last_trip"] = 168.0
            t_f["hours_since_last_equip_trip"] = 168.0
            t_fb = pd.DataFrame(columns=["feeder_id", "block", "trips_same_block_7d"])
            t_st = pd.DataFrame(
                columns=[
                    "grid_station", "station_trips_7d", "station_trips_72h", "station_trips_24h",
                    "station_equip_trips_7d", "station_equip_trips_72h", "station_equip_trips_24h",
                ]
            )
            fleet_trips_7d = 0
            fleet_trips_24h = 0

        fa = fa.merge(fb_7d, on=["feeder_id", "block"], how="left")
        fa = fa.merge(f_hist, on="feeder_id", how="left")
        fa = fa.merge(st_sag_24, on="grid_station", how="left")
        fa = fa.merge(w_blk, on="block", how="left")
        fa = fa.merge(w_prev_blk, on="block", how="left")
        fa = fa.merge(t_f, on="feeder_id", how="left")
        fa = fa.merge(t_fb, on=["feeder_id", "block"], how="left")
        fa = fa.merge(t_st, on="grid_station", how="left")

        zero_fill_cols = [
            "trips_7d", "trips_24h", "trips_48h", "trips_72h",
            "trips_overload_7d", "trips_equipment_7d", "trips_equip_24h", "trips_equip_72h",
            "trips_weather_7d", "trips_unknown_7d",
            "total_trip_dur_7d", "max_trip_dur_7d", "last_trip_dur_hr",
            "last_trip_cause_idx", "last_trip_is_equipment", "last_trip_is_overload", "last_trip_is_weather",
            "trips_same_block_7d", "station_trips_7d", "station_trips_72h", "station_trips_24h",
            "station_equip_trips_7d", "station_equip_trips_72h", "station_equip_trips_24h",
            "st_volt_sag105_24h", "st_volt_sag05_24h",
        ]
        for c in zero_fill_cols:
            fa[c] = fa[c].fillna(0.0)
        fa["hours_since_last_trip"] = fa["hours_since_last_trip"].fillna(168.0)
        fa["hours_since_last_equip_trip"] = fa["hours_since_last_equip_trip"].fillna(168.0)

        f_comp = fa[["feeder_id", "grid_station", "complaints_24h"]].drop_duplicates("feeder_id").copy()
        fleet_comp_mean = float(f_comp["complaints_24h"].mean()) if len(f_comp) else 0.0
        st_comp_mean = f_comp.groupby("grid_station")["complaints_24h"].mean().to_dict()
        f_comp["complaints_rank_in_station"] = f_comp.groupby("grid_station")["complaints_24h"].rank(pct=True, method="average")
        comp_rank_map = f_comp.set_index("feeder_id")["complaints_rank_in_station"].to_dict()
        blk_load_max_r = fa["blk_load_7d_max"] / fa["capacity_mw"]

        a_extra = {
            "inv_hours_since_trip": (1.0 / (1.0 + fa["hours_since_last_trip"])).values,
            "inv_hours_since_equip_trip": (1.0 / (1.0 + fa["hours_since_last_equip_trip"])).values,
            "fleet_trips_7d": fleet_trips_7d,
            "fleet_trips_24h": fleet_trips_24h,
            "day_temp_max": day_temp_max,
            "day_temp_mean": day_temp_mean,
            "day_rain_sum": day_rain_sum,
            "day_wind_max": day_wind_max,
            "hist7d_rain_sum": hist7d_rain_sum,
            "hist24h_rain_sum": hist24h_rain_sum,
            "blk_temp_vs_7d": (fa["blk_temp_mean"] - hist7d_temp_mean).values,
            "blk_hum_vs_7d": (fa["blk_hum_mean"] - hist7d_hum_mean).values,
            "complaints_vs_fleet": (fa["complaints_24h"] - fleet_comp_mean).values,
            "complaints_vs_station": (fa["complaints_24h"] - fa["grid_station"].map(st_comp_mean)).values,
            "complaints_rank_in_station": fa["feeder_id"].map(comp_rank_map).fillna(0.5).values,
            "complaints_excess": (fa["complaints_24h"] - 3.5 * fa["trips_24h"]).values,
            "complaints_per_cap": (fa["complaints_24h"] / fa["capacity_mw"]).values,
            "block_sin": np.sin(2.0 * np.pi * fa["block"].values / 4.0),
            "block_cos": np.cos(2.0 * np.pi * fa["block"].values / 4.0),
            "blk_load_7d_max_ratio": blk_load_max_r.values,
            "blk_load_7d_mean_ratio": (fa["blk_load_7d_mean"] / fa["capacity_mw"]).values,
            "f_load_7d_max_ratio": (fa["f_load_7d_max"] / fa["capacity_mw"]).values,
            "f_load_24h_max_ratio": (fa["f_load_24h_max"] / fa["capacity_mw"]).values,
            "age_x_load_ratio": (fa["transformer_age_years"] * blk_load_max_r).values,
            "blk_wind_sq": (fa["blk_wind_max"] ** 2).values,
            "blk_rain_x_wind": (fa["blk_wind_max"] * np.log1p(fa["blk_rain_sum"])).values,
            "storm_score": (fa["blk_wind_max"] * np.log1p(fa["blk_rain_sum"] + fa["prev_blk_rain_sum"])).values,
            "heat_x_load_ratio": (np.maximum(0.0, fa["blk_temp_max"] - 25.0) * blk_load_max_r).values,
        }
        feat_a = pd.concat([fa.reset_index(drop=True), pd.DataFrame(a_extra)], axis=1)

    return feat_a, feat_b


def attach_task_b_stack_to_task_a(
    feat_a: pd.DataFrame,
    task_b_preds: pd.DataFrame,
    feeders: pd.DataFrame,
) -> pd.DataFrame:
    """
    Stack Task B demand predictions (strictly OOF for train, predicted for val/test)
    into Task A at the (feeder_id, date, block) granularity.
    """
    has_win = ("window_id" in feat_a.columns) and ("window_id" in task_b_preds.columns)
    key_prefix = ["window_id"] if has_win else []
    has_ens_std = "pred_ens_std" in task_b_preds.columns

    cols_needed = key_prefix + ["feeder_id", "date", "hour", "pred_demand_mw"] + (["pred_ens_std"] if has_ens_std else [])
    tb = task_b_preds[cols_needed].copy()
    tb["block"] = tb["hour"] // 6
    fmeta = feeders[["feeder_id", "grid_station", "capacity_mw"]].drop_duplicates("feeder_id")
    st_tot_cap = fmeta.groupby("grid_station")["capacity_mw"].sum().to_dict()
    tb = tb.merge(fmeta, on="feeder_id", how="left")
    tb["pred_ov"] = (tb["pred_demand_mw"] > tb["capacity_mw"]).astype(float)
    tb["pred_hi85"] = (tb["pred_demand_mw"] > 0.85 * tb["capacity_mw"]).astype(float)

    agg_dict = dict(
        pred_blk_max_demand=("pred_demand_mw", "max"),
        pred_blk_mean_demand=("pred_demand_mw", "mean"),
        pred_blk_min_demand=("pred_demand_mw", "min"),
        pred_blk_std_demand=("pred_demand_mw", "std"),
        pred_blk_overload_hrs=("pred_ov", "sum"),
        pred_blk_highload_hrs=("pred_hi85", "sum"),
    )
    if has_ens_std:
        agg_dict["pred_blk_ens_spread_mean"] = ("pred_ens_std", "mean")
        agg_dict["pred_blk_ens_spread_max"] = ("pred_ens_std", "max")

    blk_agg = tb.groupby(key_prefix + ["feeder_id", "date", "block"]).agg(**agg_dict).reset_index()

    day_agg = tb.groupby(key_prefix + ["feeder_id", "date"]).agg(
        pred_day_max_demand=("pred_demand_mw", "max"),
        pred_day_mean_demand=("pred_demand_mw", "mean"),
    ).reset_index()

    # Station-hour total demand -> block mean AND block peak / station_total_capacity!
    st_hr = tb.groupby(key_prefix + ["grid_station", "date", "block", "hour"])["pred_demand_mw"].sum().reset_index()
    st_blk = st_hr.groupby(key_prefix + ["grid_station", "date", "block"]).agg(
        pred_st_blk_sum_demand=("pred_demand_mw", "mean"),
        pred_st_blk_max_demand=("pred_demand_mw", "max"),
    ).reset_index()
    st_blk["pred_st_blk_max_cap_ratio"] = st_blk["pred_st_blk_max_demand"] / st_blk["grid_station"].map(st_tot_cap)

    out = feat_a.merge(blk_agg, on=key_prefix + ["feeder_id", "date", "block"], how="left")
    out = out.merge(day_agg, on=key_prefix + ["feeder_id", "date"], how="left")
    out = out.merge(st_blk, on=key_prefix + ["grid_station", "date", "block"], how="left")

    # Thermal soak from previous block (b-1); for block 0, fall back to pre-midnight 6h load / cap
    prev_blk = blk_agg[key_prefix + ["feeder_id", "date", "block", "pred_blk_max_demand"]].copy()
    prev_blk["block"] = prev_blk["block"] + 1
    prev_blk = prev_blk.rename(columns={"pred_blk_max_demand": "_prev_blk_max_dem"})
    out = out.merge(prev_blk, on=key_prefix + ["feeder_id", "date", "block"], how="left")
    prev_blk_max_r = (out["_prev_blk_max_dem"] / out["capacity_mw"]).fillna(
        out["f_load_last6h_mean"] / out["capacity_mw"]
    )
    out = out.drop(columns=["_prev_blk_max_dem"])

    max_cap_r = out["pred_blk_max_demand"] / out["capacity_mw"]
    stack_extra = {
        "pred_blk_max_cap_ratio": max_cap_r.values,
        "pred_blk_mean_cap_ratio": (out["pred_blk_mean_demand"] / out["capacity_mw"]).values,
        "pred_day_max_cap_ratio": (out["pred_day_max_demand"] / out["capacity_mw"]).values,
        "prev_blk_pred_max_ratio": prev_blk_max_r.values,
        "pred_blk_max_vs_7d_max": (out["pred_blk_max_demand"] / (out["f_load_7d_max"].abs() + 1e-4)).values,
        "pred_blk_max_vs_blk7d": (out["pred_blk_max_demand"] / (out["blk_load_7d_max"].abs() + 1e-4)).values,
        "pred_blk_excess_85": np.maximum(0.0, out["pred_blk_max_demand"].values - 0.85 * out["capacity_mw"].values),
        "pred_blk_ramp": (out["pred_blk_max_demand"] - out["pred_blk_min_demand"]).values,
        "pred_blk_heat_x_stress": (np.maximum(0.0, out["blk_temp_max"].values - 25.0) * max_cap_r.values),
        "pred_blk_age_x_stress": (out["transformer_age_years"].values * max_cap_r.values),
        "pred_blk_loss_x_stress": (out["loss_band_ord"].values * max_cap_r.values),
    }
    return pd.concat([out.reset_index(drop=True), pd.DataFrame(stack_extra)], axis=1)


def fit_task_a_priors(
    train_fa: pd.DataFrame,
    trip_log_df: pd.DataFrame | None = None,
    smooth_m: float = 30.0,
    block_smooth_m: float = 20.0,
) -> Dict[str, Any]:
    """
    Fit leak-free empirical-Bayes smoothed historical risk priors strictly on training rows.
    Must be fit inside each CV fold on training folds only, and on full train for final inference.
    """
    global_rate = float(train_fa["trip"].mean()) if len(train_fa) else 0.065
    f_grp = train_fa.groupby("feeder_id")["trip"].agg(["count", "sum"])
    feeder_base = {
        str(fid): round(float((r["sum"] + smooth_m * global_rate) / (r["count"] + smooth_m)), 6)
        for fid, r in f_grp.iterrows()
    }

    fb_grp = train_fa.groupby(["feeder_id", "block"])["trip"].agg(["count", "sum"])
    feeder_block = {}
    for (fid, blk), r in fb_grp.iterrows():
        prior_f = feeder_base.get(str(fid), global_rate)
        feeder_block[f"{fid}_{int(blk)}"] = round(
            float((r["sum"] + block_smooth_m * prior_f) / (r["count"] + block_smooth_m)), 6
        )

    c_grp = train_fa.groupby("feeder_id")["complaints_24h"].mean()
    global_comp = float(train_fa["complaints_24h"].mean()) if len(train_fa) else 2.0
    feeder_avg_comp = {str(fid): round(float(v), 5) for fid, v in c_grp.items() if pd.notna(v)}

    # Cause-specific (equipment / weather) smoothed feeder trip rates strictly within train_fa date span
    feeder_equip = {}
    feeder_weather = {}
    global_equip = 0.02
    global_weather = 0.015
    if trip_log_df is not None and len(trip_log_df) > 0 and len(train_fa) > 0:
        valid_dates = set(train_fa["date"].unique())
        tl = trip_log_df.copy()
        tl_dates = tl["trip_ts"].dt.strftime("%Y-%m-%d")
        tl = tl[tl_dates.isin(valid_dates)]
        f_days = train_fa.groupby("feeder_id")["date"].nunique().to_dict()
        tot_fdays = max(sum(f_days.values()), 1)
        eq_cnt = tl[tl["cause"] == "equipment"].groupby("feeder_id").size().to_dict()
        wx_cnt = tl[tl["cause"] == "weather"].groupby("feeder_id").size().to_dict()
        global_equip = float(sum(eq_cnt.values())) / float(tot_fdays)
        global_weather = float(sum(wx_cnt.values())) / float(tot_fdays)
        for fid, nd in f_days.items():
            feeder_equip[str(fid)] = round(
                float((eq_cnt.get(fid, 0) + 15.0 * global_equip) / (nd + 15.0)), 6
            )
            feeder_weather[str(fid)] = round(
                float((wx_cnt.get(fid, 0) + 15.0 * global_weather) / (nd + 15.0)), 6
            )

    return {
        "global_rate": round(global_rate, 6),
        "global_comp": round(global_comp, 5),
        "global_equip": round(global_equip, 6),
        "global_weather": round(global_weather, 6),
        "feeder_base_trip_rate": feeder_base,
        "feeder_block_trip_rate": feeder_block,
        "feeder_equip_trip_rate": feeder_equip,
        "feeder_weather_trip_rate": feeder_weather,
        "feeder_avg_complaints_24h": feeder_avg_comp,
    }


def apply_task_a_priors(fa: pd.DataFrame, priors: Dict[str, Any]) -> pd.DataFrame:
    """Attach fitted Task A smoothed historical priors & physics interactions cleanly."""
    g_rate = float(priors.get("global_rate", 0.065))
    g_comp = float(priors.get("global_comp", 2.0))
    g_eq = float(priors.get("global_equip", 0.02))
    g_wx = float(priors.get("global_weather", 0.015))
    fb_map = priors.get("feeder_block_trip_rate", {})

    f_base = fa["feeder_id"].map(priors.get("feeder_base_trip_rate", {})).fillna(g_rate).values
    fb_keys = [f"{fid}_{int(b)}" for fid, b in zip(fa["feeder_id"].values, fa["block"].values)]
    f_blk = np.array([fb_map.get(k, f_base[i]) for i, k in enumerate(fb_keys)], dtype=float)
    f_eq = fa["feeder_id"].map(priors.get("feeder_equip_trip_rate", {})).fillna(g_eq).values
    f_wx = fa["feeder_id"].map(priors.get("feeder_weather_trip_rate", {})).fillna(g_wx).values
    f_avg_c = fa["feeder_id"].map(priors.get("feeder_avg_complaints_24h", {})).fillna(g_comp).values

    comp_ratio = fa["complaints_24h"].fillna(0.0).values / (f_avg_c + 0.5)
    max_r = fa["pred_blk_max_cap_ratio"].fillna(0.5).values if "pred_blk_max_cap_ratio" in fa.columns else (
        fa["blk_load_7d_max_ratio"].fillna(0.5).values
    )
    blk_t_ex = np.maximum(0.0, fa["blk_temp_max"].fillna(25.0).values - 25.0)

    extra = pd.DataFrame(
        {
            "feeder_base_trip_rate": f_base,
            "feeder_block_trip_rate": f_blk,
            "feeder_equip_trip_rate": f_eq,
            "feeder_weather_trip_rate": f_wx,
            "feeder_avg_complaints_24h": f_avg_c,
            "complaints_ratio_to_feeder_avg": comp_ratio,
            "prior_equip_x_pred_max_ratio": f_eq * max_r,
            "prior_weather_x_blk_temp": f_wx * blk_t_ex,
            "complaints_ratio_x_pred_max_ratio": comp_ratio * max_r,
            "prior_base_x_pred_max_ratio": f_base * max_r,
        },
        index=fa.index,
    )
    drop_existing = [c for c in extra.columns if c in fa.columns]
    base_df = fa.drop(columns=drop_existing) if drop_existing else fa
    return pd.concat([base_df.reset_index(drop=True), extra.reset_index(drop=True)], axis=1)


def build_features_from_windows(
    bundle: Dict[str, pd.DataFrame],
    build_a: bool = True,
    build_b: bool = True,
) -> Tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Build Task A and Task B features for a windowed bundle (validation or test/)."""
    feeders = bundle["feeders"]
    cal_lookup = _build_calendar_lookup(bundle["calendar"])
    meter = bundle["meter"]
    weather = bundle["weather"]
    trip = bundle["trip"]
    ta_rows = bundle.get("task_a_rows") if build_a else None
    tb_rows = bundle.get("task_b_rows") if build_b else None

    wids = sorted(
        ta_rows["window_id"].unique() if ta_rows is not None else tb_rows["window_id"].unique()
    )
    a_parts, b_parts = [], []
    for wid in wids:
        ta_w = ta_rows[ta_rows["window_id"] == wid] if ta_rows is not None else None
        tb_w = tb_rows[tb_rows["window_id"] == wid] if tb_rows is not None else None
        tdate = pd.Timestamp(
            ta_w["date"].iloc[0] if ta_w is not None and len(ta_w) else tb_w["date"].iloc[0]
        )
        m_w = meter[meter["window_id"] == wid]
        w_w = weather[weather["window_id"] == wid]
        tr_w = trip[trip["window_id"] == wid]

        fa_w, fb_w = _compute_window_features_single(
            hist_meter=m_w,
            win_weather=w_w,
            hist_trip=tr_w,
            feeders=feeders,
            cal_lookup=cal_lookup,
            target_date=tdate,
            task_a_target=ta_w,
            task_b_target=tb_w,
        )
        if fa_w is not None:
            a_parts.append(fa_w)
        if fb_w is not None:
            b_parts.append(fb_w)

    fa_all = pd.concat(a_parts, ignore_index=True) if a_parts else None
    fb_all = pd.concat(b_parts, ignore_index=True) if b_parts else None
    return fa_all, fb_all


def build_features_for_train_dates(
    clean_train: Dict[str, pd.DataFrame],
    target_dates: List[str],
    build_a: bool = True,
    build_b: bool = True,
    include_all_b_hours: bool = False,
) -> Tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """
    Build leak-free training features over continuous train/ using the EXACT SAME
    _compute_window_features_single function.
    """
    feeders = clean_train["feeders"]
    cal_lookup = _build_calendar_lookup(clean_train["calendar"])
    meter = clean_train["meter"]
    weather = clean_train["weather"]
    trip = clean_train["trip"]
    task_a = clean_train["task_a"]

    m_date = meter["ts_pkt"].dt.floor("D")
    w_date = weather["ts_pkt"].dt.floor("D")
    t_date = trip["trip_ts"].dt.floor("D")
    ta_date = task_a["date"]

    m_by_day = {d: g for d, g in meter.groupby(m_date, sort=False)}
    w_by_day = {d: g for d, g in weather.groupby(w_date, sort=False)}
    t_by_day = {d: g for d, g in trip.groupby(t_date, sort=False)}
    ta_by_day = {d: g for d, g in task_a.groupby(ta_date, sort=False)}

    a_parts, b_parts = [], []
    for tdate_str in target_dates:
        tdate = pd.Timestamp(tdate_str)
        hist_days = [tdate - pd.Timedelta(days=k) for k in range(7, 0, -1)]
        m_list = [m_by_day[d] for d in hist_days if d in m_by_day]
        w_list = [w_by_day[d] for d in hist_days + [tdate] if d in w_by_day]
        if not m_list or tdate not in w_by_day:
            continue
        hm = pd.concat(m_list, ignore_index=True)
        ww = pd.concat(w_list, ignore_index=True)
        t_list = [t_by_day[d] for d in hist_days if d in t_by_day]
        ht = pd.concat(t_list, ignore_index=True) if t_list else trip.iloc[0:0]
        hist_fids = set(hm["feeder_id"].unique())

        ta_tgt = None
        if build_a and tdate_str in ta_by_day:
            ta_tgt = ta_by_day[tdate_str][["feeder_id", "date", "block", "complaints_24h", "trip"]].copy()
            ta_tgt = ta_tgt[ta_tgt["complaints_24h"].notna() & ta_tgt["feeder_id"].isin(hist_fids)].copy()

        tb_tgt = None
        if build_b and tdate in m_by_day:
            m_tgt = m_by_day[tdate]
            m_tgt = m_tgt[m_tgt["feeder_id"].isin(hist_fids)].copy()
            if not include_all_b_hours:
                m_tgt = m_tgt[m_tgt["is_valid_task_b_target"]].copy()
            if len(m_tgt) > 0:
                tb_tgt = pd.DataFrame(
                    {
                        "feeder_id": m_tgt["feeder_id"].values,
                        "date": tdate_str,
                        "hour": m_tgt["ts_pkt"].dt.hour.values,
                        "demand_mw_clean": m_tgt["demand_mw_clean"].values,
                        "is_valid_task_b_target": m_tgt["is_valid_task_b_target"].values,
                    }
                )

        fa_d, fb_d = _compute_window_features_single(
            hist_meter=hm,
            win_weather=ww,
            hist_trip=ht,
            feeders=feeders,
            cal_lookup=cal_lookup,
            target_date=tdate,
            task_a_target=ta_tgt,
            task_b_target=tb_tgt,
        )
        if fa_d is not None and len(fa_d) > 0:
            a_parts.append(fa_d)
        if fb_d is not None and len(fb_d) > 0:
            b_parts.append(fb_d)

    fa_all = pd.concat(a_parts, ignore_index=True) if a_parts else None
    fb_all = pd.concat(b_parts, ignore_index=True) if b_parts else None
    return fa_all, fb_all


TASK_B_V2_FEATURES: List[str] = [
    "feeder_idx", "station_idx", "category_idx", "loss_band_ord",
    "critical", "capacity_mw", "transformer_age_years", "priority_weight", "commissioned_age_years",
    "hour", "hour_sin", "hour_cos", "hour_sin2", "hour_cos2",
    "dow", "is_friday", "is_saturday", "is_sunday", "is_weekend",
    "month", "doy_sin", "doy_cos",
    "is_holiday", "ramadan", "prev_day_is_holiday", "next_day_is_holiday",
    "hist7d_holiday_frac", "hist7d_ramadan_frac", "holiday_delta", "ramadan_delta",
    "ramadan_x_hour", "friday_x_hour", "holiday_x_hour", "sunday_x_hour",
    "cat_x_hour", "cat_x_weekend", "cat_x_holiday", "cat_x_ramadan",
    "load_anchor", "load_hr_7d_mean", "load_hr_7d_median", "load_hr_7d_std",
    "load_hr_7d_min", "load_hr_7d_max", "load_hr_3d_mean",
    "load_hr_daytype_mean", "load_hr_daytype_median", "load_hr_workday_mean",
    "load_lag_1d", "load_lag_2d", "load_lag_3d", "load_lag_7d",
    "load_prev_hr_7d_mean", "load_next_hr_7d_mean", "load_prev2_hr_7d_mean", "load_next2_hr_7d_mean",
    "load_hr_ramp", "load_hr_curvature", "load_hr_3d_vs_7d",
    "load_hr_7d_ratio", "load_anchor_ratio", "load_lag_7d_ratio",
    "st_load_hr_7d_sum", "volt_hr_7d_mean", "shed_hr_7d_cnt",
    "f_load_7d_mean", "f_load_7d_median", "f_load_7d_std", "f_load_7d_max", "f_load_7d_p95",
    "f_load_24h_mean", "f_load_24h_max", "f_load_24h_vs_7d", "f_load_24h_to_7d_ratio",
    "f_load_last6h_mean", "f_load_last3h_mean", "f_load_7d_ratio", "f_load_24h_max_ratio",
    "f_outage_hrs_7d", "f_shed_hrs_7d",
    "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct",
    "cdh_22", "cdh_24", "cdh_26", "cdh_30", "hdh_16",
    "temp_x_hum", "dew_point_approx", "heat_index",
    "temp_roll3h", "hum_roll3h", "temp_roll24_max", "temp_roll24_min", "temp_roll24_mean",
    "temp_hr_vs_7d", "temp_hr_vs_dt", "cdh24_hr_vs_7d", "cdh24_hr_vs_dt",
    "hum_hr_vs_7d", "temp_hr_vs_1d", "temp_hr_vs_lag7d",
    "temp_vs_clean_obs_7d", "temp_vs_clean_obs_dt", "cdh24_vs_clean_obs_7d",
    "day_temp_max", "day_temp_min", "day_temp_mean", "day_temp_range",
    "day_hum_mean", "day_rain_sum", "day_wind_max",
    "day_temp_max_vs_7d", "day_temp_mean_vs_7d", "day_temp_max_vs_24h",
    "temp_x_cap", "cdh24_x_cap", "temp_delta_x_load", "cdh24_delta_x_load", "temp_delta_x_cap",
    "temp_x_cat_res", "temp_x_cat_com", "temp_x_cat_ind",
]

TASK_B_V3_EXTRA: List[str] = [
    # Heatwave & thermal inertia
    "heatwave_sq", "is_heatwave_40", "temp_delta_24h", "temp_delta_7d_max",
    "temp_lag_1h", "temp_lag_3h", "temp_roll_6h_mean",
    "heatwave_sq_x_cap", "heatwave_sq_x_cat_res", "heatwave_sq_x_cat_com", "heatwave_sq_x_cat_ind",
    "temp_delta_24h_x_med",
    # Ramadan & holiday transitions
    "is_ramadan_prev_day", "is_ramadan_next_day", "is_ramadan_boundary",
    "is_ramadan_transition", "ramadan_trans_x_hour",
    # Exponential recency & peak ratio
    "load_hr_ewm_7d", "load_hr_ewm_ratio", "load_hr_prev4d_mean", "load_hr_rec3_over_prev4",
    "feeder_peak_18_21_ratio",
]

TASK_B_V4_EXTRA: List[str] = [
    # Clean-day (non-CLPU) weather alignment & last clean same-hour obs
    "clean_7d_same_hr_temp", "clean_7d_same_hr_hum", "clean_7d_same_hr_cnt",
    "temp_minus_clean_obs_temp", "hum_minus_clean_obs_hum",
    "days_since_last_clean_same_hr_fill", "last_clean_same_hr_load", "last_clean_same_hr_load_ratio",
    "temp_minus_last_clean_temp", "temp_minus_clean_obs_temp_x_mean",
    # Leave-one-out peer station & peer category demand shift
    "peer_st_24h_vs_7d_ratio", "peer_cat_24h_vs_7d_ratio", "peer_st_hr_24h_vs_7d",
    # Exact weekday anchor (lag_168h) & thermal soak
    "has_clean_168h", "load_lag_7d_x_temp_delta_168h",
    "cum_cdh24_today", "hr_minus_peak_temp_hr", "cum_cdh24_x_cap",
]

TASK_B_FEATURES: List[str] = TASK_B_V2_FEATURES + TASK_B_V3_EXTRA
TASK_B_V4_FEATURES: List[str] = TASK_B_FEATURES + TASK_B_V4_EXTRA

TASK_A_BASE_V2_FEATURES: List[str] = [
    "feeder_idx", "station_idx", "category_idx", "loss_band_ord",
    "critical", "capacity_mw", "transformer_age_years", "priority_weight", "commissioned_age_years",
    "block", "block_sin", "block_cos",
    "dow", "is_friday", "is_saturday", "is_sunday", "is_weekend",
    "month", "doy_sin", "doy_cos", "is_holiday", "ramadan",
    "complaints_24h", "complaints_excess", "complaints_per_cap",
    "complaints_vs_fleet", "complaints_vs_station",
    "trips_24h", "trips_48h", "trips_72h", "trips_7d", "trips_same_block_7d",
    "trips_overload_7d", "trips_equipment_7d", "trips_weather_7d", "trips_unknown_7d",
    "hours_since_last_trip", "inv_hours_since_trip",
    "total_trip_dur_7d", "max_trip_dur_7d", "last_trip_dur_hr",
    "last_trip_cause_idx", "last_trip_is_equipment", "last_trip_is_overload", "last_trip_is_weather",
    "station_trips_7d", "station_trips_72h", "station_trips_24h",
    "fleet_trips_7d", "fleet_trips_24h",
    "blk_load_7d_mean", "blk_load_7d_max", "blk_load_7d_p95",
    "blk_load_7d_max_ratio", "blk_load_7d_mean_ratio",
    "blk_volt_7d_min", "blk_volt_7d_mean",
    "blk_overload_hrs_7d", "blk_highload_hrs_7d", "blk_shed_hrs_7d", "blk_outage_hrs_7d", "blk_pickup_cnt_7d",
    "f_load_7d_mean", "f_load_7d_std", "f_load_7d_max", "f_load_7d_p95", "f_load_7d_max_ratio",
    "f_load_24h_mean", "f_load_24h_max", "f_load_24h_max_ratio", "f_load_last6h_mean",
    "f_volt_7d_mean", "f_volt_7d_min", "f_volt_7d_p05", "f_volt_7d_std",
    "f_volt_72h_mean", "f_volt_72h_min", "f_volt_72h_p05", "f_volt_72h_std",
    "f_volt_24h_mean", "f_volt_24h_min", "f_volt_24h_p05", "f_volt_24h_std",
    "f_volt_last6h_min", "f_volt_drop_24h",
    "f_volt_sag_105_7d", "f_volt_sag_105_24h", "f_volt_sag_rel_7d", "f_volt_sag_rel_24h",
    "f_overload_hrs_7d", "f_overload_hrs_72h", "f_overload_hrs_24h",
    "f_highload_hrs_7d", "f_highload_hrs_24h",
    "f_outage_hrs_7d", "f_outage_hrs_24h", "f_shed_hrs_7d", "f_shed_hrs_24h",
    "f_pickup_cnt_7d", "f_pickup_cnt_72h", "f_pickup_cnt_24h",
    "f_missing_frac_7d", "f_missing_frac_24h", "f_stuck_frac_7d", "f_stuck_frac_24h",
    "blk_temp_mean", "blk_temp_max", "blk_hum_mean",
    "blk_wind_max", "blk_wind_mean", "blk_wind_sq", "blk_wind_gt20_hrs",
    "blk_rain_sum", "blk_rain_max", "blk_rain_hrs", "blk_rain_x_wind",
    "blk_cloud_mean", "blk_heat_idx_max", "blk_cdh26_mean",
    "prev_blk_temp_max", "prev_blk_wind_max", "prev_blk_rain_sum",
    "day_temp_max", "day_temp_mean", "day_rain_sum", "day_wind_max",
    "hist7d_rain_sum", "hist24h_rain_sum", "blk_temp_vs_7d", "blk_hum_vs_7d",
    "age_x_load_ratio", "storm_score", "heat_x_load_ratio",
]

TASK_A_BASE_V3_EXTRA: List[str] = [
    # Pre-midnight 6h & 12h electrical stress
    "f_volt_last6h_mean", "f_volt_last6h_p05", "f_volt_last6h_std",
    "f_volt_sag105_6h", "f_volt_sag05_6h",
    "f_volt_last12h_mean", "f_volt_last12h_min", "f_volt_last12h_p05", "f_volt_last12h_std",
    "f_volt_sag105_12h", "f_volt_sag05_12h", "f_volt_std_12h_to_7d_ratio",
    "f_volt_sag_05_24h", "f_volt_sag_05_7d",
    "f_stuck_hrs_12h", "f_missing_hrs_12h", "f_stuck_hrs_24h", "f_missing_hrs_24h",
    # Equipment-failure & station contagion
    "trips_equip_24h", "trips_equip_72h",
    "hours_since_last_equip_trip", "inv_hours_since_equip_trip",
    "station_equip_trips_24h", "station_equip_trips_72h", "station_equip_trips_7d",
    "st_volt_sag105_24h", "st_volt_sag05_24h",
]

TASK_A_BASE_V4_EXTRA: List[str] = [
    # Electrical impedance proxy & CLPU switching cycles
    "v_drop_per_mw_7d_mean", "v_drop_per_mw_7d_p90",
    "v_drop_per_mw_24h_mean", "v_drop_per_mw_24h_p90",
    "v_drop_per_mw_24h_vs_7d_ratio",
    "switch_cycles_12h", "switch_cycles_24h", "switch_cycles_72h", "switch_cycles_7d",
    # Severe voltage sag escalation & station complaint rank
    "v_min_6h_minus_7d_med", "f_volt_sag_102_24h", "f_volt_sag102_12h",
    "complaints_rank_in_station",
]

TASK_A_BASE_FEATURES: List[str] = TASK_A_BASE_V2_FEATURES + TASK_A_BASE_V3_EXTRA
TASK_A_BASE_V4_FEATURES: List[str] = TASK_A_BASE_FEATURES + TASK_A_BASE_V4_EXTRA

TASK_A_STACK_FEATURES: List[str] = [
    "pred_blk_max_demand", "pred_blk_mean_demand", "pred_blk_min_demand", "pred_blk_std_demand",
    "pred_blk_overload_hrs", "pred_blk_highload_hrs",
    "pred_day_max_demand", "pred_day_mean_demand", "pred_st_blk_sum_demand",
    "pred_st_blk_max_demand", "pred_st_blk_max_cap_ratio",
    "pred_blk_max_cap_ratio", "pred_blk_mean_cap_ratio", "pred_day_max_cap_ratio",
    "pred_blk_max_vs_7d_max", "pred_blk_max_vs_blk7d", "pred_blk_excess_85",
    "pred_blk_ramp", "pred_blk_heat_x_stress", "pred_blk_age_x_stress", "pred_blk_loss_x_stress",
]

TASK_A_STACK_V4_EXTRA: List[str] = [
    "pred_blk_ens_spread_mean", "pred_blk_ens_spread_max", "prev_blk_pred_max_ratio",
]

TASK_A_PRIOR_FEATURES: List[str] = [
    "feeder_base_trip_rate", "feeder_block_trip_rate",
    "feeder_equip_trip_rate", "feeder_weather_trip_rate",
    "feeder_avg_complaints_24h", "complaints_ratio_to_feeder_avg",
    "prior_equip_x_pred_max_ratio", "prior_weather_x_blk_temp",
    "complaints_ratio_x_pred_max_ratio", "prior_base_x_pred_max_ratio",
]

TASK_A_FEATURES: List[str] = TASK_A_BASE_FEATURES + TASK_A_STACK_FEATURES
TASK_A_V4_FEATURES: List[str] = (
    TASK_A_BASE_V4_FEATURES + TASK_A_STACK_FEATURES + TASK_A_STACK_V4_EXTRA + TASK_A_PRIOR_FEATURES
)
