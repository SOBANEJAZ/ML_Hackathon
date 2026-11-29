from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


LOSS_BAND_MAP = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
CATEGORY_MAP = {"residential": 0, "commercial": 1, "industrial": 2, "mixed": 3}
GS_MAP = {"GS1": 0, "GS2": 1, "GS3": 2, "GS4": 3, "GS5": 4}


def _add_calendar_time_cols(df: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    df = df.merge(calendar[["date", "is_holiday", "ramadan"]], on="date", how="left")
    dow = df["date"].dt.day_of_week.astype(np.int8)
    is_hol = df["is_holiday"].fillna(0).astype(np.int8)
    ram = df["ramadan"].fillna(0).astype(np.int8)
    doy = df["date"].dt.dayofyear.to_numpy(dtype=np.float32)

    # Pakistan 6-day workweek: Saturday (dow==5) is a FULL workday; ONLY Sunday (dow==6) & holidays are off-days!
    extra = pd.DataFrame(
        {
            "is_holiday": is_hol,
            "ramadan": ram,
            "dow": dow,
            "is_friday": (dow == 4).astype(np.int8),
            "is_saturday": (dow == 5).astype(np.int8),
            "is_sunday": (dow == 6).astype(np.int8),
            "is_offday": ((dow == 6) | (is_hol == 1)).astype(np.int8),
            "doy_sin": np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32),
            "doy_cos": np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32),
            "month": df["date"].dt.month.astype(np.int8),
        },
        index=df.index,
    )
    df = df.drop(columns=["is_holiday", "ramadan"])
    return pd.concat([df, extra], axis=1)


def _add_feeder_static_cols(df: pd.DataFrame, feeders: pd.DataFrame) -> pd.DataFrame:
    f = feeders.copy()
    f["loss_band_num"] = f["loss_band"].map(LOSS_BAND_MAP).fillna(2).astype(np.int8)
    f["category_num"] = f["category"].map(CATEGORY_MAP).fillna(0).astype(np.int8)
    f["gs_num"] = f["grid_station"].map(GS_MAP).fillna(0).astype(np.int8)
    f["feeder_num"] = f["feeder_id"].str.extract(r"(\d+)").astype(int)
    cols = [
        "feeder_id",
        "grid_station",
        "gs_num",
        "category_num",
        "critical",
        "capacity_mw",
        "transformer_age_years",
        "loss_band_num",
        "priority_weight",
        "feeder_num",
    ]
    return df.merge(f[cols], on="feeder_id", how="left")


def build_daily_history_features(
    panel: pd.DataFrame,
    shed_df: pd.DataFrame,
    trip_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    feeders: pd.DataFrame,
    target_dates_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build strictly causal 7-day history features per (window_id, feeder_id, target_date).

    Every feature reads ONLY from days [T-7, T-1] (ts_pkt < T 00:00:00).
    """
    cap_map = dict(zip(feeders["feeder_id"], feeders["capacity_mw"]))
    p = panel.copy()
    p["cap_mw"] = p["feeder_id"].map(cap_map).clip(lower=0.5)
    p["clean_util"] = p["clean_load_mw"] / p["cap_mw"]
    p["util_gt_80"] = (p["clean_util"] > 0.80).astype(np.int8)
    p["util_gt_90"] = (p["clean_util"] > 0.90).astype(np.int8)

    p["clean_evening"] = np.where((p["hour"] >= 18) & (p["hour"] <= 23), p["clean_load_mw"], np.nan)
    p["clean_last12"] = np.where(p["hour"] >= 12, p["clean_load_mw"], np.nan)
    p["clean_peak"] = np.where((p["hour"] >= 14) & (p["hour"] <= 22), p["clean_load_mw"], np.nan)
    p["clean_night"] = np.where((p["hour"] >= 0) & (p["hour"] <= 5), p["clean_load_mw"], np.nan)
    p["volt_last6"] = np.where(p["hour"] >= 18, p["clean_voltage_kv"], np.nan)
    p["volt_last12"] = np.where(p["hour"] >= 12, p["clean_voltage_kv"], np.nan)
    p["volt_first6"] = np.where(p["hour"] <= 5, p["clean_voltage_kv"], np.nan)
    p["volt_sag_106"] = ((p["clean_voltage_kv"] < 10.6) & p["clean_voltage_kv"].notna()).astype(np.int8)
    p["volt_sag_104"] = ((p["clean_voltage_kv"] < 10.4) & p["clean_voltage_kv"].notna()).astype(np.int8)
    p["unlogged_zero"] = (
        (p["is_zero_load"] == 1) & (p["shed_off_frac"] == 0.0) & (p["trip_off_frac"] == 0.0)
    ).astype(np.int8)

    daily = (
        p.groupby(["window_id", "feeder_id", "date"], sort=True)
        .agg(
            d_clean_mean=("clean_load_mw", "mean"),
            d_clean_std=("clean_load_mw", "std"),
            d_clean_max=("clean_load_mw", "max"),
            d_clean_min=("clean_load_mw", "min"),
            d_clean_cnt=("clean_load_mw", "count"),
            d_evening_mean=("clean_evening", "mean"),
            d_last12_mean=("clean_last12", "mean"),
            d_peak_mean=("clean_peak", "mean"),
            d_night_mean=("clean_night", "mean"),
            d_max_util=("clean_util", "max"),
            d_util_gt80=("util_gt_80", "sum"),
            d_util_gt90=("util_gt_90", "sum"),
            d_volt_mean=("clean_voltage_kv", "mean"),
            d_volt_min=("clean_voltage_kv", "min"),
            d_volt_std=("clean_voltage_kv", "std"),
            d_volt_min_last6=("volt_last6", "min"),
            d_volt_mean_last6=("volt_last6", "mean"),
            d_volt_min_last12=("volt_last12", "min"),
            d_volt_mean_first6=("volt_first6", "mean"),
            d_volt_sag106=("volt_sag_106", "sum"),
            d_volt_sag104=("volt_sag_104", "sum"),
            d_shed_hrs=("shed_off_frac", "sum"),
            d_trip_hrs=("trip_off_frac", "sum"),
            d_zero_hrs=("is_zero_load", "sum"),
            d_unlogged_zero=("unlogged_zero", "sum"),
            d_frozen_hrs=("is_frozen", "sum"),
            d_missing_hrs=("is_missing_meter", "sum"),
        )
        .reset_index()
    )

    h23 = p[p["hour"] == 23][["window_id", "feeder_id", "date", "clean_load_mw", "clean_voltage_kv"]].rename(
        columns={"clean_load_mw": "d_h23_load", "clean_voltage_kv": "d_h23_volt"}
    )
    daily = daily.merge(h23, on=["window_id", "feeder_id", "date"], how="left")

    if not shed_df.empty:
        sh = shed_df.copy()
        sh["date"] = sh["start_dt"].dt.normalize()
        sh_cnt = sh.groupby(["window_id", "feeder_id", "date"]).size().rename("d_shed_events").reset_index()
        daily = daily.merge(sh_cnt, on=["window_id", "feeder_id", "date"], how="left")
    else:
        daily["d_shed_events"] = 0.0
    daily["d_shed_events"] = daily["d_shed_events"].fillna(0.0)

    if not trip_df.empty:
        tr = trip_df.copy()
        tr["date"] = tr["trip_dt"].dt.normalize()
        tr["block"] = (tr["trip_dt"].dt.hour // 6).astype(np.int8)
        tr_agg = (
            tr.groupby(["window_id", "feeder_id", "date"])
            .agg(
                d_trips=("cause_clean", "size"),
                d_trips_overload=("cause_clean", lambda s: (s == "overload").sum()),
                d_trips_equip=("cause_clean", lambda s: (s == "equipment").sum()),
                d_trips_weather=("cause_clean", lambda s: (s == "weather").sum()),
                d_trip_dur_min=("duration_min", "sum"),
                d_last_trip_hr=("trip_dt", lambda s: s.dt.hour.max()),
                d_trips_b0=("block", lambda s: (s == 0).sum()),
                d_trips_b1=("block", lambda s: (s == 1).sum()),
                d_trips_b2=("block", lambda s: (s == 2).sum()),
                d_trips_b3=("block", lambda s: (s == 3).sum()),
            )
            .reset_index()
        )
        daily = daily.merge(tr_agg, on=["window_id", "feeder_id", "date"], how="left")
    else:
        for c in [
            "d_trips", "d_trips_overload", "d_trips_equip", "d_trips_weather",
            "d_trip_dur_min", "d_trips_b0", "d_trips_b1", "d_trips_b2", "d_trips_b3",
        ]:
            daily[c] = 0.0
        daily["d_last_trip_hr"] = np.nan

    for c in [
        "d_trips", "d_trips_overload", "d_trips_equip", "d_trips_weather",
        "d_trip_dur_min", "d_trips_b0", "d_trips_b1", "d_trips_b2", "d_trips_b3",
    ]:
        daily[c] = daily[c].fillna(0.0)

    all_keys = pd.concat(
        [
            daily[["window_id", "feeder_id", "date"]],
            target_dates_df[["window_id", "feeder_id", "date"]].drop_duplicates(),
        ],
        ignore_index=True,
    ).drop_duplicates()
    daily = all_keys.merge(daily, on=["window_id", "feeder_id", "date"], how="left")

    w_day = (
        weather_df.groupby(["window_id", "date"])
        .agg(
            dw_temp_mean=("temp_c", "mean"),
            dw_temp_max=("temp_c", "max"),
            dw_temp_min=("temp_c", "min"),
            dw_rain_sum=("rain_mm", "sum"),
            dw_wind_max=("wind_kmh", "max"),
            dw_hum_mean=("humidity", "mean"),
            dw_cdh24_mean=("cdh_24", "mean"),
            dw_storm_max=("storm_index", "max"),
        )
        .reset_index()
    )
    w_day["dw_hot38"] = (w_day["dw_temp_max"] >= 38.0).astype(np.int8)
    daily = daily.merge(w_day, on=["window_id", "date"], how="left")

    gs_map = dict(zip(feeders["feeder_id"], feeders["grid_station"]))
    daily["grid_station"] = daily["feeder_id"].map(gs_map)

    gs_day = (
        daily.groupby(["window_id", "grid_station", "date"])
        .agg(
            gs_d_clean_sum=("d_clean_mean", "sum"),
            gs_d_trips=("d_trips", "sum"),
            gs_d_shed_hrs=("d_shed_hrs", "sum"),
            gs_d_volt_min=("d_volt_min", "min"),
        )
        .reset_index()
    )
    city_day = (
        daily.groupby(["window_id", "date"])
        .agg(city_d_clean_sum=("d_clean_mean", "sum"), city_d_trips=("d_trips", "sum"))
        .reset_index()
    )
    daily = daily.merge(gs_day, on=["window_id", "grid_station", "date"], how="left")
    daily = daily.merge(city_day, on=["window_id", "date"], how="left")

    # Separate workdays (Mon-Sat) vs Sunday in 7-day daily baseline!
    daily["d_dow"] = daily["date"].dt.day_of_week.astype(np.int8)
    daily["d_clean_mean_work"] = np.where(daily["d_dow"] < 6, daily["d_clean_mean"], np.nan)

    daily = daily.sort_values(["window_id", "feeder_id", "date"]).reset_index(drop=True)
    g = daily.groupby(["window_id", "feeder_id"], sort=False)

    def _lag_mat(col: str, win: int, offset: int = 1) -> np.ndarray:
        return np.column_stack([g[col].shift(d).to_numpy(dtype=np.float64) for d in range(offset, offset + win)])

    def _nan_agg(mat: np.ndarray, fn: str, min_p: int = 1) -> pd.Series:
        cnt = np.sum(np.isfinite(mat), axis=1)
        out = np.full(mat.shape[0], np.nan, dtype=np.float64)
        ok = cnt >= min_p
        if np.any(ok):
            sub = mat[ok]
            if fn == "mean":
                out[ok] = np.nanmean(sub, axis=1)
            elif fn == "med":
                out[ok] = np.nanmedian(sub, axis=1)
            elif fn == "std":
                out[ok] = np.nanstd(sub, axis=1, ddof=1)
            elif fn == "sum":
                out[ok] = np.nansum(sub, axis=1)
            elif fn == "min":
                out[ok] = np.nanmin(sub, axis=1)
            elif fn == "max":
                out[ok] = np.nanmax(sub, axis=1)
        return pd.Series(out, index=daily.index)

    def rmean(col: str, win: int, min_p: int = 1):
        return _nan_agg(_lag_mat(col, win), "mean", min_p)

    def rmed(col: str, win: int, min_p: int = 1):
        return _nan_agg(_lag_mat(col, win), "med", min_p)

    def rstd(col: str, win: int, min_p: int = 2):
        return _nan_agg(_lag_mat(col, win), "std", min_p)

    def rsum(col: str, win: int, min_p: int = 1):
        return _nan_agg(_lag_mat(col, win), "sum", min_p)

    def rmin(col: str, win: int, min_p: int = 1):
        return _nan_agg(_lag_mat(col, win), "min", min_p)

    def rmax(col: str, win: int, min_p: int = 1):
        return _nan_agg(_lag_mat(col, win), "max", min_p)

    feats: Dict[str, pd.Series | np.ndarray] = {}
    feats["hist_days_avail"] = pd.Series(np.sum(np.isfinite(_lag_mat("d_clean_cnt", 7)), axis=1).astype(np.float64), index=daily.index)

    # 7-day feeder load anchors (including workday-only 7d mean to avoid Sunday bias!)
    feats["f_load_mean_7d"] = rmean("d_clean_mean", 7)
    feats["f_load_work_mean_7d"] = rmean("d_clean_mean_work", 7).fillna(feats["f_load_mean_7d"])
    feats["f_load_med_7d"] = rmed("d_clean_mean", 7)
    feats["f_load_std_7d"] = rstd("d_clean_mean", 7).fillna(0.0)
    feats["f_load_max_7d"] = rmax("d_clean_max", 7)
    feats["f_load_min_7d"] = rmin("d_clean_min", 7)
    feats["f_load_mean_3d"] = rmean("d_clean_mean", 3)
    feats["f_load_mean_1d"] = g["d_clean_mean"].shift(1)
    feats["f_load_prev4d_mean"] = _nan_agg(_lag_mat("d_clean_mean", 4, offset=4), "mean", 1)
    feats["f_load_trend_3d_vs_4d"] = feats["f_load_mean_3d"] / (feats["f_load_prev4d_mean"] + 0.05)
    feats["f_load_ratio_1d_vs_7d"] = feats["f_load_mean_1d"] / (feats["f_load_work_mean_7d"] + 0.05)

    feats["f_evening_mean_1d"] = g["d_evening_mean"].shift(1)
    feats["f_last12_mean_1d"] = g["d_last12_mean"].shift(1)
    feats["f_evening_mean_7d"] = rmean("d_evening_mean", 7)
    feats["f_peak_mean_7d"] = rmean("d_peak_mean", 7)
    feats["f_night_mean_7d"] = rmean("d_night_mean", 7)
    feats["f_peak_to_night_7d"] = feats["f_peak_mean_7d"] / (feats["f_night_mean_7d"] + 0.05)
    feats["f_h23_load_1d"] = g["d_h23_load"].shift(1)
    feats["f_h23_volt_1d"] = g["d_h23_volt"].shift(1)

    # Utilization stress history (Task A gold!)
    feats["max_util_1d"] = g["d_max_util"].shift(1)
    feats["max_util_3d"] = rmax("d_max_util", 3)
    feats["max_util_7d"] = rmax("d_max_util", 7)
    feats["hrs_util_gt80_1d"] = g["d_util_gt80"].shift(1).fillna(0.0)
    feats["hrs_util_gt80_7d"] = rsum("d_util_gt80", 7).fillna(0.0)
    feats["hrs_util_gt90_7d"] = rsum("d_util_gt90", 7).fillna(0.0)

    # Station & city load context
    feats["gs_load_mean_7d"] = rmean("gs_d_clean_sum", 7)
    feats["f_gs_load_share_7d"] = feats["f_load_mean_7d"] / (feats["gs_load_mean_7d"] + 0.1)
    feats["city_load_mean_7d"] = rmean("city_d_clean_sum", 7)

    # Weather history & heatwave persistence
    feats["w_prev1d_temp_mean"] = g["dw_temp_mean"].shift(1)
    feats["w_prev1d_temp_max"] = g["dw_temp_max"].shift(1)
    feats["w_prev2d_temp_max"] = g["dw_temp_max"].shift(2)
    feats["w_prev7d_temp_mean"] = rmean("dw_temp_mean", 7)
    feats["w_prev7d_temp_max"] = rmax("dw_temp_max", 7)
    feats["w_prev7d_cdh24_mean"] = rmean("dw_cdh24_mean", 7)
    feats["w_prev7d_hot38_days"] = rsum("dw_hot38", 7).fillna(0.0)
    feats["w_prev3d_hot38_days"] = rsum("dw_hot38", 3).fillna(0.0)
    feats["w_prev1d_rain_sum"] = g["dw_rain_sum"].shift(1)
    feats["w_prev3d_rain_sum"] = rsum("dw_rain_sum", 3)
    feats["w_prev7d_rain_sum"] = rsum("dw_rain_sum", 7)
    feats["w_prev1d_wind_max"] = g["dw_wind_max"].shift(1)
    feats["w_prev3d_storm_max"] = rmax("dw_storm_max", 3)
    feats["w_prev7d_hum_mean"] = rmean("dw_hum_mean", 7)

    # Voltage stress features (including last-6h pre-midnight!)
    feats["v_min_1d"] = g["d_volt_min"].shift(1)
    feats["v_min_3d"] = rmin("d_volt_min", 3)
    feats["v_min_7d"] = rmin("d_volt_min", 7)
    feats["v_min_last6_1d"] = g["d_volt_min_last6"].shift(1)
    feats["v_mean_last6_1d"] = g["d_volt_mean_last6"].shift(1)
    feats["v_min_last12_1d"] = g["d_volt_min_last12"].shift(1)
    feats["v_slope_1d"] = feats["v_mean_last6_1d"] - g["d_volt_mean_first6"].shift(1)
    feats["v_mean_1d"] = g["d_volt_mean"].shift(1)
    feats["v_mean_7d"] = rmean("d_volt_mean", 7)
    feats["v_std_7d"] = rmean("d_volt_std", 7)
    feats["v_drop_1d_vs_7d"] = feats["v_mean_1d"] - feats["v_mean_7d"]
    feats["v_sag106_1d"] = g["d_volt_sag106"].shift(1)
    feats["v_sag106_3d"] = rsum("d_volt_sag106", 3)
    feats["v_sag106_7d"] = rsum("d_volt_sag106", 7)
    feats["v_sag104_7d"] = rsum("d_volt_sag104", 7)
    feats["gs_v_min_1d"] = g["gs_d_volt_min"].shift(1)
    feats["gs_v_min_7d"] = rmin("gs_d_volt_min", 7)

    # Trip history features (strictly T-7..T-1)
    feats["trips_1d"] = g["d_trips"].shift(1).fillna(0.0)
    feats["trips_2d"] = rsum("d_trips", 2).fillna(0.0)
    feats["trips_3d"] = rsum("d_trips", 3).fillna(0.0)
    feats["trips_7d"] = rsum("d_trips", 7).fillna(0.0)
    feats["trips_overload_7d"] = rsum("d_trips_overload", 7).fillna(0.0)
    feats["trips_equip_7d"] = rsum("d_trips_equip", 7).fillna(0.0)
    feats["trips_weather_7d"] = rsum("d_trips_weather", 7).fillna(0.0)
    feats["trip_dur_min_1d"] = g["d_trip_dur_min"].shift(1).fillna(0.0)
    feats["trip_dur_min_7d"] = rsum("d_trip_dur_min", 7).fillna(0.0)
    feats["trips_b0_7d"] = rsum("d_trips_b0", 7).fillna(0.0)
    feats["trips_b1_7d"] = rsum("d_trips_b1", 7).fillna(0.0)
    feats["trips_b2_7d"] = rsum("d_trips_b2", 7).fillna(0.0)
    feats["trips_b3_7d"] = rsum("d_trips_b3", 7).fillna(0.0)
    feats["gs_trips_1d"] = g["gs_d_trips"].shift(1).fillna(0.0)
    feats["gs_trips_3d"] = rsum("gs_d_trips", 3).fillna(0.0)
    feats["gs_trips_7d"] = rsum("gs_d_trips", 7).fillna(0.0)
    feats["city_trips_1d"] = g["city_d_trips"].shift(1).fillna(0.0)
    feats["city_trips_7d"] = rsum("city_d_trips", 7).fillna(0.0)

    hrs_since = np.full(len(daily), 168.0, dtype=np.float32)
    for lag in range(7, 0, -1):
        has_tr = g["d_trips"].shift(lag).fillna(0.0).to_numpy() > 0
        last_hr = g["d_last_trip_hr"].shift(lag).fillna(12.0).to_numpy()
        dist = (lag - 1) * 24.0 + (24.0 - last_hr)
        hrs_since = np.where(has_tr, dist, hrs_since)
    feats["hrs_since_last_trip_7d"] = hrs_since

    # Shedding & outage cycling stress
    feats["shed_hrs_1d"] = g["d_shed_hrs"].shift(1).fillna(0.0)
    feats["shed_hrs_3d"] = rsum("d_shed_hrs", 3).fillna(0.0)
    feats["shed_hrs_7d"] = rsum("d_shed_hrs", 7).fillna(0.0)
    feats["shed_events_7d"] = rsum("d_shed_events", 7).fillna(0.0)
    feats["zero_hrs_1d"] = g["d_zero_hrs"].shift(1).fillna(0.0)
    feats["zero_hrs_7d"] = rsum("d_zero_hrs", 7).fillna(0.0)
    feats["unlogged_zero_7d"] = rsum("d_unlogged_zero", 7).fillna(0.0)
    feats["frozen_hrs_7d"] = rsum("d_frozen_hrs", 7).fillna(0.0)
    feats["missing_hrs_7d"] = rsum("d_missing_hrs", 7).fillna(0.0)
    feats["gs_shed_hrs_7d"] = rsum("gs_d_shed_hrs", 7).fillna(0.0)

    # Target day weather summary
    feats["w_day_temp_mean"] = daily["dw_temp_mean"]
    feats["w_day_temp_max"] = daily["dw_temp_max"]
    feats["w_day_temp_min"] = daily["dw_temp_min"]
    feats["w_day_temp_range"] = daily["dw_temp_max"] - daily["dw_temp_min"]
    feats["w_day_rain_sum"] = daily["dw_rain_sum"]
    feats["w_day_wind_max"] = daily["dw_wind_max"]
    feats["w_day_hum_mean"] = daily["dw_hum_mean"]
    feats["w_day_cdh24_mean"] = daily["dw_cdh24_mean"]
    feats["w_day_temp_vs_7d"] = feats["w_day_temp_mean"] - feats["w_prev7d_temp_mean"]
    feats["w_day_temp_vs_1d"] = feats["w_day_temp_mean"] - feats["w_prev1d_temp_mean"]
    feats["w_day_cdh_vs_7d"] = feats["w_day_cdh24_mean"] - feats["w_prev7d_cdh24_mean"]

    out = pd.concat([daily[["window_id", "feeder_id", "date"]], pd.DataFrame(feats, index=daily.index)], axis=1)
    req = target_dates_df[["window_id", "feeder_id", "date"]].drop_duplicates()
    return req.merge(out, on=["window_id", "feeder_id", "date"], how="left")


def build_task_b_features(
    panel: pd.DataFrame,
    daily_hist: pd.DataFrame,
    weather_df: pd.DataFrame,
    feeders: pd.DataFrame,
    calendar: pd.DataFrame,
    target_rows: pd.DataFrame,
) -> pd.DataFrame:
    """Build complete leak-free V2 Task B hourly feature table.

    Key V2 upgrades:
      - Pakistan 6-day workweek: Mon-Sat = workday, ONLY Sunday/Holiday = offday!
      - All 7 daily same-hour lags (lag_1d .. lag_7d)
      - Same-hour voltage lags (Ohm's law load proxy!)
      - De-fragmented pd.concat assembly (2x faster, zero warnings)
    """
    all_hr_keys = pd.concat(
        [
            panel[["window_id", "feeder_id", "date", "hour"]],
            target_rows[["window_id", "feeder_id", "date", "hour"]].drop_duplicates(),
        ],
        ignore_index=True,
    ).drop_duplicates()

    hr = all_hr_keys.merge(
        panel[["window_id", "feeder_id", "date", "hour", "clean_load_mw", "clean_voltage_kv"]],
        on=["window_id", "feeder_id", "date", "hour"],
        how="left",
    )
    hr = hr.merge(
        weather_df[[
            "window_id", "date", "hour", "temp_c", "humidity", "wind_kmh", "rain_mm",
            "cloud_pct", "cdh_24", "cdh_28", "cdh_32", "hdh_18", "heat_index", "storm_index",
        ]],
        on=["window_id", "date", "hour"],
        how="left",
    )
    hr = hr.merge(calendar[["date", "is_holiday"]], on="date", how="left")
    hr["is_holiday"] = hr["is_holiday"].fillna(0).astype(np.int8)
    hr["dow"] = hr["date"].dt.day_of_week.astype(np.int8)
    # CRITICAL: ONLY Sunday (6) or Public Holiday is offday; Saturday (5) is a FULL workday!
    hr["is_offday_hr"] = ((hr["dow"] == 6) | (hr["is_holiday"] == 1)).astype(np.int8)
    hr["clean_load_work"] = np.where(hr["is_offday_hr"] == 0, hr["clean_load_mw"], np.nan)
    hr["clean_load_off"] = np.where(hr["is_offday_hr"] == 1, hr["clean_load_mw"], np.nan)

    hr = hr.sort_values(["window_id", "feeder_id", "hour", "date"]).reset_index(drop=True)
    gh = hr.groupby(["window_id", "feeder_id", "hour"], sort=False)

    def _hr_mat(col: str, win: int = 7) -> np.ndarray:
        return np.column_stack([gh[col].shift(d).to_numpy(dtype=np.float64) for d in range(1, win + 1)])

    def _hr_agg(mat: np.ndarray, fn: str, min_p: int = 1) -> pd.Series:
        cnt = np.sum(np.isfinite(mat), axis=1)
        out = np.full(mat.shape[0], np.nan, dtype=np.float64)
        ok = cnt >= min_p
        if np.any(ok):
            sub = mat[ok]
            if fn == "mean":
                out[ok] = np.nanmean(sub, axis=1)
            elif fn == "med":
                out[ok] = np.nanmedian(sub, axis=1)
            elif fn == "std":
                out[ok] = np.nanstd(sub, axis=1, ddof=1)
            elif fn == "min":
                out[ok] = np.nanmin(sub, axis=1)
            elif fn == "max":
                out[ok] = np.nanmax(sub, axis=1)
        return pd.Series(out, index=hr.index)

    h_feats: Dict[str, pd.Series | np.ndarray] = {}
    ld_mat7 = _hr_mat("clean_load_mw", 7)
    for d in range(1, 8):
        h_feats[f"lag_{d}d_hr"] = pd.Series(ld_mat7[:, d - 1], index=hr.index)

    h_feats["hr_mean_7d"] = _hr_agg(ld_mat7, "mean", 1)
    h_feats["hr_med_7d"] = _hr_agg(ld_mat7, "med", 1)
    h_feats["hr_std_7d"] = _hr_agg(ld_mat7, "std", 2).fillna(0.0)
    h_feats["hr_min_7d"] = _hr_agg(ld_mat7, "min", 1)
    h_feats["hr_max_7d"] = _hr_agg(ld_mat7, "max", 1)
    h_feats["hr_mean_3d"] = _hr_agg(ld_mat7[:, :3], "mean", 1)
    h_feats["hr_cnt_7d"] = pd.Series(np.sum(np.isfinite(ld_mat7), axis=1).astype(np.float64), index=hr.index)

    # Exact Pakistan 6-day workweek vs Sunday/Holiday anchor
    wk_mat7 = _hr_mat("clean_load_work", 7)
    off_mat7 = _hr_mat("clean_load_off", 7)
    h_feats["hr_work_mean_7d"] = _hr_agg(wk_mat7, "mean", 1)
    h_feats["hr_work_med_7d"] = _hr_agg(wk_mat7, "med", 1)
    h_feats["hr_off_mean_7d"] = _hr_agg(off_mat7, "mean", 1)
    h_feats["hr_match_daytype_7d"] = np.where(
        hr["is_offday_hr"].to_numpy() == 1,
        h_feats["hr_off_mean_7d"].fillna(h_feats["hr_med_7d"]),
        h_feats["hr_work_med_7d"].fillna(h_feats["hr_med_7d"]),
    )

    # Same-hour voltage lags (Ohm's law proxy!)
    v_mat7 = _hr_mat("clean_voltage_kv", 7)
    h_feats["volt_lag1d_hr"] = pd.Series(v_mat7[:, 0], index=hr.index)
    h_feats["volt_mean7d_hr"] = _hr_agg(v_mat7, "mean", 1)
    h_feats["volt_delta_1d_hr"] = h_feats["volt_lag1d_hr"] - h_feats["volt_mean7d_hr"]

    # Same-hour weather lags & deltas
    t_mat7 = _hr_mat("temp_c", 7)
    temp_lag1 = pd.Series(t_mat7[:, 0], index=hr.index)
    temp_lag7 = pd.Series(t_mat7[:, 6], index=hr.index)
    temp_m7 = _hr_agg(t_mat7, "mean", 1)
    cdh_m7 = _hr_agg(_hr_mat("cdh_24", 7), "mean", 1)
    hum_m7 = _hr_agg(_hr_mat("humidity", 7), "mean", 1)

    h_feats["temp_delta_1d_hr"] = hr["temp_c"] - temp_lag1
    h_feats["temp_delta_7d_lag_hr"] = hr["temp_c"] - temp_lag7
    h_feats["temp_delta_7d_hr"] = hr["temp_c"] - temp_m7
    h_feats["cdh24_delta_7d_hr"] = hr["cdh_24"] - cdh_m7
    h_feats["hum_delta_7d_hr"] = hr["humidity"] - hum_m7

    hr_base_cols = [
        "window_id", "feeder_id", "date", "hour",
        "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct",
        "cdh_24", "cdh_28", "cdh_32", "hdh_18", "heat_index", "storm_index",
    ]
    hr_full = pd.concat([hr[hr_base_cols], pd.DataFrame(h_feats, index=hr.index)], axis=1)

    # Intra-day weather dynamics (thermal inertia)
    w_intra = weather_df[["window_id", "ts_pkt", "date", "hour", "temp_c", "humidity", "rain_mm"]].sort_values(["window_id", "ts_pkt"]).copy()
    gw = w_intra.groupby("window_id", sort=False)
    wi = pd.DataFrame(
        {
            "temp_prev1h": gw["temp_c"].shift(1),
            "temp_prev2h": gw["temp_c"].shift(2),
            "temp_prev3h": gw["temp_c"].shift(3),
            "temp_next1h": gw["temp_c"].shift(-1),
            "temp_roll3h": gw["temp_c"].transform(lambda s: s.rolling(3, min_periods=1).mean()),
            "temp_roll6h": gw["temp_c"].transform(lambda s: s.rolling(6, min_periods=1).mean()),
            "rain_roll3h": gw["rain_mm"].transform(lambda s: s.rolling(3, min_periods=1).sum()),
            "temp_ramp_1h": w_intra["temp_c"] - gw["temp_c"].shift(1),
        },
        index=w_intra.index,
    )
    w_intra = pd.concat([w_intra[["window_id", "date", "hour"]], wi], axis=1)

    # Adjacent-hour 7d load profile (h-1 and h+1 same-daytype anchor)
    hr_prof = hr_full[["window_id", "feeder_id", "date", "hour", "hr_match_daytype_7d"]].copy()
    hr_prof_prev = hr_prof.copy()
    hr_prof_prev["hour"] = (hr_prof_prev["hour"] + 1) % 24
    hr_prof_prev = hr_prof_prev.rename(columns={"hr_match_daytype_7d": "hr_prev1h_med_7d"})
    hr_prof_next = hr_prof.copy()
    hr_prof_next["hour"] = (hr_prof_next["hour"] - 1) % 24
    hr_prof_next = hr_prof_next.rename(columns={"hr_match_daytype_7d": "hr_next1h_med_7d"})

    df = target_rows.merge(hr_full, on=["window_id", "feeder_id", "date", "hour"], how="left")
    df = df.merge(w_intra, on=["window_id", "date", "hour"], how="left")
    df = df.merge(hr_prof_prev, on=["window_id", "feeder_id", "date", "hour"], how="left")
    df = df.merge(hr_prof_next, on=["window_id", "feeder_id", "date", "hour"], how="left")
    df = df.merge(daily_hist, on=["window_id", "feeder_id", "date"], how="left")
    df = _add_feeder_static_cols(df, feeders)
    df = _add_calendar_time_cols(df, calendar)

    h_rad = 2.0 * np.pi * df["hour"].to_numpy(dtype=np.float32) / 24.0
    anchor = df["hr_match_daytype_7d"].fillna(df["hr_med_7d"]).fillna(df["f_load_work_mean_7d"]).fillna(df["f_load_mean_7d"])
    denom = df["f_load_work_mean_7d"].fillna(df["f_load_mean_7d"]).clip(lower=0.1)
    lag1_fill = df["lag_1d_hr"].fillna(anchor)
    lag7_fill = df["lag_7d_hr"].fillna(anchor)

    derived = pd.DataFrame(
        {
            "hour_sin": np.sin(h_rad),
            "hour_cos": np.cos(h_rad),
            "hour_sin2": np.sin(2.0 * h_rad),
            "hour_cos2": np.cos(2.0 * h_rad),
            "anchor_hr": anchor,
            "lag_1d_hr_filled": lag1_fill,
            "lag_7d_hr_filled": lag7_fill,
            "hr_smooth_7d": 0.6 * anchor + 0.2 * df["hr_prev1h_med_7d"].fillna(anchor) + 0.2 * df["hr_next1h_med_7d"].fillna(anchor),
            "hr_shape_ratio": anchor / denom,
            "hr_load_util_7d": anchor / df["capacity_mw"].clip(lower=0.5),
            "temp_delta_x_anchor": df["temp_delta_7d_hr"] * anchor,
            "cdh_delta_x_anchor": df["cdh24_delta_7d_hr"] * anchor,
            "temp_x_anchor": df["temp_c"] * anchor,
            "cdh24_x_anchor": df["cdh_24"] * anchor,
            "cdh28_x_anchor": df["cdh_28"] * anchor,
            "hum_delta_x_anchor": df["hum_delta_7d_hr"] * anchor,
            "ramadan_x_hour": df["ramadan"] * (df["hour"] + 1),
            "offday_x_cat": df["is_offday"] * 10 + df["category_num"],
            "holiday_x_cat": df["is_holiday"] * 10 + df["category_num"],
            "temp_sq": df["temp_c"] ** 2,
            "lag_1d_vs_7d_ratio": lag1_fill / anchor.clip(lower=0.1),
            "lag_7d_vs_anchor_ratio": lag7_fill / anchor.clip(lower=0.1),
            "hr_3d_vs_7d_ratio": df["hr_mean_3d"].fillna(anchor) / anchor.clip(lower=0.1),
        },
        index=df.index,
    )
    return pd.concat([df, derived], axis=1)


def add_oof_shape_prior(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    y_tr: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compute fold-internal per-(feeder, hour, is_offday) and (feeder, hour, ramadan) normalized shape priors.

    Gives scale-invariant hour-of-day x day-type load anchor even when a feeder's
    lag_7d_hr (e.g. last Sunday or holiday) was shed/frozen!
    """
    denom_tr = df_tr["f_load_work_mean_7d"].fillna(df_tr["f_load_mean_7d"]).clip(lower=0.1).to_numpy()
    ratio_tr = np.clip(y_tr / denom_tr, 0.05, 5.0)
    tmp = df_tr[["feeder_id", "hour", "is_offday", "is_holiday", "ramadan", "category_num"]].copy()
    tmp["r"] = ratio_tr

    # Per (feeder_id, hour, is_offday) median ratio
    fho = tmp.groupby(["feeder_id", "hour", "is_offday"])["r"].median().to_dict()
    # Fallback per (category_num, hour, is_offday)
    cho = tmp.groupby(["category_num", "hour", "is_offday"])["r"].median().to_dict()
    # Per (feeder_id, hour, ramadan) median ratio
    fhr = tmp.groupby(["feeder_id", "hour", "ramadan"])["r"].median().to_dict()

    def _apply(d: pd.DataFrame) -> pd.DataFrame:
        den = d["f_load_work_mean_7d"].fillna(d["f_load_mean_7d"]).clip(lower=0.1).to_numpy()
        r_fho = np.array(
            [fho.get((f, h, o), cho.get((c, h, o), 1.0)) for f, h, o, c in zip(d["feeder_id"], d["hour"], d["is_offday"], d["category_num"])],
            dtype=np.float64,
        )
        r_fhr = np.array(
            [fhr.get((f, h, rm), r_fho[i]) for i, (f, h, rm) in enumerate(zip(d["feeder_id"], d["hour"], d["ramadan"]))],
            dtype=np.float64,
        )
        extra = pd.DataFrame(
            {
                "oof_shape_ratio": r_fho,
                "oof_shape_prior_mw": den * r_fho,
                "oof_ram_prior_mw": den * r_fhr,
                "anchor_vs_shape_prior": d["anchor_hr"].to_numpy() - den * r_fho,
            },
            index=d.index,
        )
        return pd.concat([d, extra], axis=1)

    shape_store = {
        "fho": {f"{k[0]}|{k[1]}|{k[2]}": float(v) for k, v in fho.items()},
        "cho": {f"{k[0]}|{k[1]}|{k[2]}": float(v) for k, v in cho.items()},
        "fhr": {f"{k[0]}|{k[1]}|{k[2]}": float(v) for k, v in fhr.items()},
    }
    return _apply(df_tr), _apply(df_va), shape_store


def apply_saved_shape_prior(d: pd.DataFrame, shape_store: dict) -> pd.DataFrame:
    fho = shape_store["fho"]
    cho = shape_store["cho"]
    fhr = shape_store["fhr"]
    den = d["f_load_work_mean_7d"].fillna(d["f_load_mean_7d"]).clip(lower=0.1).to_numpy()
    r_fho = np.array(
        [fho.get(f"{f}|{h}|{o}", cho.get(f"{c}|{h}|{o}", 1.0)) for f, h, o, c in zip(d["feeder_id"], d["hour"], d["is_offday"], d["category_num"])],
        dtype=np.float64,
    )
    r_fhr = np.array(
        [fhr.get(f"{f}|{h}|{rm}", r_fho[i]) for i, (f, h, rm) in enumerate(zip(d["feeder_id"], d["hour"], d["ramadan"]))],
        dtype=np.float64,
    )
    extra = pd.DataFrame(
        {
            "oof_shape_ratio": r_fho,
            "oof_shape_prior_mw": den * r_fho,
            "oof_ram_prior_mw": den * r_fhr,
            "anchor_vs_shape_prior": d["anchor_hr"].to_numpy() - den * r_fho,
        },
        index=d.index,
    )
    return pd.concat([d, extra], axis=1)


TASK_B_DROP_COLS = {
    "row_id", "window_id", "feeder_id", "date", "grid_station",
    "load_mw", "clean_load_mw", "is_pure_clean", "demand_mw", "fold",
    "trips_b0_7d", "trips_b1_7d", "trips_b2_7d", "trips_b3_7d",
    "trips_overload_7d", "trips_equip_7d", "trips_weather_7d",
    "trip_dur_min_1d", "trip_dur_min_7d", "hrs_since_last_trip_7d",
    "gs_trips_1d", "gs_trips_3d", "gs_trips_7d", "city_trips_1d", "city_trips_7d",
    "v_sag106_1d", "v_sag106_3d", "v_sag106_7d", "v_sag104_7d",
    "gs_v_min_1d", "gs_v_min_7d", "v_min_1d", "v_min_3d", "v_min_7d",
    "v_min_last6_1d", "v_mean_last6_1d", "v_min_last12_1d", "v_slope_1d",
    "v_std_7d", "v_drop_1d_vs_7d", "f_h23_volt_1d", "unlogged_zero_7d",
    "hrs_util_gt80_1d", "hrs_util_gt80_7d", "hrs_util_gt90_7d",
}


def get_task_b_feature_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in TASK_B_DROP_COLS and pd.api.types.is_numeric_dtype(df[c])]


def build_task_a_features(
    task_a_rows: pd.DataFrame,
    daily_hist: pd.DataFrame,
    weather_df: pd.DataFrame,
    feeders: pd.DataFrame,
    calendar: pd.DataFrame,
    pred_demand_df: pd.DataFrame,
    feeder_complaints_base: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Build complete leak-free V2 Task A 6-hour block feature table.

    Key V2 upgrades:
      - Exact utilization-cliff features (top-1/2/3 hourly util, sum(max(u-0.80,0)), sum(max(u-0.85,0)^2), hrs>85/95%)
      - Exact block-specific temporal hazard decay (hrs_since_trip + block*6, exp decays)
      - Exact wind>25 / wind>30 / rain>0 / temp>38 nonlinear cliffs & heatwave persistence
      - Pre-midnight last-6h voltage sag & utilization stress
    """
    w = weather_df.copy()
    w["block"] = (w["hour"] // 6).astype(np.int8)
    w["wind_gt20"] = (w["wind_kmh"] > 20.0).astype(np.int8)
    w["wind_gt30"] = (w["wind_kmh"] > 30.0).astype(np.int8)
    w["rain_pos"] = (w["rain_mm"] > 0.0).astype(np.int8)

    w_blk = (
        w.groupby(["window_id", "date", "block"])
        .agg(
            blk_temp_max=("temp_c", "max"),
            blk_temp_mean=("temp_c", "mean"),
            blk_temp_min=("temp_c", "min"),
            blk_hum_max=("humidity", "max"),
            blk_hum_mean=("humidity", "mean"),
            blk_wind_max=("wind_kmh", "max"),
            blk_wind_mean=("wind_kmh", "mean"),
            blk_wind_gt20_hrs=("wind_gt20", "sum"),
            blk_wind_gt30_hrs=("wind_gt30", "sum"),
            blk_rain_sum=("rain_mm", "sum"),
            blk_rain_max=("rain_mm", "max"),
            blk_rain_hrs=("rain_pos", "sum"),
            blk_cloud_mean=("cloud_pct", "mean"),
            blk_storm_max=("storm_index", "max"),
            blk_storm_sum=("storm_index", "sum"),
            blk_heat_idx_max=("heat_index", "max"),
            blk_cdh28_sum=("cdh_28", "sum"),
            blk_cdh32_sum=("cdh_32", "sum"),
        )
        .reset_index()
        .sort_values(["window_id", "date", "block"])
    )
    gw = w_blk.groupby("window_id", sort=False)
    w_blk["prev_blk_rain_sum"] = gw["blk_rain_sum"].shift(1).fillna(0.0)
    w_blk["prev_blk_wind_max"] = gw["blk_wind_max"].shift(1).fillna(w_blk["blk_wind_max"])
    w_blk["prev_blk_storm_max"] = gw["blk_storm_max"].shift(1).fillna(0.0)
    w_blk["prev_blk_temp_max"] = gw["blk_temp_max"].shift(1).fillna(w_blk["blk_temp_max"])

    # Cross-task hourly predicted demand -> utilization cliff features!
    pd_df = pred_demand_df.copy()
    pd_df["block"] = (pd_df["hour"] // 6).astype(np.int8)
    pd_df = pd_df.sort_values(["window_id", "feeder_id", "date", "hour"])
    pd_df["demand_ramp"] = pd_df.groupby(["window_id", "feeder_id", "date"])["pred_demand_mw"].diff().fillna(0.0)

    cap_map = dict(zip(feeders["feeder_id"], feeders["capacity_mw"]))
    gs_map = dict(zip(feeders["feeder_id"], feeders["grid_station"]))
    pd_df["cap_mw"] = pd_df["feeder_id"].map(cap_map).clip(lower=0.5)
    pd_df["grid_station"] = pd_df["feeder_id"].map(gs_map)
    pd_df["u"] = pd_df["pred_demand_mw"] / pd_df["cap_mw"]
    pd_df["u_over_80"] = np.maximum(pd_df["u"] - 0.80, 0.0)
    pd_df["u_over_85_sq"] = np.maximum(pd_df["u"] - 0.85, 0.0) ** 2
    pd_df["u_gt_85"] = (pd_df["u"] > 0.85).astype(np.int8)
    pd_df["u_gt_95"] = (pd_df["u"] > 0.95).astype(np.int8)

    d_blk = (
        pd_df.groupby(["window_id", "feeder_id", "date", "block"])
        .agg(
            pred_blk_max_mw=("pred_demand_mw", "max"),
            pred_blk_mean_mw=("pred_demand_mw", "mean"),
            pred_blk_min_mw=("pred_demand_mw", "min"),
            pred_blk_std_mw=("pred_demand_mw", "std"),
            pred_blk_max_ramp=("demand_ramp", "max"),
            pred_blk_max_util=("u", "max"),
            pred_blk_mean_util=("u", "mean"),
            pred_blk_p80_util=("u", lambda s: float(np.percentile(s, 80))),
            pred_blk_u_over80_sum=("u_over_80", "sum"),
            pred_blk_u_over85_sq_sum=("u_over_85_sq", "sum"),
            pred_blk_hrs_gt85=("u_gt_85", "sum"),
            pred_blk_hrs_gt95=("u_gt_95", "sum"),
        )
        .reset_index()
    )
    d_day = (
        pd_df.groupby(["window_id", "feeder_id", "date"])
        .agg(
            pred_day_max_mw=("pred_demand_mw", "max"),
            pred_day_mean_mw=("pred_demand_mw", "mean"),
            pred_day_max_util=("u", "max"),
            pred_day_hrs_gt85=("u_gt_85", "sum"),
        )
        .reset_index()
    )
    gs_hr = (
        pd_df.groupby(["window_id", "grid_station", "date", "hour", "block"])["pred_demand_mw"]
        .sum()
        .reset_index()
    )
    gs_blk = (
        gs_hr.groupby(["window_id", "grid_station", "date", "block"])
        .agg(pred_gs_blk_max_mw=("pred_demand_mw", "max"), pred_gs_blk_mean_mw=("pred_demand_mw", "mean"))
        .reset_index()
    )

    df = task_a_rows.copy()
    df = df.merge(daily_hist, on=["window_id", "feeder_id", "date"], how="left")
    df = df.merge(w_blk, on=["window_id", "date", "block"], how="left")
    df = df.merge(d_blk, on=["window_id", "feeder_id", "date", "block"], how="left")
    df = df.merge(d_day, on=["window_id", "feeder_id", "date"], how="left")
    df = _add_feeder_static_cols(df, feeders)
    df = df.merge(gs_blk, on=["window_id", "grid_station", "date", "block"], how="left")
    df = _add_calendar_time_cols(df, calendar)

    # Station & city 00:00 complaints context
    c_gs = (
        df[df["block"] == 0]
        .groupby(["window_id", "grid_station", "date"])["complaints_00"]
        .agg(gs_complaints_00_sum="sum", gs_complaints_00_mean="mean")
        .reset_index()
    )
    c_city = (
        df[df["block"] == 0]
        .groupby(["window_id", "date"])["complaints_00"]
        .mean()
        .rename("city_complaints_00_mean")
        .reset_index()
    )
    df = df.merge(c_gs, on=["window_id", "grid_station", "date"], how="left")
    df = df.merge(c_city, on=["window_id", "date"], how="left")

    b = df["block"].to_numpy(dtype=np.float32)
    c00 = df["complaints_00"].to_numpy(dtype=np.float64)
    if feeder_complaints_base is not None:
        base_c = df["feeder_id"].map(feeder_complaints_base).fillna(2.5).to_numpy(dtype=np.float64)
    else:
        base_c = df["gs_complaints_00_mean"].fillna(2.5).to_numpy(dtype=np.float64)

    hrs_blk = df["hrs_since_last_trip_7d"].to_numpy(dtype=np.float64) + b * 6.0
    trips_same_blk = np.select(
        [b == 0, b == 1, b == 2, b == 3],
        [df["trips_b0_7d"], df["trips_b1_7d"], df["trips_b2_7d"], df["trips_b3_7d"]],
        default=0.0,
    )
    max_u = df["pred_blk_max_util"].to_numpy(dtype=np.float64)

    extra = pd.DataFrame(
        {
            "complaints_00_log1p": np.log1p(np.maximum(c00, 0.0)),
            "complaints_00_rel": c00 / (base_c + 0.5),
            "complaints_00_diff": c00 - base_c,
            "complaints_00_gs_share": c00 / np.maximum(df["gs_complaints_00_sum"].to_numpy(dtype=np.float64), 1.0),
            "complaints_00_decay": c00 * np.exp(-b * 0.35),
            "trips_same_block_7d": trips_same_blk,
            "hrs_since_trip_at_blk": hrs_blk,
            "trip_decay_12h": np.exp(-hrs_blk / 12.0),
            "trip_decay_36h": np.exp(-hrs_blk / 36.0),
            "pred_blk_vs_7d_ratio": df["pred_blk_mean_mw"] / df["f_load_work_mean_7d"].clip(lower=0.1),
            "pred_blk_over_85": np.maximum(max_u - 0.85, 0.0),
            "pred_blk_over_95": np.maximum(max_u - 0.95, 0.0),
            "util_x_age": max_u * df["transformer_age_years"],
            "util_x_temp": max_u * df["blk_temp_max"],
            "util_x_loss": max_u * (df["loss_band_num"] + 1),
            "util_x_crit": max_u * (df["critical"] + 1),
            "blk_wind_over_25": np.maximum(df["blk_wind_max"] - 25.0, 0.0),
            "blk_wind_over_30": np.maximum(df["blk_wind_max"] - 30.0, 0.0),
            "blk_temp_over_38": np.maximum(df["blk_temp_max"] - 38.0, 0.0),
            "storm_x_age": df["blk_storm_max"] * df["transformer_age_years"],
            "rain_x_wind": df["blk_rain_sum"] * df["blk_wind_max"],
            "complaints_x_trips7d": c00 * (df["trips_7d"] + 1.0),
            "complaints_x_util": c00 * max_u,
            "blk_sin": np.sin(2.0 * np.pi * b / 4.0),
            "blk_cos": np.cos(2.0 * np.pi * b / 4.0),
        },
        index=df.index,
    )
    return pd.concat([df, extra], axis=1)


TASK_A_DROP_COLS = {
    "row_id", "window_id", "feeder_id", "date", "grid_station",
    "complaints_24h", "trip", "fold",
}


def add_trip_intensity(rows: pd.DataFrame, trips: pd.DataFrame) -> pd.DataFrame:
    """Weight trips in the seven days before midnight by their age at block start."""
    intensity = np.zeros(len(rows))
    if not trips.empty:
        day = trips["trip_dt"].dt.normalize()
        hour = (trips["trip_dt"] - day) / pd.Timedelta(hours=1)
        at_midnight = np.exp((hour - 24.0) / 96.0)
        daily = at_midnight.groupby([trips["window_id"], trips["feeder_id"], day]).sum()
        for lag in range(1, 8):
            keys = pd.MultiIndex.from_arrays([
                rows["window_id"], rows["feeder_id"], rows["date"] - pd.Timedelta(days=lag),
            ])
            intensity += daily.reindex(keys, fill_value=0.0).to_numpy() * np.exp(-24.0 * (lag - 1) / 96.0)
    return rows.assign(
        trip_intensity_96h=intensity * np.exp(-6.0 * rows["block"].to_numpy() / 96.0),
        complaints_after_trip=rows["complaints_00"].where(rows["trips_1d"] > 0, 0.0),
    )


def get_task_a_feature_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in TASK_A_DROP_COLS and pd.api.types.is_numeric_dtype(df[c])]
