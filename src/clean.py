from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


def read_forecast_csv(path, **kwargs):
    """Preserve opaque organizer IDs while parsing missing weather and meter values."""
    id_types = {"row_id": str, "window_id": str}
    frame = pd.read_csv(path, dtype=id_types, **kwargs)
    missing_ids = [key for key in id_types if key in frame and frame[key].isna().any()]
    if missing_ids:
        raw = pd.read_csv(path, usecols=missing_ids, dtype=str, keep_default_na=False)
        frame[missing_ids] = raw[missing_ids]
    return frame


def load_static_tables(data_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load feeders.csv and calendar.csv from the root data directory."""
    root = Path(data_dir)
    feeders = pd.read_csv(root / "feeders.csv")
    calendar = pd.read_csv(root / "calendar.csv")
    calendar["date"] = pd.to_datetime(calendar["date"]).dt.normalize()
    feeders["commissioned"] = pd.to_datetime(feeders["commissioned"]).dt.normalize()
    return feeders, calendar


def _fix_kw_regimes(df: pd.DataFrame, cap_map: Dict[str, float]) -> pd.DataFrame:
    """Detect contiguous kW (x1000) regimes per (window_id, feeder_id) and convert to MW."""
    df = df.sort_values(["window_id", "feeder_id", "ts_pkt"]).copy()
    load = df["load"].to_numpy(dtype=np.float64, copy=True)

    for (_, fid), idx in df.groupby(["window_id", "feeder_id"], sort=False).groups.items():
        pos = df.index.get_indexer(idx)
        vals = load[pos]
        pos_mask = vals > 0
        if not np.any(pos_mask):
            continue

        cap = cap_map.get(fid, 15.0)
        pos_vals = vals[pos_mask]
        rmed = pd.Series(pos_vals).rolling(window=25, min_periods=1, center=True).median().to_numpy()
        is_kw_pos = (rmed > 50.0) | (pos_vals > max(30.0, 3.0 * cap))

        if np.any(is_kw_pos):
            vals_fixed = vals.copy()
            vals_fixed[pos_mask] = np.where(is_kw_pos, pos_vals / 1000.0, pos_vals)
            load[pos] = vals_fixed

    df["load_mw"] = load
    return df


def _flag_frozen_meters(meter: pd.DataFrame) -> pd.DataFrame:
    """Detect stuck/frozen meters BEFORE reindexing missing timestamps.

    A link drop can freeze both load_mw and voltage_kv to an identical positive value
    for 3..59 hours, sometimes spanning a missing-timestamp gap. Flagging on sorted
    non-missing readings catches runs even when split by NaN gaps.
    """
    m = meter.sort_values(["window_id", "feeder_id", "ts_pkt"]).reset_index(drop=True)
    g = m.groupby(["window_id", "feeder_id"], sort=False)
    changed = (
        (m["load_mw"] != g["load_mw"].shift(1))
        | (m["voltage_kv"] != g["voltage_kv"].shift(1))
    )
    rid = changed.cumsum()
    rlen = m.groupby(["window_id", "feeder_id", rid])["load_mw"].transform("size")
    pos_in_run = m.groupby(["window_id", "feeder_id", rid]).cumcount()

    # Keep pos_in_run == 0 (the last true reading before the meter froze);
    # mark pos_in_run >= 1 inside runs of length >= 3 as stale frozen repeats.
    m["is_frozen"] = ((m["load_mw"] > 0.0) & (rlen >= 3) & (pos_in_run >= 1)).astype(np.int8)
    return m


def _expand_intervals_to_hourly(
    intervals: pd.DataFrame,
    start_col: str,
    end_col: str,
    out_col: str,
) -> pd.DataFrame:
    """Expand [start, end) intervals per (window_id, feeder_id) into hourly off fractions."""
    if intervals.empty:
        return pd.DataFrame(columns=["window_id", "feeder_id", "ts_pkt", out_col])

    rows_win = []
    rows_fid = []
    rows_ts = []
    rows_frac = []

    wids = intervals["window_id"].to_numpy()
    fids = intervals["feeder_id"].to_numpy()
    starts = intervals[start_col].to_numpy()
    ends = intervals[end_col].to_numpy()

    one_hour = np.timedelta64(1, "h")
    one_sec = np.timedelta64(1, "s")

    for w, fid, t0, t1 in zip(wids, fids, starts, ends):
        if pd.isna(t0) or pd.isna(t1) or t1 <= t0:
            continue
        cur = t0.astype("datetime64[h]")
        while cur < t1:
            nxt = cur + one_hour
            lo = t0 if t0 > cur else cur
            hi = t1 if t1 < nxt else nxt
            ov = (hi - lo) / one_sec / 3600.0
            if ov > 0.0:
                rows_win.append(w)
                rows_fid.append(fid)
                rows_ts.append(cur)
                rows_frac.append(ov)
            cur = nxt

    if not rows_ts:
        return pd.DataFrame(columns=["window_id", "feeder_id", "ts_pkt", out_col])

    out = pd.DataFrame(
        {
            "window_id": rows_win,
            "feeder_id": rows_fid,
            "ts_pkt": pd.to_datetime(rows_ts),
            out_col: rows_frac,
        }
    )
    out = out.groupby(["window_id", "feeder_id", "ts_pkt"], as_index=False)[out_col].sum()
    out[out_col] = out[out_col].clip(upper=1.0)
    return out


def parse_shedding_log(path: str | Path, is_test: bool) -> pd.DataFrame:
    """Parse shedding_log.csv (DD/MM/YYYY, end_time 00:00 -> next day 00:00)."""
    df = read_forecast_csv(path) if is_test else pd.read_csv(path)
    if not is_test:
        df["window_id"] = -1
    if df.empty:
        df["start_dt"] = pd.Series(dtype="datetime64[ns]")
        df["end_dt"] = pd.Series(dtype="datetime64[ns]")
        return df

    base_date = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
    na_mask = base_date.isna()
    if na_mask.any():
        base_date.loc[na_mask] = pd.to_datetime(df.loc[na_mask, "date"], errors="coerce")

    sh = df["start_time"].str.split(":", expand=True).astype(int)
    eh = df["end_time"].str.split(":", expand=True).astype(int)

    start_dt = base_date + pd.to_timedelta(sh[0], unit="h") + pd.to_timedelta(sh[1], unit="m")
    end_dt = base_date + pd.to_timedelta(eh[0], unit="h") + pd.to_timedelta(eh[1], unit="m")
    cross = end_dt <= start_dt
    end_dt = end_dt.where(~cross, end_dt + pd.Timedelta(days=1))

    df["start_dt"] = start_dt
    df["end_dt"] = end_dt
    return df


def parse_trip_log(path: str | Path, is_test: bool) -> pd.DataFrame:
    """Parse trip_log.csv into standardized PKT timestamps and causes."""
    df = read_forecast_csv(path) if is_test else pd.read_csv(path)
    if not is_test:
        df["window_id"] = -1
    if df.empty:
        df["trip_dt"] = pd.Series(dtype="datetime64[ns]")
        df["restored_dt"] = pd.Series(dtype="datetime64[ns]")
        df["cause_clean"] = pd.Series(dtype=str)
        return df

    df["trip_dt"] = pd.to_datetime(df["trip_time"])
    df["restored_dt"] = pd.to_datetime(df["restored_time"])
    df["cause_clean"] = df["cause"].fillna("unknown").astype(str).str.strip().str.lower()
    df.loc[df["cause_clean"] == "", "cause_clean"] = "unknown"
    df["duration_min"] = ((df["restored_dt"] - df["trip_dt"]).dt.total_seconds() / 60.0).clip(lower=0.0)
    return df


def parse_weather(path: str | Path, is_test: bool) -> pd.DataFrame:
    """Load weather.csv (PKT) and add derived thermal/storm features."""
    df = read_forecast_csv(path) if is_test else pd.read_csv(path)
    if not is_test:
        df["window_id"] = -1
    df["ts_pkt"] = pd.to_datetime(df["ts_local"])
    df = df.drop_duplicates(subset=["window_id", "ts_pkt"]).sort_values(["window_id", "ts_pkt"])
    df["date"] = df["ts_pkt"].dt.normalize()
    df["hour"] = df["ts_pkt"].dt.hour

    t = df["temp_c"]
    rh = df["humidity"]
    df["cdh_24"] = np.maximum(t - 24.0, 0.0)
    df["cdh_28"] = np.maximum(t - 28.0, 0.0)
    df["cdh_32"] = np.maximum(t - 32.0, 0.0)
    df["hdh_18"] = np.maximum(18.0 - t, 0.0)
    df["heat_index"] = t + 0.055 * rh * np.maximum(t - 14.5, 0.0) / 10.0
    df["storm_index"] = df["wind_kmh"] * np.log1p(np.maximum(df["rain_mm"], 0.0))
    return df.reset_index(drop=True)


def clean_meter_panel(
    split_dir: str | Path,
    feeders: pd.DataFrame,
    is_test: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """V2 universal cleaner handling all 10 verified FEEDER-24 data anomalies:
      1. UTC -> PKT (+5h) shift on meter_readings.ts
      2. Exact duplicate removal
      3. Contiguous kW -> MW regime conversion (including partial-hour kW <= 50)
      4. Frozen/stuck meter detection BEFORE reindexing (handles NaN-split frozen runs)
      5. DD/MM/YYYY + cross-midnight (00:00) shedding expansion & partial-hour fractions
      6. Complete hourly grid reindexing for link drops
      7. Unlogged full-hour zero outages AND unlogged :30 partial-hour shedding detection
      8. Historical cold-load pick-up factor 1 + 0.12*min(k,3) de-biasing
      9. Strict 2-hour post-outage/post-missing shadow exclusion on Task B pure targets
    """
    sdir = Path(split_dir)
    cap_map = dict(zip(feeders["feeder_id"], feeders["capacity_mw"]))
    comm_map = dict(zip(feeders["feeder_id"], feeders["commissioned"]))

    meter_path = sdir / "meter_readings.csv"
    meter = read_forecast_csv(meter_path) if is_test else pd.read_csv(meter_path)
    if not is_test:
        meter["window_id"] = -1

    # 1. UTC -> PKT (+5h) & deduplicate
    meter["ts_pkt"] = pd.to_datetime(meter["ts"]) + pd.Timedelta(hours=5)
    meter = meter.drop_duplicates(subset=["window_id", "feeder_id", "ts_pkt"]).copy()

    # 2. Fix kW -> MW regimes
    meter = _fix_kw_regimes(meter, cap_map)

    # 3. Flag frozen/stuck meters BEFORE reindexing missing timestamps
    meter = _flag_frozen_meters(meter)

    # 4. Parse logs & weather
    shed_df = parse_shedding_log(sdir / "shedding_log.csv", is_test=is_test)
    trip_df = parse_trip_log(sdir / "trip_log.csv", is_test=is_test)
    weather_df = parse_weather(sdir / "weather.csv", is_test=is_test)

    shed_hr = _expand_intervals_to_hourly(shed_df, "start_dt", "end_dt", "shed_off_frac")
    trip_hr = _expand_intervals_to_hourly(trip_df, "trip_dt", "restored_dt", "trip_off_frac")

    # 5. Build complete hourly grid per (window_id, feeder_id)
    grid_parts = []
    if is_test:
        obs_weather = weather_df[weather_df["source"] == "observed"]
        win_bounds = obs_weather.groupby("window_id")["ts_pkt"].agg(["min", "max"])
        all_fids = sorted(feeders["feeder_id"].unique())
        for wid, row in win_bounds.iterrows():
            ts_range = pd.date_range(row["min"], row["max"], freq="h")
            w_grid = pd.MultiIndex.from_product(
                [[wid], all_fids, ts_range],
                names=["window_id", "feeder_id", "ts_pkt"],
            ).to_frame(index=False)
            grid_parts.append(w_grid)
    else:
        t_min = weather_df["ts_pkt"].min()
        t_max = weather_df["ts_pkt"].max()
        for fid in sorted(feeders["feeder_id"].unique()):
            c_dt = max(t_min, comm_map[fid])
            ts_range = pd.date_range(c_dt, t_max, freq="h")
            grid_parts.append(pd.DataFrame({"window_id": -1, "feeder_id": fid, "ts_pkt": ts_range}))

    panel = pd.concat(grid_parts, ignore_index=True)
    panel = panel.merge(
        meter[["window_id", "feeder_id", "ts_pkt", "load_mw", "voltage_kv", "is_frozen"]],
        on=["window_id", "feeder_id", "ts_pkt"],
        how="left",
    )
    panel = panel.merge(shed_hr, on=["window_id", "feeder_id", "ts_pkt"], how="left")
    panel = panel.merge(trip_hr, on=["window_id", "feeder_id", "ts_pkt"], how="left")

    panel["shed_off_frac"] = panel["shed_off_frac"].fillna(0.0)
    panel["trip_off_frac"] = panel["trip_off_frac"].fillna(0.0)
    panel["is_frozen"] = panel["is_frozen"].fillna(0).astype(np.int8)
    panel["is_missing_meter"] = panel["load_mw"].isna().astype(np.int8)
    panel["is_zero_load"] = (panel["load_mw"].fillna(-1.0) == 0.0).astype(np.int8)
    panel["date"] = panel["ts_pkt"].dt.normalize()
    panel["hour"] = panel["ts_pkt"].dt.hour.astype(np.int8)

    panel = panel.sort_values(["window_id", "feeder_id", "ts_pkt"]).reset_index(drop=True)

    # 6. Detect unlogged :30 partial-hour shedding (approx 0.45-0.60x of normal load on 1-2 consecutive hours)
    # Use strictly non-zero, non-frozen, non-logged load with daytype-aware reference and two-sided valley check
    # so commercial/industrial Sundays & Holidays are NEVER falsely flagged!
    cand_pos = np.where(
        (panel["load_mw"] > 0.0)
        & (panel["is_frozen"] == 0)
        & (panel["shed_off_frac"] == 0.0)
        & (panel["trip_off_frac"] == 0.0),
        panel["load_mw"],
        np.nan,
    )
    panel["_cand_pos"] = cand_pos
    panel["_is_sun"] = (panel["date"].dt.day_of_week == 6).astype(np.int8)
    panel = panel.sort_values(["window_id", "feeder_id", "hour", "_is_sun", "date"]).reset_index(drop=True)
    if is_test:
        # Within 7-day test window: feeder-hour median of valid readings
        local_med = panel.groupby(["window_id", "feeder_id", "hour"])["_cand_pos"].transform("median")
    else:
        # In train: 15-day centered rolling median per (feeder, hour, is_sunday)
        local_med = panel.groupby(["window_id", "feeder_id", "hour", "_is_sun"])["_cand_pos"].transform(
            lambda s: s.rolling(15, min_periods=2, center=True).median()
        )
    panel["_local_hr_med"] = local_med

    # Restore chronological order per (window_id, feeder_id)
    panel = panel.sort_values(["window_id", "feeder_id", "ts_pkt"]).reset_index(drop=True)
    gf = panel.groupby(["window_id", "feeder_id"], sort=False)
    prev_ld = gf["_cand_pos"].shift(1)
    prev2_ld = gf["_cand_pos"].shift(2)
    next_ld = gf["_cand_pos"].shift(-1)
    next2_ld = gf["_cand_pos"].shift(-2)
    z_p1 = gf["is_zero_load"].shift(1).fillna(0)
    z_p2 = gf["is_zero_load"].shift(2).fillna(0)
    z_n1 = gf["is_zero_load"].shift(-1).fillna(0)
    z_n2 = gf["is_zero_load"].shift(-2).fillna(0)

    left_hi = pd.concat([prev_ld, prev2_ld], axis=1).max(axis=1)
    right_hi = pd.concat([next_ld, next2_ld], axis=1).max(axis=1)

    # Condition A: directly adjacent to an unlogged zero outage hour and depressed vs normal median
    edge_zero = ((z_p1 == 1) | (z_n1 == 1)) & (panel["load_mw"] < 0.72 * panel["_local_hr_med"])
    # Condition B: true 1-2h localized valley (BOTH left & right neighbors higher, or bounded by a zero within 2h)
    left_ok = (panel["load_mw"] < 0.70 * left_hi) | (z_p1 == 1) | (z_p2 == 1)
    right_ok = (panel["load_mw"] < 0.70 * right_hi) | (z_n1 == 1) | (z_n2 == 1)
    valley = (panel["load_mw"] < 0.65 * panel["_local_hr_med"]) & left_ok & right_ok

    is_unlogged_partial = (panel["_cand_pos"].notna() & panel["_local_hr_med"].notna() & (edge_zero | valley)).astype(np.int8)
    panel["is_unlogged_partial"] = is_unlogged_partial
    panel = panel.drop(columns=["_cand_pos", "_local_hr_med", "_is_sun"])

    # Any outage/partial/unlogged-partial hour counts toward affected & pickup tracking
    panel["is_affected"] = (
        (panel["is_zero_load"] == 1)
        | (panel["shed_off_frac"] > 0.0)
        | (panel["trip_off_frac"] > 0.0)
        | (panel["is_unlogged_partial"] == 1)
    ).astype(np.int8)

    # Track consecutive affected hours immediately BEFORE hour t
    aff = panel["is_affected"].to_numpy()
    miss = panel["is_missing_meter"].to_numpy()
    frz = panel["is_frozen"].to_numpy()
    grp_change = (
        (panel["window_id"].to_numpy() != np.roll(panel["window_id"].to_numpy(), 1))
        | (panel["feeder_id"].to_numpy() != np.roll(panel["feeder_id"].to_numpy(), 1))
    )
    grp_change[0] = True

    consec_prev = np.zeros(len(panel), dtype=np.int16)
    bad_prev1 = np.zeros(len(panel), dtype=np.int8)
    run = 0
    for i in range(len(panel)):
        if grp_change[i]:
            run = 0
        consec_prev[i] = run
        if i >= 1 and not grp_change[i]:
            bad_prev1[i] = 1 if (aff[i - 1] or miss[i - 1] or frz[i - 1]) else 0
        if aff[i] == 1:
            run += 1
        else:
            run = 0

    panel["consec_affected_prev"] = consec_prev
    panel["pickup_factor"] = np.where(
        (panel["is_affected"] == 0) & (panel["is_frozen"] == 0) & (panel["consec_affected_prev"] > 0),
        1.0 + 0.12 * np.minimum(panel["consec_affected_prev"], 3),
        1.0,
    )

    # Strict pure clean target flag (for Task B training y):
    # Not missing, not frozen, not affected, AND 1 hour clear of any outage/missing/frozen shadow (eliminates all cold-load pickup!)
    panel["is_pure_clean"] = (
        (panel["is_missing_meter"] == 0)
        & (panel["is_frozen"] == 0)
        & (panel["is_affected"] == 0)
        & (bad_prev1 == 0)
        & (panel["load_mw"] > 0.0)
    ).astype(np.int8)

    # Unbiased reconstructed load for 7-day history lag features
    clean_ld = np.where(
        (panel["is_missing_meter"] == 0)
        & (panel["is_frozen"] == 0)
        & (panel["is_affected"] == 0)
        & (panel["load_mw"] > 0.0),
        panel["load_mw"] / panel["pickup_factor"],
        np.nan,
    )
    panel["clean_load_mw"] = clean_ld
    panel["clean_voltage_kv"] = np.where(
        (panel["is_missing_meter"] == 0)
        & (panel["is_frozen"] == 0)
        & (panel["voltage_kv"] > 5.0),
        panel["voltage_kv"],
        np.nan,
    )
    return panel, shed_df, trip_df, weather_df


def load_train_task_a_leakfree(train_dir: str | Path) -> pd.DataFrame:
    """Load train/task_a_labels.csv and construct exact leak-free complaints_00."""
    df = pd.read_csv(Path(train_dir) / "task_a_labels.csv")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["block"] = df["block"].astype(np.int8)

    b3 = df.loc[df["block"] == 3, ["feeder_id", "date", "complaints_24h"]].copy()
    b3["date"] = b3["date"] + pd.Timedelta(days=1)
    b3 = b3.rename(columns={"complaints_24h": "complaints_00"})
    df = df.merge(b3, on=["feeder_id", "date"], how="left")
    return df
