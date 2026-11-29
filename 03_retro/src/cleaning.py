"""
Technoverse 5.0 "FEEDER-24" — Deterministic, Leak-Free Data Cleaning Module.

Applies every verified fix from FORENSICS_REPORT.md identically to train/
and any unseen test/ directory matching the competition schema:
  1. Feeder ID canonicalization (strip, upper, O->0, zero-pad F##).
  2. UTC -> PKT (+5h) shift, deduplication, sorting, complete hourly grid
     reindexing with explicit `is_missing` mask.
  3. Exact kW -> MW fix for the 7 known train feeders + generic unseen-data
     guard (`load > 10 * capacity_mw` or window median `> 10 * capacity_mw`).
  4. Flatlined / stuck meter detection (consecutive identical non-zero load
     runs of length >= 3) -> `is_stuck` flag + mask `load`/`voltage_kv` to NaN.
  5. Shedding log (%d/%m/%Y, midnight 00:00 wraparound -> 24:00, swapped-time
     guard, exact fractional hourly overlap `shed_overlap` in [0, 1]) &
     Trip log (cause NaN -> 'unknown', `trip_overlap` in [0, 1]).
  6. Combined observed outage flags (`is_outage_obs` catches ~13% unlogged
     zero-load outages), `consecutive_shed_k` (capped at 3), `is_pickup_hour`.
  7. Task B clean unshed target (`demand_mw_clean`) with CLPU de-spiking
     `load / (1 + 0.12 * k)`, excluding outages/partial `:30` shed hours/stuck/
     missing rows and pre-2026-02-01 F12 rows; plus `load_despiked` for clean
     history lag features.
  8. Task A leak-free `complaints_24h` alignment (`prev_day_c_b3` broadcast
     across blocks 0..3 in train to match test's 00:00 snapshot).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

# Exact verified PKT cutover timestamps for the 7 kW-flipped feeders in train
KNOWN_KW_CUTOVERS_PKT: Dict[str, pd.Timestamp] = {
    "F04": pd.Timestamp("2025-11-01 04:00:00"),
    "F05": pd.Timestamp("2025-09-08 22:00:00"),
    "F13": pd.Timestamp("2025-10-27 12:00:00"),
    "F15": pd.Timestamp("2026-01-21 17:00:00"),
    "F24": pd.Timestamp("2025-08-21 04:00:00"),
    "F26": pd.Timestamp("2025-10-26 01:00:00"),
    "F33": pd.Timestamp("2025-09-21 08:00:00"),
}

F12_SPLIT_DATE_PKT = pd.Timestamp("2026-02-01 00:00:00")
CLPU_RATE = 0.12
CLPU_MAX_K = 3


def canonicalize_feeder_id(series: pd.Series) -> pd.Series:
    """Normalize feeder IDs (whitespace, casing, O/0 typo, zero-padding F01..F40)."""
    s = series.astype(str).str.strip().str.upper().str.replace("O", "0", regex=False)
    nums = s.str.extract(r"(\d+)", expand=False)
    out = s.copy()
    valid = nums.notna()
    out.loc[valid] = "F" + nums.loc[valid].astype(int).astype(str).str.zfill(2)
    return out


def clean_feeders(feeders_df: pd.DataFrame) -> pd.DataFrame:
    df = feeders_df.copy()
    df["feeder_id"] = canonicalize_feeder_id(df["feeder_id"])
    df["grid_station"] = df["grid_station"].astype(str).str.strip().str.upper()
    df["category"] = df["category"].astype(str).str.strip().str.lower()
    df["loss_band"] = df["loss_band"].astype(str).str.strip().str.upper()
    df["critical"] = df["critical"].astype(int)
    df["capacity_mw"] = pd.to_numeric(df["capacity_mw"], errors="coerce").astype(float)
    df["transformer_age_years"] = pd.to_numeric(df["transformer_age_years"], errors="coerce").astype(float)
    df["priority_weight"] = pd.to_numeric(df["priority_weight"], errors="coerce").astype(float)
    df["commissioned_dt"] = pd.to_datetime(df["commissioned"], errors="coerce")
    return df


def clean_calendar(calendar_df: pd.DataFrame) -> pd.DataFrame:
    df = calendar_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
    df["date"] = df["date_dt"].dt.strftime("%Y-%m-%d")
    df["is_holiday"] = pd.to_numeric(df["is_holiday"], errors="coerce").fillna(0).astype(int)
    df["ramadan"] = pd.to_numeric(df["ramadan"], errors="coerce").fillna(0).astype(int)
    return df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)


def clean_weather(weather_df: pd.DataFrame) -> pd.DataFrame:
    df = weather_df.copy()
    df["ts_pkt"] = pd.to_datetime(df["ts_local"], errors="coerce")
    key_cols = (["window_id"] if "window_id" in df.columns else []) + ["ts_pkt"]
    df = df.drop_duplicates(subset=key_cols, keep="first").sort_values(key_cols).reset_index(drop=True)
    for col in ["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df["source"] = df["source"].astype(str).str.strip().str.lower()
    return df


def _parse_hhmm_to_hours(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    m = s.str.extract(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
    out = pd.Series(np.nan, index=series.index, dtype=float)
    valid = m[0].notna() & m[1].notna()
    hrs = pd.to_numeric(m.loc[valid, 0], errors="coerce")
    mins = pd.to_numeric(m.loc[valid, 1], errors="coerce")
    secs = pd.to_numeric(m.loc[valid, 2], errors="coerce").fillna(0.0)
    out.loc[valid] = hrs + mins / 60.0 + secs / 3600.0
    return out


def clean_shedding_log(shed_df: pd.DataFrame, valid_feeders: Optional[set] = None) -> pd.DataFrame:
    """Clean shedding_log.csv: DD/MM/YYYY dates, 00:00 midnight wrap, swapped-time guard."""
    df = shed_df.copy()
    if len(df) == 0:
        df["start_ts"] = pd.Series(dtype="datetime64[ns]")
        df["end_ts"] = pd.Series(dtype="datetime64[ns]")
        df["duration_hr"] = pd.Series(dtype=float)
        return df

    df["feeder_id"] = canonicalize_feeder_id(df["feeder_id"])
    if valid_feeders is not None:
        df = df[df["feeder_id"].isin(valid_feeders)].copy()

    raw_dates = df["date"].astype(str).str.strip()
    parsed = pd.to_datetime(raw_dates, format="%d/%m/%Y", errors="coerce")
    na_mask = parsed.isna()
    if na_mask.any():
        parsed.loc[na_mask] = pd.to_datetime(raw_dates[na_mask], format="%Y-%m-%d", errors="coerce")
    na_mask = parsed.isna()
    if na_mask.any():
        parsed.loc[na_mask] = pd.to_datetime(raw_dates[na_mask], dayfirst=True, errors="coerce")
    df["parsed_date"] = parsed

    start_hr = _parse_hhmm_to_hours(df["start_time"])
    end_hr = _parse_hhmm_to_hours(df["end_time"])

    # Midnight wraparound: end_time == 00:00 (or early morning after late-night start)
    midnight_wrap = (end_hr == 0.0) & (start_hr > 0.0)
    end_hr = end_hr.where(~midnight_wrap, 24.0)

    # Generic guard for overnight wrap (e.g., 23:30 -> 00:30) or swapped times
    neg = end_hr < start_hr
    if neg.any():
        # If start >= 20 and end <= 6, treat as overnight wrap (+24h); otherwise swap
        overnight = neg & (start_hr >= 20.0) & (end_hr <= 6.0)
        end_hr = end_hr.where(~overnight, end_hr + 24.0)
        still_neg = end_hr < start_hr
        if still_neg.any():
            s_tmp = start_hr.loc[still_neg].copy()
            start_hr.loc[still_neg] = end_hr.loc[still_neg]
            end_hr.loc[still_neg] = s_tmp

    df["start_hr"] = start_hr
    df["end_hr"] = end_hr
    df["duration_hr"] = df["end_hr"] - df["start_hr"]
    df = df[df["parsed_date"].notna() & (df["duration_hr"] > 0) & (df["duration_hr"] <= 12)].copy()

    df["start_ts"] = df["parsed_date"] + pd.to_timedelta(df["start_hr"], unit="h")
    df["end_ts"] = df["parsed_date"] + pd.to_timedelta(df["end_hr"], unit="h")
    df["type"] = df["type"].astype(str).str.strip().str.lower()

    dedup_cols = (["window_id"] if "window_id" in df.columns else []) + ["feeder_id", "start_ts", "end_ts"]
    df = df.drop_duplicates(subset=dedup_cols).sort_values(dedup_cols).reset_index(drop=True)
    return df


def clean_trip_log(trip_df: pd.DataFrame, valid_feeders: Optional[set] = None) -> pd.DataFrame:
    """Clean trip_log.csv: canonicalize feeder IDs, guard swapped times, impute cause='unknown'."""
    df = trip_df.copy()
    if len(df) == 0:
        df["trip_ts"] = pd.Series(dtype="datetime64[ns]")
        df["restored_ts"] = pd.Series(dtype="datetime64[ns]")
        df["duration_hr"] = pd.Series(dtype=float)
        return df

    df["feeder_id"] = canonicalize_feeder_id(df["feeder_id"])
    if valid_feeders is not None:
        df = df[df["feeder_id"].isin(valid_feeders)].copy()

    t0 = pd.to_datetime(df["trip_time"], errors="coerce")
    t1 = pd.to_datetime(df["restored_time"], errors="coerce")

    # Guard against swapped timestamps
    swapped = t0.notna() & t1.notna() & (t1 < t0)
    if swapped.any():
        tmp = t0.loc[swapped].copy()
        t0.loc[swapped] = t1.loc[swapped]
        t1.loc[swapped] = tmp

    df["trip_ts"] = t0
    df["restored_ts"] = t1
    df["duration_hr"] = (df["restored_ts"] - df["trip_ts"]).dt.total_seconds() / 3600.0
    df = df[df["trip_ts"].notna() & df["restored_ts"].notna() & (df["duration_hr"] > 0) & (df["duration_hr"] <= 48)].copy()

    df["cause"] = df["cause"].fillna("unknown").astype(str).str.strip().str.lower()
    df.loc[df["cause"].isin(["", "nan", "none"]), "cause"] = "unknown"

    dedup_cols = (["window_id"] if "window_id" in df.columns else []) + ["feeder_id", "trip_ts", "restored_ts"]
    df = df.drop_duplicates(subset=dedup_cols).sort_values(dedup_cols).reset_index(drop=True)
    return df


def _build_hourly_overlap_series(
    intervals_df: pd.DataFrame,
    start_col: str,
    end_col: str,
    has_window: bool,
) -> pd.DataFrame:
    """Expand [start_ts, end_ts) intervals into exact fractional overlap [0, 1] per clock hour."""
    key_cols = (["window_id"] if has_window else []) + ["feeder_id", "ts_pkt"]
    if len(intervals_df) == 0:
        return pd.DataFrame(columns=key_cols + ["overlap"])

    rows = []
    if has_window:
        it = zip(
            intervals_df["window_id"].values,
            intervals_df["feeder_id"].values,
            intervals_df[start_col],
            intervals_df[end_col],
        )
        for wid, fid, s_ts, e_ts in it:
            cur = s_ts.floor("h")
            while cur < e_ts:
                nxt = cur + pd.Timedelta(hours=1)
                ov = (min(e_ts, nxt) - max(s_ts, cur)).total_seconds() / 3600.0
                if ov > 1e-6:
                    rows.append((wid, fid, cur, ov))
                cur = nxt
    else:
        it = zip(
            intervals_df["feeder_id"].values,
            intervals_df[start_col],
            intervals_df[end_col],
        )
        for fid, s_ts, e_ts in it:
            cur = s_ts.floor("h")
            while cur < e_ts:
                nxt = cur + pd.Timedelta(hours=1)
                ov = (min(e_ts, nxt) - max(s_ts, cur)).total_seconds() / 3600.0
                if ov > 1e-6:
                    rows.append((fid, cur, ov))
                cur = nxt

    if not rows:
        return pd.DataFrame(columns=key_cols + ["overlap"])

    ov_df = pd.DataFrame(rows, columns=key_cols + ["overlap"])
    ov_df = ov_df.groupby(key_cols, as_index=False)["overlap"].sum()
    ov_df["overlap"] = ov_df["overlap"].clip(0.0, 1.0)
    return ov_df


def _detect_flatlines_group(loads: np.ndarray, min_run: int = 3) -> np.ndarray:
    """Return boolean mask of length N where non-zero load is stuck identically for >= min_run consecutive hours."""
    n = len(loads)
    stuck = np.zeros(n, dtype=bool)
    if n < min_run:
        return stuck

    i = 0
    while i < n:
        v = loads[i]
        if np.isnan(v) or v <= 0.01:
            i += 1
            continue
        j = i + 1
        while j < n and (not np.isnan(loads[j])) and loads[j] == v:
            j += 1
        if (j - i) >= min_run:
            stuck[i:j] = True
        i = j
    return stuck


def _compute_consecutive_k_group(
    is_shed_eff: np.ndarray,
    is_outage_eff: np.ndarray,
    is_missing: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute per-hour:
      - consecutive_shed_k: current consecutive shed/outage duration (0 if ON, 1..3 if shed/outage)
      - prev_outage_k: consecutive outage hours immediately BEFORE hour h (capped at 3)
      - is_pickup_hour: True iff hour h is ON (not outage & not missing) and prev_outage_k >= 1
    """
    n = len(is_shed_eff)
    consec_shed_k = np.zeros(n, dtype=np.int8)
    prev_outage_k = np.zeros(n, dtype=np.int8)
    is_pickup = np.zeros(n, dtype=bool)

    k_shed = 0
    k_out = 0
    for i in range(n):
        prev_outage_k[i] = min(k_out, CLPU_MAX_K)
        if is_outage_eff[i]:
            k_out = min(k_out + 1, CLPU_MAX_K)
            if is_shed_eff[i]:
                k_shed = min(k_shed + 1, CLPU_MAX_K)
            else:
                k_shed = 0
            consec_shed_k[i] = k_shed
        else:
            if (not is_missing[i]) and k_out >= 1:
                is_pickup[i] = True
            k_out = 0
            k_shed = 0
            consec_shed_k[i] = 0

    return consec_shed_k, prev_outage_k, is_pickup


def clean_meter_readings(
    meter_df: pd.DataFrame,
    feeders_df: pd.DataFrame,
    shed_df: pd.DataFrame,
    trip_df: pd.DataFrame,
    is_train: bool = True,
    window_target_dates: Optional[Dict[int, pd.Timestamp]] = None,
) -> pd.DataFrame:
    """
    Full deterministic cleaning of meter_readings.csv + reconstruction of hourly
    shedding/trip/CLPU status flags on a complete hourly PKT grid.
    """
    has_window = "window_id" in meter_df.columns
    feeders = clean_feeders(feeders_df)
    valid_feeders = set(feeders["feeder_id"])
    cap_map = feeders.set_index("feeder_id")["capacity_mw"].to_dict()
    comm_map = feeders.set_index("feeder_id")["commissioned_dt"].to_dict()

    df = meter_df.copy()
    df["feeder_id"] = canonicalize_feeder_id(df["feeder_id"])
    df = df[df["feeder_id"].isin(valid_feeders)].copy()

    # 1. UTC -> PKT (+5h), deduplicate, sort
    df["ts_pkt"] = pd.to_datetime(df["ts"], errors="coerce") + pd.Timedelta(hours=5)
    df = df[df["ts_pkt"].notna()].copy()
    df["load"] = pd.to_numeric(df["load"], errors="coerce").astype(float)
    df["voltage_kv"] = pd.to_numeric(df["voltage_kv"], errors="coerce").astype(float)

    key_cols = (["window_id"] if has_window else []) + ["feeder_id", "ts_pkt"]
    df = df.drop_duplicates(subset=key_cols, keep="first").sort_values(key_cols).reset_index(drop=True)

    # 2. Fix kW -> MW unit flips + negative/impossible value guards
    df["cap"] = df["feeder_id"].map(cap_map)
    df["was_kw_flipped"] = False

    if is_train:
        for fid, cutoff_ts in KNOWN_KW_CUTOVERS_PKT.items():
            mask = (df["feeder_id"] == fid) & (df["ts_pkt"] <= cutoff_ts)
            if mask.any():
                df.loc[mask, "load"] = df.loc[mask, "load"] / 1000.0
                df.loc[mask, "was_kw_flipped"] = True

    # Generic unseen-data guard (protects any unseen test folder too!):
    # (a) If a feeder (or window+feeder) segment has median non-zero load > 10 * cap, scale entire segment by 1/1000
    grp_cols_unit = (["window_id"] if has_window else []) + ["feeder_id"]
    nz_med = (
        df[df["load"] > 0]
        .groupby(grp_cols_unit)["load"]
        .median()
        .reset_index()
        .rename(columns={"load": "_seg_med"})
    )
    nz_med["_cap"] = nz_med["feeder_id"].map(cap_map)
    kw_segs = nz_med[nz_med["_seg_med"] > 10.0 * nz_med["_cap"]]
    if len(kw_segs) > 0:
        df = df.merge(kw_segs[grp_cols_unit].assign(_seg_kw=True), on=grp_cols_unit, how="left")
        m_seg = df["_seg_kw"].fillna(False)
        df.loc[m_seg, "load"] = df.loc[m_seg, "load"] / 1000.0
        df.loc[m_seg, "was_kw_flipped"] = True
        df = df.drop(columns=["_seg_kw"])

    # (b) Per-row guard: any individual row > 10 * capacity_mw -> divide by 1000.0
    row_kw_mask = df["load"] > 10.0 * df["cap"]
    if row_kw_mask.any():
        df.loc[row_kw_mask, "load"] = df.loc[row_kw_mask, "load"] / 1000.0
        df.loc[row_kw_mask, "was_kw_flipped"] = True

    # Negative / impossible guards
    df.loc[df["load"] < 0, "load"] = np.nan
    df.loc[(df["voltage_kv"] < 0) | (df["voltage_kv"] > 20.0), "voltage_kv"] = np.nan

    # 3. Reindex onto complete hourly grid per (window_id,) feeder_id
    grid_frames = []
    if has_window:
        for wid, g_win in df.groupby("window_id"):
            if window_target_dates is not None and wid in window_target_dates:
                tdate = pd.Timestamp(window_target_dates[wid])
                g_start = tdate - pd.Timedelta(days=7)
                g_end = tdate - pd.Timedelta(hours=1)
            else:
                g_start = g_win["ts_pkt"].min().floor("D")
                g_end = g_start + pd.Timedelta(days=7) - pd.Timedelta(hours=1)
            full_ts = pd.date_range(g_start, g_end, freq="h")
            for fid in sorted(valid_feeders):
                grid_frames.append(
                    pd.DataFrame({"window_id": wid, "feeder_id": fid, "ts_pkt": full_ts})
                )
    else:
        global_start = df["ts_pkt"].min().floor("D")
        global_end = df["ts_pkt"].max()
        for fid in sorted(valid_feeders):
            comm = comm_map.get(fid, global_start)
            eff_start = max(global_start, comm) if pd.notna(comm) else global_start
            full_ts = pd.date_range(eff_start, global_end, freq="h")
            grid_frames.append(pd.DataFrame({"feeder_id": fid, "ts_pkt": full_ts}))

    grid = pd.concat(grid_frames, ignore_index=True)
    merged = grid.merge(
        df[key_cols + ["load", "voltage_kv", "was_kw_flipped"]],
        on=key_cols,
        how="left",
    )
    merged["is_missing"] = merged["load"].isna()
    merged["was_kw_flipped"] = merged["was_kw_flipped"].fillna(False)

    # 4. Detect & mask flatlined / stuck readings (consecutive identical non-zero load >= 3h)
    merged = merged.sort_values(key_cols).reset_index(drop=True)
    grp_cols = (["window_id"] if has_window else []) + ["feeder_id"]
    is_stuck_arr = np.zeros(len(merged), dtype=bool)
    for _, idx in merged.groupby(grp_cols, sort=False).groups.items():
        idx_arr = np.asarray(idx)
        is_stuck_arr[idx_arr] = _detect_flatlines_group(merged["load"].values[idx_arr], min_run=3)

    merged["is_stuck"] = is_stuck_arr
    merged.loc[merged["is_stuck"], ["load", "voltage_kv"]] = np.nan

    # 5. Merge fractional hourly overlaps from shedding_log and trip_log
    shed_clean = clean_shedding_log(shed_df, valid_feeders=valid_feeders)
    trip_clean = clean_trip_log(trip_df, valid_feeders=valid_feeders)

    shed_ov = _build_hourly_overlap_series(shed_clean, "start_ts", "end_ts", has_window=has_window).rename(
        columns={"overlap": "shed_overlap"}
    )
    trip_ov = _build_hourly_overlap_series(trip_clean, "trip_ts", "restored_ts", has_window=has_window).rename(
        columns={"overlap": "trip_overlap"}
    )

    merged = merged.merge(shed_ov, on=key_cols, how="left")
    merged = merged.merge(trip_ov, on=key_cols, how="left")
    merged["shed_overlap"] = merged["shed_overlap"].fillna(0.0).astype(float)
    merged["trip_overlap"] = merged["trip_overlap"].fillna(0.0).astype(float)

    merged["is_shed"] = merged["shed_overlap"] > 0.0
    merged["is_tripped"] = merged["trip_overlap"] > 0.0
    # Observed zero-load outage (catches ~13% unlogged shedding hours!)
    merged["is_outage_obs"] = (merged["load"] == 0.0) | (merged["voltage_kv"] == 0.0)

    # Effective full-hour outage indicator for CLPU streak tracking
    is_shed_eff = (merged["shed_overlap"] >= 0.99) | (merged["is_outage_obs"] & (~merged["is_tripped"]))
    is_outage_eff = merged["is_outage_obs"] | (merged["shed_overlap"] >= 0.99) | (merged["trip_overlap"] >= 0.99)

    consec_k = np.zeros(len(merged), dtype=np.int8)
    prev_k = np.zeros(len(merged), dtype=np.int8)
    is_pickup = np.zeros(len(merged), dtype=bool)
    for _, idx in merged.groupby(grp_cols, sort=False).groups.items():
        idx_arr = np.asarray(idx)
        ck, pk, pu = _compute_consecutive_k_group(
            is_shed_eff.values[idx_arr],
            is_outage_eff.values[idx_arr],
            (merged["is_missing"].values[idx_arr] | merged["is_stuck"].values[idx_arr]),
        )
        consec_k[idx_arr] = ck
        prev_k[idx_arr] = pk
        is_pickup[idx_arr] = pu

    merged["consecutive_shed_k"] = consec_k
    merged["prev_outage_k"] = prev_k
    merged["is_pickup_hour"] = is_pickup

    # 6. Build de-spiked unconstrained load series (used for history lags & Task B target!)
    # Exclude partial (:30) shed/trip hours, full outages, missing, stuck from clean unconstrained load
    is_clean_on = (
        (~merged["is_missing"])
        & (~merged["is_stuck"])
        & (~merged["is_outage_obs"])
        & (merged["load"] > 0.0)
        & (merged["shed_overlap"] == 0.0)
        & (merged["trip_overlap"] == 0.0)
    )
    clpu_mult = np.where(merged["is_pickup_hour"], 1.0 + CLPU_RATE * merged["prev_outage_k"], 1.0)
    merged["load_despiked"] = np.where(is_clean_on, merged["load"] / clpu_mult, np.nan)

    # For Task B training labels ONLY: also exclude pre-2026-02-01 F12 rows (feeder split regime change)
    if is_train:
        valid_task_b = is_clean_on & ~((merged["feeder_id"] == "F12") & (merged["ts_pkt"] < F12_SPLIT_DATE_PKT))
        merged["is_valid_task_b_target"] = valid_task_b
        merged["demand_mw_clean"] = np.where(valid_task_b, merged["load_despiked"], np.nan)

    return merged


def clean_task_a_labels_train(task_a_df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix critical complaints_24h intra-day leakage in train/task_a_labels.csv.

    In train, complaints_24h at (date d, block b) counts complaints up to the END
    of block b (leaking trip_b!). In test/task_a_rows.csv, complaints_24h is frozen
    at 00:00 of the target day ([d-1 00:00, d 00:00)), matching yesterday's block 3
    (prev_day_c_b3) broadcast identically to blocks 0, 1, 2, 3.
    """
    df = task_a_df.copy()
    df["feeder_id"] = canonicalize_feeder_id(df["feeder_id"])
    df["date_dt"] = pd.to_datetime(df["date"])
    df["date"] = df["date_dt"].dt.strftime("%Y-%m-%d")
    df["block"] = df["block"].astype(int)
    df["trip"] = df["trip"].astype(int)
    df = df.sort_values(["feeder_id", "date_dt", "block"]).reset_index(drop=True)

    # Extract block-3 complaints_24h for each (feeder_id, date) and shift +1 day
    b3 = df[df["block"] == 3][["feeder_id", "date_dt", "complaints_24h"]].copy()
    b3["date_dt"] = b3["date_dt"] + pd.Timedelta(days=1)
    b3 = b3.rename(columns={"complaints_24h": "complaints_24h_clean"})

    df = df.merge(b3, on=["feeder_id", "date_dt"], how="left")
    # Preserve raw column ONLY for auditing, overwrite canonical complaints_24h with leak-free value
    df["complaints_24h_raw_leaky"] = df["complaints_24h"]
    df["complaints_24h"] = df["complaints_24h_clean"]
    df = df.drop(columns=["complaints_24h_clean"])
    return df


def load_and_clean_train(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """Load and clean all training tables from data_dir."""
    data_dir = Path(data_dir)
    feeders = clean_feeders(pd.read_csv(data_dir / "feeders.csv"))
    calendar = clean_calendar(pd.read_csv(data_dir / "calendar.csv"))
    valid_f = set(feeders["feeder_id"])

    weather = clean_weather(pd.read_csv(data_dir / "train" / "weather.csv"))
    shed = clean_shedding_log(pd.read_csv(data_dir / "train" / "shedding_log.csv"), valid_feeders=valid_f)
    trip = clean_trip_log(pd.read_csv(data_dir / "train" / "trip_log.csv"), valid_feeders=valid_f)
    meter = clean_meter_readings(
        pd.read_csv(data_dir / "train" / "meter_readings.csv"),
        feeders_df=feeders,
        shed_df=shed,
        trip_df=trip,
        is_train=True,
    )
    task_a = clean_task_a_labels_train(pd.read_csv(data_dir / "train" / "task_a_labels.csv"))

    return {
        "feeders": feeders,
        "calendar": calendar,
        "weather": weather,
        "shed": shed,
        "trip": trip,
        "meter": meter,
        "task_a": task_a,
    }


def resolve_test_input_dir(input_dir: Path | str) -> Path:
    """Auto-locate the directory containing task_a_rows.csv (even if nested 1-2 levels deep)."""
    root = Path(input_dir)
    if (root / "task_a_rows.csv").exists():
        return root
    if root.exists() and root.is_dir():
        for depth_glob in ("*/task_a_rows.csv", "*/*/task_a_rows.csv"):
            matches = sorted(root.glob(depth_glob))
            if matches:
                return matches[0].parent
    return root


def _resolve_static_csv(filename: str, input_dir: Path, root_data_dir: Optional[Path] = None) -> Path:
    """Locate static reference tables (feeders.csv / calendar.csv) across standalone or zip deployments."""
    project_dir = Path(__file__).resolve().parent.parent
    candidates = [input_dir / filename]
    if root_data_dir is not None:
        candidates.append(Path(root_data_dir) / filename)
    candidates.extend([
        input_dir.parent / filename,
        project_dir / "data" / filename,
        project_dir / "models" / f"ref_{filename}",
    ])

    seen = set()
    searched = []
    for p_raw in candidates:
        p = p_raw.resolve()
        if str(p) in seen:
            continue
        seen.add(str(p))
        searched.append(str(p))
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not locate required reference file '{filename}'. Searched: {searched}")


def load_and_clean_test_folder(input_dir: Path, root_data_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """
    Load and clean ANY test folder matching data/test layout.
    Auto-locates nested task_a_rows.csv directories and resolves feeders.csv / calendar.csv
    from input_dir, root_data_dir, input_dir.parent, project data/, or bundled models/ref_*.csv.
    """
    input_dir = resolve_test_input_dir(input_dir)
    feeders_path = _resolve_static_csv("feeders.csv", input_dir, root_data_dir)
    calendar_path = _resolve_static_csv("calendar.csv", input_dir, root_data_dir)

    feeders = clean_feeders(pd.read_csv(feeders_path))
    calendar = clean_calendar(pd.read_csv(calendar_path))
    valid_f = set(feeders["feeder_id"])

    task_a_rows = pd.read_csv(input_dir / "task_a_rows.csv")
    task_a_rows["feeder_id"] = canonicalize_feeder_id(task_a_rows["feeder_id"])
    task_a_rows["date_dt"] = pd.to_datetime(task_a_rows["date"])
    task_a_rows["date"] = task_a_rows["date_dt"].dt.strftime("%Y-%m-%d")

    task_b_rows = pd.read_csv(input_dir / "task_b_rows.csv")
    task_b_rows["feeder_id"] = canonicalize_feeder_id(task_b_rows["feeder_id"])
    task_b_rows["date_dt"] = pd.to_datetime(task_b_rows["date"])
    task_b_rows["date"] = task_b_rows["date_dt"].dt.strftime("%Y-%m-%d")

    station_supply = pd.read_csv(input_dir / "station_supply.csv")
    station_supply["grid_station"] = station_supply["grid_station"].astype(str).str.strip().str.upper()

    window_target_dates = (
        task_b_rows.groupby("window_id")["date_dt"].first().to_dict()
    )

    weather = clean_weather(pd.read_csv(input_dir / "weather.csv"))
    shed = clean_shedding_log(pd.read_csv(input_dir / "shedding_log.csv"), valid_feeders=valid_f)
    trip = clean_trip_log(pd.read_csv(input_dir / "trip_log.csv"), valid_feeders=valid_f)
    meter = clean_meter_readings(
        pd.read_csv(input_dir / "meter_readings.csv"),
        feeders_df=feeders,
        shed_df=shed,
        trip_df=trip,
        is_train=False,
        window_target_dates=window_target_dates,
    )

    return {
        "feeders": feeders,
        "calendar": calendar,
        "weather": weather,
        "shed": shed,
        "trip": trip,
        "meter": meter,
        "task_a_rows": task_a_rows,
        "task_b_rows": task_b_rows,
        "station_supply": station_supply,
    }
