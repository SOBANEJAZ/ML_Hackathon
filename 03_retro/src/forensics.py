"""
Technoverse 5.0 "FEEDER-24" — Comprehensive Forensic Data Inspection Script.

Inspects every CSV in projects/technoverse_5/data/ (root, train/, test/) and
prints a structured diagnostic report covering:
  1. Schema & Submission Formats (including all 15 test windows)
  2. Timezone & Alignment Check (UTC vs PKT=UTC+5, shedding/trip/block alignment)
  3. complaints_24h Leakage Check (train vs test, per-block variation & correlations)
  4. Dirty Data & Anomaly Hunt (unit flips, regime shifts, voltage, flatlines,
     dropped links, duplicates, hand-typed log errors, rearranged/commissioned
     feeders, cold-load pick-up verification)
"""

from __future__ import annotations

import os
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)
pd.set_option("display.max_rows", 100)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def header(title: str, level: int = 1) -> None:
    if level == 1:
        print("\n" + "=" * 100)
        print(f"## {title}")
        print("=" * 100)
    elif level == 2:
        print(f"\n### {title}")
        print("-" * 80)
    else:
        print(f"\n#### {title}")


def normalize_feeder_id(val) -> str:
    """Attempt canonical normalization of a feeder ID string to F##."""
    if pd.isna(val):
        return "MISSING"
    s = str(val).strip().upper()
    s = s.replace("O", "0")  # common O/0 typo
    m = re.search(r"(\d+)", s)
    if m:
        return f"F{int(m.group(1)):02d}"
    return s


def parse_shedding_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse shedding_log date, start_time, end_time robustly while flagging anomalies."""
    out = df.copy()
    raw_dates = out["date"].astype(str).str.strip()

    # Check date format patterns
    patterns = {
        "DD/MM/YYYY": raw_dates.str.match(r"^\d{2}/\d{2}/\d{4}$"),
        "YYYY-MM-DD": raw_dates.str.match(r"^\d{4}-\d{2}-\d{2}$"),
        "D/M/YYYY_or_other_slash": raw_dates.str.match(r"^\d{1,2}/\d{1,2}/\d{4}$")
        & ~raw_dates.str.match(r"^\d{2}/\d{2}/\d{4}$"),
    }
    out["_date_fmt"] = "OTHER"
    for name, mask in patterns.items():
        out.loc[mask, "_date_fmt"] = name

    # Parse DD/MM/YYYY first, then fallback to ISO YYYY-MM-DD, then generic
    parsed = pd.to_datetime(raw_dates, format="%d/%m/%Y", errors="coerce")
    mask_na = parsed.isna()
    if mask_na.any():
        parsed2 = pd.to_datetime(raw_dates[mask_na], format="%Y-%m-%d", errors="coerce")
        parsed.loc[mask_na] = parsed2
    mask_na = parsed.isna()
    if mask_na.any():
        parsed3 = pd.to_datetime(raw_dates[mask_na], dayfirst=True, errors="coerce")
        parsed.loc[mask_na] = parsed3

    out["parsed_date"] = parsed

    def parse_hhmm(series: pd.Series) -> pd.Series:
        # Returns timedeltas in hours (float) or NaN
        s = series.astype(str).str.strip()
        res = pd.Series(np.nan, index=series.index, dtype=float)
        m = s.str.extract(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
        valid = m[0].notna() & m[1].notna()
        hrs = pd.to_numeric(m.loc[valid, 0], errors="coerce")
        mins = pd.to_numeric(m.loc[valid, 1], errors="coerce")
        secs = pd.to_numeric(m.loc[valid, 2], errors="coerce").fillna(0)
        res.loc[valid] = hrs + mins / 60.0 + secs / 3600.0
        return res

    out["start_hr"] = parse_hhmm(out["start_time"])
    out["end_hr"] = parse_hhmm(out["end_time"])
    out["duration_hr"] = out["end_hr"] - out["start_hr"]
    out["start_ts"] = out["parsed_date"] + pd.to_timedelta(out["start_hr"], unit="h")
    out["end_ts"] = out["parsed_date"] + pd.to_timedelta(out["end_hr"], unit="h")
    return out


# ==============================================================================
# SECTION 1: SCHEMA & SUBMISSION FORMATS
# ==============================================================================
def section_1_schemas(dfs: Dict[str, pd.DataFrame]) -> None:
    header("1. SCHEMA & SUBMISSION FORMATS", 1)

    header("1.1 Inventory of Every CSV File in data/", 2)
    summary_rows = []
    for rel, df in dfs.items():
        fsize = (DATA_DIR / rel).stat().st_size
        null_total = int(df.isna().sum().sum())
        summary_rows.append(
            {
                "file": rel,
                "rows": len(df),
                "cols": df.shape[1],
                "size_kb": round(fsize / 1024, 1),
                "total_nulls": null_total,
                "columns": ", ".join(df.columns),
            }
        )
    print(pd.DataFrame(summary_rows).to_string(index=False))

    for rel, df in dfs.items():
        header(f"File: {rel}  (shape={df.shape})", 3)
        schema_df = pd.DataFrame(
            {
                "column": df.columns,
                "dtype": [str(df[c].dtype) for c in df.columns],
                "non_null": [int(df[c].notna().sum()) for c in df.columns],
                "nulls": [int(df[c].isna().sum()) for c in df.columns],
                "null_pct": [round(100.0 * df[c].isna().mean(), 3) for c in df.columns],
                "nunique": [int(df[c].nunique(dropna=True)) for c in df.columns],
            }
        )
        print(schema_df.to_string(index=False))
        print("First 3 rows:")
        print(df.head(3).to_string(index=False))

    header("1.2 Submission Files & Test Task Alignment", 2)
    ta = dfs["test/task_a_rows.csv"]
    tb = dfs["test/task_b_rows.csv"]
    ss = dfs["test/station_supply.csv"]
    sa = dfs["test/sample_submission_a.csv"]
    sb = dfs["test/sample_submission_b.csv"]
    sc = dfs["test/sample_submission_c.csv"]

    print(f"task_a_rows rows: {len(ta)} | sample_submission_a rows: {len(sa)} | row_id exact match: {(ta['row_id'].values == sa['row_id'].values).all()}")
    print(f"task_b_rows rows: {len(tb)} | sample_submission_b rows: {len(sb)} | row_id exact match: {(tb['row_id'].values == sb['row_id'].values).all()}")
    print(f"task_b_rows rows: {len(tb)} | sample_submission_c rows: {len(sc)} | row_id exact match: {(tb['row_id'].values == sc['row_id'].values).all()}")
    print(f"station_supply rows: {len(ss)} | unique windows: {ss['window_id'].nunique()} | stations: {sorted(ss['grid_station'].unique())} | hours: {sorted(ss['hour'].unique())}")
    print(f"task_a_rows blocks: {sorted(ta['block'].unique())} | unique feeders: {ta['feeder_id'].nunique()} | unique windows: {ta['window_id'].nunique()}")
    print(f"task_b_rows hours: {sorted(tb['hour'].unique())} | unique feeders: {tb['feeder_id'].nunique()} | unique windows: {tb['window_id'].nunique()}")

    # Check if 15 windows * 40 feeders * 4 blocks = 2400, 15 * 40 * 24 = 14400, 15 * 5 * 24 = 1800
    print(f"Expected 15*40*4 = {15*40*4} vs actual task_a_rows = {len(ta)}")
    print(f"Expected 15*40*24 = {15*40*24} vs actual task_b_rows = {len(tb)}")
    print(f"Expected 15*5*24 = {15*5*24} vs actual station_supply = {len(ss)}")

    header("1.3 All 15 Test Windows Verification (7 Days History + 1 Target Day)", 2)
    tm = dfs["test/meter_readings.csv"].copy()
    tm["ts_utc"] = pd.to_datetime(tm["ts"])
    tm["ts_pkt"] = tm["ts_utc"] + pd.Timedelta(hours=5)

    tw = dfs["test/weather.csv"].copy()
    tw["ts_local_dt"] = pd.to_datetime(tw["ts_local"])

    tshed = parse_shedding_dates(dfs["test/shedding_log.csv"])
    ttrip = dfs["test/trip_log.csv"].copy()
    ttrip["trip_dt"] = pd.to_datetime(ttrip["trip_time"], errors="coerce")

    cal = dfs["calendar.csv"].copy()
    cal["date_str"] = cal["date"].astype(str)
    cal_map = cal.set_index("date_str")[["is_holiday", "ramadan"]].to_dict("index")

    win_rows = []
    for wid in sorted(ta["window_id"].unique()):
        ta_w = ta[ta["window_id"] == wid]
        tb_w = tb[tb["window_id"] == wid]
        ss_w = ss[ss["window_id"] == wid]
        tm_w = tm[tm["window_id"] == wid]
        tw_w = tw[tw["window_id"] == wid]
        ts_w = tshed[tshed["window_id"] == wid]
        tt_w = ttrip[ttrip["window_id"] == wid]

        target_dates_a = sorted(ta_w["date"].unique())
        target_dates_b = sorted(tb_w["date"].unique())
        target_dates_s = sorted(ss_w["date"].unique())
        tdate = target_dates_a[0] if len(target_dates_a) == 1 else str(target_dates_a)
        tdate_dt = pd.to_datetime(target_dates_a[0])

        m_min_pkt = tm_w["ts_pkt"].min()
        m_max_pkt = tm_w["ts_pkt"].max()
        m_days = (m_max_pkt - m_min_pkt).total_seconds() / 86400.0 + 1 / 24.0
        gap_to_target_hr = (tdate_dt - m_max_pkt).total_seconds() / 3600.0

        tw_obs = tw_w[tw_w["source"] == "observed"]
        tw_fc = tw_w[tw_w["source"] != "observed"]
        w_sources = tw_w["source"].value_counts().to_dict()

        cal_info = cal_map.get(str(target_dates_a[0]), {})
        win_rows.append(
            {
                "wid": wid,
                "target_date": tdate,
                "same_tdate_ab_s": (target_dates_a == target_dates_b == target_dates_s),
                "n_feed_a": ta_w["feeder_id"].nunique(),
                "n_feed_m": tm_w["feeder_id"].nunique(),
                "meter_pkt_min": str(m_min_pkt)[:16],
                "meter_pkt_max": str(m_max_pkt)[:16],
                "meter_span_d": round(m_days, 2),
                "gap_hr": round(gap_to_target_hr, 1),
                "w_obs_n": len(tw_obs),
                "w_fc_n": len(tw_fc),
                "w_fc_dates": ",".join(sorted(tw_fc["ts_local_dt"].dt.strftime("%Y-%m-%d").unique())),
                "shed_rows": len(ts_w),
                "trip_rows": len(tt_w),
                "hol": cal_info.get("is_holiday", -1),
                "ram": cal_info.get("ramadan", -1),
            }
        )
    print(pd.DataFrame(win_rows).to_string(index=False))

    # Also check weather source values in train vs test
    print("\nWeather 'source' value counts:")
    print("  Train:", dfs["train/weather.csv"]["source"].value_counts(dropna=False).to_dict())
    print("  Test :", dfs["test/weather.csv"]["source"].value_counts(dropna=False).to_dict())

    # Check calendar coverage vs train & test dates
    print(f"\nCalendar range: {cal['date'].min()} to {cal['date'].max()} ({len(cal)} days)")
    tr_m = dfs["train/meter_readings.csv"]
    tr_ts_utc = pd.to_datetime(tr_m["ts"])
    tr_ts_pkt = tr_ts_utc + pd.Timedelta(hours=5)
    print(f"Train meter_readings UTC range: {tr_ts_utc.min()} to {tr_ts_utc.max()}")
    print(f"Train meter_readings PKT range: {tr_ts_pkt.min()} to {tr_ts_pkt.max()}")
    tr_w = dfs["train/weather.csv"]
    print(f"Train weather ts_local range  : {tr_w['ts_local'].min()} to {tr_w['ts_local'].max()}")
    tr_la = dfs["train/task_a_labels.csv"]
    print(f"Train task_a_labels date range: {tr_la['date'].min()} to {tr_la['date'].max()} ({tr_la['date'].nunique()} days)")
    tr_s = parse_shedding_dates(dfs["train/shedding_log.csv"])
    print(f"Train shedding_log parsed date: {tr_s['parsed_date'].min()} to {tr_s['parsed_date'].max()}")
    tr_t = dfs["train/trip_log.csv"]
    print(f"Train trip_log trip_time range: {pd.to_datetime(tr_t['trip_time'], errors='coerce').min()} to {pd.to_datetime(tr_t['trip_time'], errors='coerce').max()}")


# ==============================================================================
# SECTION 2: TIMEZONE & ALIGNMENT CHECK
# ==============================================================================
def section_2_timezone(dfs: Dict[str, pd.DataFrame]) -> None:
    header("2. TIMEZONE & ALIGNMENT CHECK (UTC vs PKT = UTC+5)", 1)

    feeders = dfs["feeders.csv"]
    tr_m = dfs["train/meter_readings.csv"].copy()
    tr_m["ts_utc"] = pd.to_datetime(tr_m["ts"])
    tr_m["ts_pkt"] = tr_m["ts_utc"] + pd.Timedelta(hours=5)

    # Deduplicate (feeder_id, ts_utc) for clean alignment tests, and filter extreme unit-flip outliers
    tr_m_clean = tr_m.merge(feeders[["feeder_id", "category", "capacity_mw"]], on="feeder_id", how="left")
    tr_m_valid = tr_m_clean[(tr_m_clean["load"] > 0.05) & (tr_m_clean["load"] <= 2.0 * tr_m_clean["capacity_mw"])]

    header("2.1 Diurnal Load Profile (Median Load by Hour: Raw UTC vs Shifted +5h PKT)", 2)
    tr_m_valid = tr_m_valid.copy()
    tr_m_valid["hr_utc"] = tr_m_valid["ts_utc"].dt.hour
    tr_m_valid["hr_pkt"] = tr_m_valid["ts_pkt"].dt.hour

    prof_utc = tr_m_valid.groupby("hr_utc")["load"].median()
    prof_pkt = tr_m_valid.groupby("hr_pkt")["load"].median()

    # Weather temperature diurnal curve for comparison
    tr_w = dfs["train/weather.csv"].copy()
    tr_w["dt"] = pd.to_datetime(tr_w["ts_local"])
    tr_w["hr"] = tr_w["dt"].dt.hour
    temp_prof = tr_w.groupby("hr")["temp_c"].mean()

    cat_pkt = tr_m_valid.pivot_table(index="hr_pkt", columns="category", values="load", aggfunc="median")

    diurnal = pd.DataFrame(
        {
            "hour": range(24),
            "median_load_UTC": [round(prof_utc.get(h, np.nan), 3) for h in range(24)],
            "median_load_PKT(+5h)": [round(prof_pkt.get(h, np.nan), 3) for h in range(24)],
            "weather_mean_tempC": [round(temp_prof.get(h, np.nan), 2) for h in range(24)],
            "res_PKT": [round(cat_pkt.loc[h, "residential"], 3) for h in range(24)],
            "com_PKT": [round(cat_pkt.loc[h, "commercial"], 3) for h in range(24)],
            "ind_PKT": [round(cat_pkt.loc[h, "industrial"], 3) for h in range(24)],
            "mix_PKT": [round(cat_pkt.loc[h, "mixed"], 3) for h in range(24)],
        }
    )
    print(diurnal.to_string(index=False))
    print(f"Peak hour under raw UTC : {int(prof_utc.idxmax()):02d}:00 (trough: {int(prof_utc.idxmin()):02d}:00)")
    print(f"Peak hour under PKT(+5h): {int(prof_pkt.idxmax()):02d}:00 (trough: {int(prof_pkt.idxmin()):02d}:00)")
    print(f"Weather temp_c peak hour: {int(temp_prof.idxmax()):02d}:00 (trough: {int(temp_prof.idxmin()):02d}:00)")

    header("2.2 Zero-Load Alignment vs shedding_log & trip_log Across Candidate Hour Shifts", 2)
    # Build set of (feeder_id, hour_ts) that are strictly inside shedding intervals (full hour)
    tr_s = parse_shedding_dates(dfs["train/shedding_log.csv"])
    tr_s["fid_clean"] = tr_s["feeder_id"].map(normalize_feeder_id)
    valid_shed = tr_s[
        tr_s["parsed_date"].notna()
        & tr_s["start_hr"].notna()
        & tr_s["end_hr"].notna()
        & (tr_s["duration_hr"] > 0)
        & (tr_s["duration_hr"] <= 12)
        & (tr_s["start_hr"] % 1 == 0)
        & (tr_s["end_hr"] % 1 == 0)
    ]

    # Sample first 3000 valid shedding events for fast exact shift scan
    shed_pairs = set()
    for row in valid_shed.head(4000).itertuples():
        h_start = int(row.start_hr)
        h_end = int(row.end_hr)
        for h in range(h_start, h_end):
            shed_pairs.add((row.fid_clean, row.parsed_date + pd.Timedelta(hours=h)))
    shed_df = pd.DataFrame(list(shed_pairs), columns=["feeder_id", "ts_event"])

    # Also build trip hours (strictly interior full hours or start hour)
    tr_t = dfs["train/trip_log.csv"].copy()
    tr_t["fid_clean"] = tr_t["feeder_id"].map(normalize_feeder_id)
    tr_t["t0"] = pd.to_datetime(tr_t["trip_time"], errors="coerce")
    tr_t["t1"] = pd.to_datetime(tr_t["restored_time"], errors="coerce")
    valid_trip = tr_t[tr_t["t0"].notna() & tr_t["t1"].notna() & (tr_t["t1"] > tr_t["t0"]) & ((tr_t["t1"] - tr_t["t0"]).dt.total_seconds() <= 24 * 3600)]
    trip_pairs = set()
    for row in valid_trip.itertuples():
        # Include every hour mark strictly inside [t0, t1)
        cur = row.t0.ceil("h")
        while cur < row.t1:
            trip_pairs.add((row.fid_clean, cur))
            cur += pd.Timedelta(hours=1)
    trip_df = pd.DataFrame(list(trip_pairs), columns=["feeder_id", "ts_event"])

    # Deduplicate meter readings for lookup
    m_dedup = tr_m.drop_duplicates(subset=["feeder_id", "ts_utc"])[["feeder_id", "ts_utc", "load"]].copy()

    shift_results = []
    for shift in range(-2, 9):
        m_dedup["ts_shifted"] = m_dedup["ts_utc"] + pd.Timedelta(hours=shift)

        ms = shed_df.merge(m_dedup, left_on=["feeder_id", "ts_event"], right_on=["feeder_id", "ts_shifted"], how="inner")
        mt = trip_df.merge(m_dedup, left_on=["feeder_id", "ts_event"], right_on=["feeder_id", "ts_shifted"], how="inner")

        shed_zero_pct = 100.0 * (ms["load"] <= 0.05).mean() if len(ms) else np.nan
        shed_med = ms["load"].median() if len(ms) else np.nan
        trip_zero_pct = 100.0 * (mt["load"] <= 0.05).mean() if len(mt) else np.nan
        trip_med = mt["load"].median() if len(mt) else np.nan

        shift_results.append(
            {
                "shift_hrs": f"{shift:+d}h",
                "shed_matched": len(ms),
                "shed_load<=0.05_%": round(shed_zero_pct, 2),
                "shed_median_load": round(shed_med, 3),
                "trip_matched": len(mt),
                "trip_load<=0.05_%": round(trip_zero_pct, 2),
                "trip_median_load": round(trip_med, 3),
            }
        )
    print(pd.DataFrame(shift_results).to_string(index=False))

    # Also check half-hour (:30) shedding alignment!
    header("2.3 Half-Hour (:30) Shedding Alignment Check (at +5h PKT)", 2)
    half_shed = tr_s[
        tr_s["parsed_date"].notna()
        & (tr_s["duration_hr"] > 0)
        & (tr_s["duration_hr"] <= 6)
        & ((tr_s["start_hr"] % 1 != 0) | (tr_s["end_hr"] % 1 != 0))
    ]
    print(f"Total train shedding rows with non-integer start/end hour (:30 etc.): {len(half_shed)} / {len(tr_s)} ({100*len(half_shed)/len(tr_s):.2f}%)")
    if len(half_shed) > 0:
        print("Sample non-integer shedding times:")
        print(half_shed[["feeder_id", "date", "start_time", "end_time", "duration_hr", "type"]].head(5).to_string(index=False))
        # Inspect load at floor(start), floor(start)+1, floor(end) relative to normal
        m_pkt = m_dedup.copy()
        m_pkt["ts_pkt"] = m_pkt["ts_utc"] + pd.Timedelta(hours=5)
        m_lookup = m_pkt.set_index(["feeder_id", "ts_pkt"])["load"]
        ratios = {k: [] for k in [-1, 0, 1, 2]}
        for row in half_shed.head(500).itertuples():
            base_h = int(np.floor(row.start_hr))
            t_prev = row.parsed_date + pd.Timedelta(hours=base_h - 1)
            v_prev = m_lookup.get((row.fid_clean, t_prev), np.nan)
            if pd.isna(v_prev) or v_prev <= 0.5 or v_prev > 20:
                continue
            for off in [-1, 0, 1, 2]:
                t_cur = row.parsed_date + pd.Timedelta(hours=base_h + off)
                v_cur = m_lookup.get((row.fid_clean, t_cur), np.nan)
                if pd.notna(v_cur) and v_cur < 20:
                    ratios[off].append(v_cur / v_prev)
        print("For 1h :30-start shedding (e.g. 13:30-14:30), median load / load(h-1) at hour offsets from floor(start_hr):")
        for off, vals in ratios.items():
            if vals:
                print(f"  offset {off:+d}h (n={len(vals)}): median ratio = {np.median(vals):.3f}, frac<=0.05 = {np.mean(np.array(vals)<=0.05)*100:.1f}%, frac~0.5 = {np.mean((np.array(vals)>0.2)&(np.array(vals)<0.8))*100:.1f}%")

    # Also verify test meter_readings alignment with test shedding_log at +5h!
    header("2.4 Test Set Timezone Alignment Check (+5h PKT vs Test shedding_log)", 2)
    te_m = dfs["test/meter_readings.csv"].copy()
    te_m["ts_utc"] = pd.to_datetime(te_m["ts"])
    te_s = parse_shedding_dates(dfs["test/shedding_log.csv"])
    te_s["fid_clean"] = te_s["feeder_id"].map(normalize_feeder_id)
    valid_te_s = te_s[
        te_s["parsed_date"].notna()
        & (te_s["duration_hr"] > 0)
        & (te_s["duration_hr"] <= 12)
        & (te_s["start_hr"] % 1 == 0)
        & (te_s["end_hr"] % 1 == 0)
    ]
    te_shed_pairs = []
    for row in valid_te_s.head(3000).itertuples():
        for h in range(int(row.start_hr), int(row.end_hr)):
            te_shed_pairs.append((row.window_id, row.fid_clean, row.parsed_date + pd.Timedelta(hours=h)))
    te_shed_df = pd.DataFrame(te_shed_pairs, columns=["window_id", "feeder_id", "ts_event"]).drop_duplicates()
    te_m_dedup = te_m.drop_duplicates(subset=["window_id", "feeder_id", "ts_utc"])[["window_id", "feeder_id", "ts_utc", "load"]].copy()
    for shift in [0, 5]:
        te_m_dedup["ts_sh"] = te_m_dedup["ts_utc"] + pd.Timedelta(hours=shift)
        mt = te_shed_df.merge(te_m_dedup, left_on=["window_id", "feeder_id", "ts_event"], right_on=["window_id", "feeder_id", "ts_sh"], how="inner")
        print(f"  Test shift {shift:+d}h: matched={len(mt)}, load<=0.05={100*(mt['load']<=0.05).mean():.2f}%, median_load={mt['load'].median():.3f}")

    # Check task_a_labels block vs trip_log alignment
    header("2.5 Task A Block (0/1/2/3) vs trip_log Alignment", 2)
    la = dfs["train/task_a_labels.csv"].copy()
    tr_t = dfs["train/trip_log.csv"].copy()
    tr_t["fid_clean"] = tr_t["feeder_id"].map(normalize_feeder_id)
    tr_t["t0"] = pd.to_datetime(tr_t["trip_time"], errors="coerce")
    tr_t["date"] = tr_t["t0"].dt.strftime("%Y-%m-%d")
    tr_t["block"] = (tr_t["t0"].dt.hour // 6).astype("Int64")

    # Deduplicate (fid_clean, date, block) from trip_log
    trip_blocks = tr_t[tr_t["t0"].notna()][["fid_clean", "date", "block"]].drop_duplicates().assign(in_trip_log=1)
    merged_blk = la.merge(trip_blocks, left_on=["feeder_id", "date", "block"], right_on=["fid_clean", "date", "block"], how="left")
    merged_blk["in_trip_log"] = merged_blk["in_trip_log"].fillna(0).astype(int)
    ct = pd.crosstab(merged_blk["trip"], merged_blk["in_trip_log"], margins=True)
    print("Cross-tab of task_a_labels['trip'] (rows) vs trip_log start-time block (cols):")
    print(ct)

    # Check if trips spanning block boundaries set trip=1 in subsequent block too
    tr_t["t1"] = pd.to_datetime(tr_t["restored_time"], errors="coerce")
    span_blocks = set()
    for row in tr_t[tr_t["t0"].notna()].itertuples():
        b0 = row.t0.hour // 6
        span_blocks.add((row.fid_clean, row.t0.strftime("%Y-%m-%d"), b0))
        if pd.notna(row.t1) and row.t1 > row.t0 and (row.t1 - row.t0).total_seconds() <= 24 * 3600:
            cur = row.t0
            while cur < row.t1:
                span_blocks.add((row.fid_clean, cur.strftime("%Y-%m-%d"), cur.hour // 6))
                cur += pd.Timedelta(hours=1)
    span_df = pd.DataFrame(list(span_blocks), columns=["fid_clean", "date", "block"]).assign(in_span=1)
    merged_span = la.merge(span_df, left_on=["feeder_id", "date", "block"], right_on=["fid_clean", "date", "block"], how="left")
    merged_span["in_span"] = merged_span["in_span"].fillna(0).astype(int)
    print("\nCross-tab of task_a_labels['trip'] (rows) vs trip_log ANY-overlap block (cols):")
    print(pd.crosstab(merged_span["trip"], merged_span["in_span"], margins=True))


# ==============================================================================
# SECTION 3: COMPLAINTS_24H LEAKAGE CHECK (CRITICAL)
# ==============================================================================
def section_3_complaints_leakage(dfs: Dict[str, pd.DataFrame]) -> None:
    header("3. COMPLAINTS_24H LEAKAGE CHECK (CRITICAL)", 1)

    la = dfs["train/task_a_labels.csv"].copy()
    ta = dfs["test/task_a_rows.csv"].copy()

    header("3.1 Within-Day / Within-Window Variation of complaints_24h Across Blocks 0, 1, 2, 3", 2)
    tr_grp = la.groupby(["feeder_id", "date"])["complaints_24h"].nunique(dropna=False)
    te_grp = ta.groupby(["window_id", "feeder_id"])["complaints_24h"].nunique(dropna=False)

    print("TRAIN (feeder_id, date) unique values of complaints_24h across blocks 0..3:")
    print(tr_grp.value_counts().sort_index().to_string())
    print(f"  -> Fraction of (feeder, date) where complaints_24h VARIES across blocks: {100*(tr_grp > 1).mean():.2f}%")

    print("\nTEST (window_id, feeder_id) unique values of complaints_24h across blocks 0..3:")
    print(te_grp.value_counts().sort_index().to_string())
    print(f"  -> Fraction of (window, feeder) where complaints_24h VARIES across blocks: {100*(te_grp > 1).mean():.2f}%")

    # Print concrete examples from train where trip happens in block 0, 1, 2, 3
    header("3.2 Concrete Examples of complaints_24h Trajectory Across Blocks 0..3 (Train vs Test)", 2)
    piv_c = la.pivot(index=["feeder_id", "date"], columns="block", values="complaints_24h")
    piv_t = la.pivot(index=["feeder_id", "date"], columns="block", values="trip")
    piv = pd.concat({"c": piv_c, "trip": piv_t}, axis=1)
    piv.columns = [f"{a}_b{b}" for a, b in piv.columns]

    print("Train sample where trip occurs in block 0:")
    print(piv[piv["trip_b0"] == 1].head(8).to_string())
    print("\nTrain sample where trip occurs in block 1 (not b0):")
    print(piv[(piv["trip_b0"] == 0) & (piv["trip_b1"] == 1)].head(8).to_string())
    print("\nTrain sample where trip occurs in block 2 (not b0/b1):")
    print(piv[(piv["trip_b0"] == 0) & (piv["trip_b1"] == 0) & (piv["trip_b2"] == 1)].head(8).to_string())
    print("\nTrain sample where trip occurs in block 3 only:")
    print(piv[(piv["trip_b0"] == 0) & (piv["trip_b1"] == 0) & (piv["trip_b2"] == 0) & (piv["trip_b3"] == 1)].head(8).to_string())
    print("\nTrain sample with NO trips all day:")
    print(piv[(piv["trip_b0"] == 0) & (piv["trip_b1"] == 0) & (piv["trip_b2"] == 0) & (piv["trip_b3"] == 0)].head(8).to_string())

    te_piv = ta.pivot(index=["window_id", "feeder_id", "date"], columns="block", values="complaints_24h")
    te_piv.columns = [f"c_b{b}" for b in te_piv.columns]
    print("\nTest sample across blocks 0..3 (first 10 rows):")
    print(te_piv.head(10).to_string())

    header("3.3 Summary Statistics: Train (Overall & Per Block) vs Test (Overall & Per Block)", 2)
    stat_rows = []
    for label, sub in [("TRAIN_ALL", la)] + [(f"TRAIN_b{b}", la[la["block"] == b]) for b in range(4)] + [("TEST_ALL", ta)] + [(f"TEST_b{b}", ta[ta["block"] == b]) for b in range(4)]:
        s = sub["complaints_24h"]
        stat_rows.append(
            {
                "split": label,
                "n": len(s),
                "nulls": int(s.isna().sum()),
                "min": s.min(),
                "p25": s.quantile(0.25),
                "median": s.median(),
                "mean": round(s.mean(), 3),
                "std": round(s.std(), 3),
                "p75": s.quantile(0.75),
                "p95": s.quantile(0.95),
                "max": s.max(),
                "zero_%": round(100.0 * (s == 0).mean(), 2),
            }
        )
    print(pd.DataFrame(stat_rows).to_string(index=False))

    header("3.4 Correlation & Predictive Signal of complaints_24h vs trip in Train", 2)
    from sklearn.metrics import roc_auc_score

    corr_rows = []
    for label, sub in [("ALL", la)] + [(f"block_{b}", la[la["block"] == b]) for b in range(4)]:
        pear = sub["complaints_24h"].corr(sub["trip"], method="pearson")
        spear = sub["complaints_24h"].corr(sub["trip"], method="spearman")
        auc = roc_auc_score(sub["trip"], sub["complaints_24h"])
        mean_no_trip = sub.loc[sub["trip"] == 0, "complaints_24h"].mean()
        mean_trip = sub.loc[sub["trip"] == 1, "complaints_24h"].mean()
        trip_rate = sub["trip"].mean()
        corr_rows.append(
            {
                "subset": label,
                "n": len(sub),
                "trip_rate_%": round(100 * trip_rate, 3),
                "pearson_r": round(pear, 4),
                "spearman_r": round(spear, 4),
                "univariate_AUC": round(auc, 4),
                "mean_c|trip=0": round(mean_no_trip, 3),
                "mean_c|trip=1": round(mean_trip, 3),
            }
        )
    print(pd.DataFrame(corr_rows).to_string(index=False))

    # Cross-block correlation matrix: complaints_24h(block i) vs trip(block j) AND block 0 complaints vs all trips!
    header("3.5 Cross-Block Leakage Matrix: corr(complaints_24h[b_i], trip[b_j]) & Block-0-Broadcast Test", 2)
    mat = pd.DataFrame(index=[f"c_b{i}" for i in range(4)], columns=[f"trip_b{j}" for j in range(4)], dtype=float)
    for i in range(4):
        for j in range(4):
            mat.loc[f"c_b{i}", f"trip_b{j}"] = round(piv[f"c_b{i}"].corr(piv[f"trip_b{j}"]), 4)
    print("Pearson correlation matrix:")
    print(mat.to_string())

    # Also check: what is AUC of c_b0 (midnight-available complaints_24h!) for predicting trip_b0, b1, b2, b3?
    print("\nIf we ONLY use block-0 complaints_24h (available at 00:00, matching test constant-per-day!) to predict trip_b0..b3:")
    for j in range(4):
        auc_b0 = roc_auc_score(piv[f"trip_b{j}"], piv["c_b0"])
        r_b0 = piv["c_b0"].corr(piv[f"trip_b{j}"])
        print(f"  c_b0 -> trip_b{j}: Pearson r = {r_b0:.4f}, ROC-AUC = {auc_b0:.4f}")

    # Check change delta = c_b{k} - c_b{k-1} conditioned on trip_b{k-1} vs trip_b{k}!
    print("\nMean jump (c_b{k} - c_b{k-1}) conditioned on (trip_b{k-1}, trip_b{k}):")
    for k in [1, 2, 3]:
        piv[f"dc_{k}"] = piv[f"c_b{k}"] - piv[f"c_b{k-1}"]
        grp = piv.groupby([f"trip_b{k-1}", f"trip_b{k}"])[f"dc_{k}"].agg(["count", "mean", "median"])
        print(f"  Block {k-1} -> Block {k}:")
        print(grp.to_string())

    # Check previous day trip vs today's c_b0!
    piv_reset = piv.reset_index().sort_values(["feeder_id", "date"])
    piv_reset["prev_day_any_trip"] = (
        piv_reset.groupby("feeder_id")[["trip_b0", "trip_b1", "trip_b2", "trip_b3"]]
        .shift(1)
        .max(axis=1)
    )
    piv_reset["prev_day_trip_b3"] = piv_reset.groupby("feeder_id")["trip_b3"].shift(1)
    piv_reset["prev_day_trip_b2"] = piv_reset.groupby("feeder_id")["trip_b2"].shift(1)
    piv_reset["prev_day_trip_b1"] = piv_reset.groupby("feeder_id")["trip_b1"].shift(1)
    piv_reset["prev_day_trip_b0"] = piv_reset.groupby("feeder_id")["trip_b0"].shift(1)
    print("\nCorrelation of today's c_b0 with PREVIOUS day's trips and TODAY's trips:")
    for col in ["prev_day_trip_b0", "prev_day_trip_b1", "prev_day_trip_b2", "prev_day_trip_b3", "prev_day_any_trip", "trip_b0", "trip_b1", "trip_b2", "trip_b3"]:
        print(f"  corr(c_b0, {col:18s}) = {piv_reset['c_b0'].corr(piv_reset[col]):.4f}")

    # Check test complaints_24h correlation with test trip_log in the last 24h of history (day -1)!
    tt = dfs["test/trip_log.csv"].copy()
    tt["fid_clean"] = tt["feeder_id"].map(normalize_feeder_id)
    tt["t0"] = pd.to_datetime(tt["trip_time"], errors="coerce")
    ta_u = ta.drop_duplicates(["window_id", "feeder_id"]).copy()
    ta_u["tdate"] = pd.to_datetime(ta_u["date"])
    last24_counts = []
    for row in ta_u.itertuples():
        sub_t = tt[(tt["window_id"] == row.window_id) & (tt["fid_clean"] == row.feeder_id)]
        cnt = ((sub_t["t0"] >= row.tdate - pd.Timedelta(hours=24)) & (sub_t["t0"] < row.tdate)).sum()
        last24_counts.append(cnt)
    ta_u["hist_trips_last24h"] = last24_counts
    print(f"\nTEST corr(complaints_24h, hist_trips_last24h from test/trip_log): {ta_u['complaints_24h'].corr(ta_u['hist_trips_last24h']):.4f}")
    print("TEST mean complaints_24h by hist_trips_last24h:")
    print(ta_u.groupby("hist_trips_last24h")["complaints_24h"].agg(["count", "mean", "median"]).to_string())


# ==============================================================================
# SECTION 4: DIRTY DATA & ANOMALY HUNT
# ==============================================================================
def section_4_anomalies(dfs: Dict[str, pd.DataFrame]) -> None:
    header("4. DIRTY DATA & ANOMALY HUNT", 1)

    feeders = dfs["feeders.csv"].copy()
    valid_fids = set(feeders["feeder_id"])
    cap_map = feeders.set_index("feeder_id")["capacity_mw"].to_dict()

    tr_m = dfs["train/meter_readings.csv"].copy()
    tr_m["ts_utc"] = pd.to_datetime(tr_m["ts"])
    tr_m["ts_pkt"] = tr_m["ts_utc"] + pd.Timedelta(hours=5)

    te_m = dfs["test/meter_readings.csv"].copy()
    te_m["ts_utc"] = pd.to_datetime(te_m["ts"])
    te_m["ts_pkt"] = te_m["ts_utc"] + pd.Timedelta(hours=5)

    # ------------------------------------------------------------------
    # 4.1 Meter Reconfigurations, Unit Flips, Out-of-Range & Voltage
    # ------------------------------------------------------------------
    header("4.1 Meter Readings: Per-Feeder Load & Voltage Distributions (Train & Test)", 2)

    print("Train meter_readings feeder_ids not in feeders.csv:", set(tr_m["feeder_id"].dropna()) - valid_fids)
    print("Test  meter_readings feeder_ids not in feeders.csv:", set(te_m["feeder_id"].dropna()) - valid_fids)

    # Global extreme checks
    for name, df in [("TRAIN", tr_m), ("TEST", te_m)]:
        d = df.merge(feeders[["feeder_id", "capacity_mw"]], on="feeder_id", how="left")
        n = len(d)
        print(f"\n[{name}] meter_readings global anomaly counts (N={n}):")
        print(f"  load is NaN            : {d['load'].isna().sum():7d} ({100*d['load'].isna().mean():.3f}%)")
        print(f"  voltage_kv is NaN      : {d['voltage_kv'].isna().sum():7d} ({100*d['voltage_kv'].isna().mean():.3f}%)")
        print(f"  load < 0               : {(d['load'] < 0).sum():7d} (min={d['load'].min()})")
        print(f"  load == 0              : {(d['load'] == 0).sum():7d} ({100*(d['load']==0).mean():.3f}%)")
        print(f"  load > capacity_mw     : {(d['load'] > d['capacity_mw']).sum():7d}")
        print(f"  load > 1.5*capacity_mw : {(d['load'] > 1.5 * d['capacity_mw']).sum():7d}")
        print(f"  load > 2.0*capacity_mw : {(d['load'] > 2.0 * d['capacity_mw']).sum():7d}")
        print(f"  load > 50 MW (kW flip?): {(d['load'] > 50).sum():7d}")
        print(f"  voltage_kv < 0         : {(d['voltage_kv'] < 0).sum():7d}")
        print(f"  voltage_kv == 0        : {(d['voltage_kv'] == 0).sum():7d}")
        print(f"  0 < voltage_kv < 8     : {((d['voltage_kv'] > 0) & (d['voltage_kv'] < 8)).sum():7d}")
        print(f"  voltage_kv > 13        : {(d['voltage_kv'] > 13).sum():7d} (max={d['voltage_kv'].max()})")

        if (d["load"] < 0).any():
            print("  -> Feeders with load < 0:", d[d["load"] < 0]["feeder_id"].value_counts().to_dict())
            print(d[d["load"] < 0][["feeder_id", "ts_pkt", "load", "voltage_kv"]].head(5).to_string(index=False))
        if (d["load"] > 1.5 * d["capacity_mw"]).any():
            hi = d[d["load"] > 1.5 * d["capacity_mw"]]
            print("  -> Feeders with load > 1.5*capacity_mw:", hi["feeder_id"].value_counts().to_dict())
            for fid in sorted(hi["feeder_id"].unique()):
                sub = hi[hi["feeder_id"] == fid].sort_values("ts_pkt")
                cap = cap_map.get(fid, np.nan)
                print(
                    f"     {fid} (cap={cap}): count={len(sub)}, min={sub['load'].min():.2f}, med={sub['load'].median():.2f}, "
                    f"max={sub['load'].max():.2f}, ts_pkt=[{sub['ts_pkt'].min()} .. {sub['ts_pkt'].max()}]"
                )
        if ((d["voltage_kv"] < 8) & (d["voltage_kv"] > 0)).any() or (d["voltage_kv"] > 13).any() or (d["voltage_kv"] < 0).any():
            va = d[(d["voltage_kv"] < 0) | ((d["voltage_kv"] > 0) & (d["voltage_kv"] < 8)) | (d["voltage_kv"] > 13)]
            print("  -> Voltage anomalies:", va["feeder_id"].value_counts().to_dict())
            print(va[["feeder_id", "ts_pkt", "load", "voltage_kv"]].head(10).to_string(index=False))

    # Per-feeder summary table in TRAIN
    header("4.2 Per-Feeder Load & Monthly Regime Shift Detection (TRAIN)", 2)
    tr_s = tr_m.sort_values(["feeder_id", "ts_pkt"]).copy()
    tr_s["ym"] = tr_s["ts_pkt"].dt.to_period("M").astype(str)
    tr_pos = tr_s[tr_s["load"] > 0.05]

    fid_rows = []
    for fid in sorted(valid_fids):
        sub = tr_s[tr_s["feeder_id"] == fid]
        sub_p = tr_pos[tr_pos["feeder_id"] == fid]
        cap = cap_map[fid]
        # Monthly medians
        mm = sub_p.groupby("ym")["load"].median()
        mm_ratio = mm.max() / mm.min() if len(mm) > 1 and mm.min() > 0 else np.nan
        # Detect abrupt month-to-month jumps (>1.6x or <0.62x)
        pct_chg = mm.pct_change().dropna()
        big_jumps = [(idx, round(val, 2)) for idx, val in pct_chg.items() if abs(val) > 0.55]

        # Test median for comparison
        te_sub = te_m[(te_m["feeder_id"] == fid) & (te_m["load"] > 0.05)]
        te_med = te_sub["load"].median() if len(te_sub) else np.nan
        te_max = te_sub["load"].max() if len(te_sub) else np.nan

        fid_rows.append(
            {
                "fid": fid,
                "cap": cap,
                "rows": len(sub),
                "min_ts": str(sub["ts_pkt"].min())[:10],
                "max_ts": str(sub["ts_pkt"].max())[:10],
                "nan%": round(100 * sub["load"].isna().mean(), 2),
                "zero%": round(100 * (sub["load"] == 0).mean(), 2),
                "p05": round(sub_p["load"].quantile(0.05), 2) if len(sub_p) else np.nan,
                "med": round(sub_p["load"].median(), 2) if len(sub_p) else np.nan,
                "p95": round(sub_p["load"].quantile(0.95), 2) if len(sub_p) else np.nan,
                "max": round(sub["load"].max(), 2) if len(sub) else np.nan,
                "te_med": round(te_med, 2) if pd.notna(te_med) else np.nan,
                "te_max": round(te_max, 2) if pd.notna(te_max) else np.nan,
                "mo_max/min": round(mm_ratio, 2) if pd.notna(mm_ratio) else np.nan,
                "big_mo_jumps": str(big_jumps) if big_jumps else "",
            }
        )
    fid_df = pd.DataFrame(fid_rows)
    print(fid_df.to_string(index=False))

    # Pinpoint EXACT transition dates for ANY feeder with big_mo_jumps or max > 1.5*cap or mo_max/min > 2.5 or small loads (<0.05 when non-zero)
    header("4.3 Exact Regime-Shift / Unit-Flip Pinpointing (Daily Medians)", 2)
    tr_s["date"] = tr_s["ts_pkt"].dt.strftime("%Y-%m-%d")
    tr_pos2 = tr_s[tr_s["load"] > 0]  # keep tiny positive loads too (e.g. 0.001x flip!)
    for fid in sorted(valid_fids):
        sub = tr_pos2[tr_pos2["feeder_id"] == fid].sort_values("ts_pkt")
        if len(sub) == 0:
            continue
        daily_med = sub.groupby("date")["load"].median()
        # Rolling 7-day ratio before vs after each day
        r_prev = daily_med.rolling(7, min_periods=3).median().shift(1)
        r_next = daily_med.iloc[::-1].rolling(7, min_periods=3).median().iloc[::-1]
        ratio = r_next / r_prev
        anoms = ratio[(ratio > 1.65) | (ratio < 0.60)]
        # Also check extreme single-day ratio vs overall feeder median
        ov_med = daily_med.median()
        extreme_days = daily_med[(daily_med > 2.5 * ov_med) | (daily_med < 0.35 * ov_med)]
        if len(anoms) > 0 or len(extreme_days) > 0:
            # Find local extrema of jump ratio
            print(f"\n  [{fid}] (cap={cap_map[fid]}, overall daily med={ov_med:.3f}):")
            if len(anoms) > 0:
                # Group consecutive anomaly dates into events
                dates = list(anoms.index)
                events = []
                cur = [dates[0]]
                for d in dates[1:]:
                    if (pd.to_datetime(d) - pd.to_datetime(cur[-1])).days <= 10:
                        cur.append(d)
                    else:
                        events.append(cur)
                        cur = [d]
                events.append(cur)
                for ev in events:
                    sub_r = anoms.loc[ev]
                    # Pick sharpest ratio away from 1
                    peak_d = (np.log(sub_r).abs()).idxmax()
                    print(
                        f"    Regime shift around {peak_d} (span {ev[0]}..{ev[-1]}): "
                        f"7d_prev={r_prev.loc[peak_d]:.3f} -> 7d_next={r_next.loc[peak_d]:.3f} (ratio={ratio.loc[peak_d]:.3f}x)"
                    )
                    # Show exact day-by-day window around peak_d
                    idx_pos = daily_med.index.get_loc(peak_d)
                    lo = max(0, idx_pos - 3)
                    hi = min(len(daily_med), idx_pos + 4)
                    print("      Daily med around shift:", {k: round(v, 3) for k, v in daily_med.iloc[lo:hi].items()})
            if len(extreme_days) > 0:
                print(
                    f"    Extreme days (>2.5x or <0.35x overall med): count={len(extreme_days)}, "
                    f"range=[{extreme_days.index.min()} .. {extreme_days.index.max()}], "
                    f"min={extreme_days.min():.4f}, max={extreme_days.max():.4f}"
                )

    # Also check TEST windows for any unit flips / extreme jumps!
    header("4.4 Test Meter Readings Per-(Window, Feeder) Anomaly Scan", 2)
    te_pos = te_m[te_m["load"] > 0].merge(feeders[["feeder_id", "capacity_mw"]], on="feeder_id", how="left")
    # Compare each (window_id, feeder_id) median to train overall median
    tr_med_by_f = tr_pos.groupby("feeder_id")["load"].median().to_dict()
    te_wf = te_pos.groupby(["window_id", "feeder_id"]).agg(
        n=("load", "count"),
        min_l=("load", "min"),
        med_l=("load", "median"),
        max_l=("load", "max"),
        cap=("capacity_mw", "first"),
    ).reset_index()
    te_wf["tr_med"] = te_wf["feeder_id"].map(tr_med_by_f)
    te_wf["ratio_vs_tr"] = te_wf["med_l"] / te_wf["tr_med"]
    te_flagged = te_wf[(te_wf["max_l"] > 1.5 * te_wf["cap"]) | (te_wf["ratio_vs_tr"] > 2.0) | (te_wf["ratio_vs_tr"] < 0.45)]
    print(f"Test (window_id, feeder_id) flagged (max>1.5*cap OR med ratio >2x or <0.45x train): {len(te_flagged)} / {len(te_wf)}")
    if len(te_flagged) > 0:
        print(te_flagged.round(3).to_string(index=False))

    # ------------------------------------------------------------------
    # 4.5 Flatlined / Stuck Meter Readings
    # ------------------------------------------------------------------
    header("4.5 Flatlined / Stuck Meter Readings (Consecutive Identical Non-Zero Loads)", 2)
    for name, df, grp_cols in [
        ("TRAIN", tr_m, ["feeder_id"]),
        ("TEST", te_m, ["window_id", "feeder_id"]),
    ]:
        d = df.drop_duplicates(subset=grp_cols + ["ts_pkt"]).sort_values(grp_cols + ["ts_pkt"]).copy()
        d_nz = d[d["load"].notna() & (d["load"] > 0.01)].copy()
        stuck_events = []
        for keys, g in d_nz.groupby(grp_cols):
            # Check consecutive identical load values AND consecutive timestamps (1h apart)
            vals = g["load"].values
            ts = g["ts_pkt"].values
            run_start = 0
            for i in range(1, len(vals) + 1):
                same = (
                    i < len(vals)
                    and vals[i] == vals[i - 1]
                    and (ts[i] - ts[i - 1]) == np.timedelta64(1, "h")
                )
                if not same:
                    run_len = i - run_start
                    if run_len >= 4:
                        stuck_events.append(
                            {
                                "key": keys if isinstance(keys, str) else str(keys),
                                "start_pkt": str(pd.Timestamp(ts[run_start]))[:16],
                                "end_pkt": str(pd.Timestamp(ts[i - 1]))[:16],
                                "run_hrs": run_len,
                                "stuck_val": round(float(vals[run_start]), 4),
                            }
                        )
                    run_start = i
        se_df = pd.DataFrame(stuck_events)
        print(f"[{name}] Stuck non-zero runs (>= 4 consecutive identical hourly readings): {len(se_df)}")
        if len(se_df) > 0:
            print("  Distribution of run lengths:", se_df["run_hrs"].value_counts().sort_index().to_dict())
            print("  Top 20 longest stuck runs:")
            print(se_df.sort_values("run_hrs", ascending=False).head(20).to_string(index=False))

    # ------------------------------------------------------------------
    # 4.6 Dropped Links: Missing Timestamps & Duplicate Rows
    # ------------------------------------------------------------------
    header("4.6 Dropped Links: Missing Timestamps, Contiguous Gaps & Duplicates", 2)
    # Train duplicates
    dup_mask = tr_m.duplicated(subset=["feeder_id", "ts_utc"], keep=False)
    n_dup_rows = int(dup_mask.sum())
    n_dup_keys = int(tr_m[dup_mask].groupby(["feeder_id", "ts_utc"]).ngroups)
    print(f"TRAIN meter_readings duplicate (feeder_id, ts) rows: {n_dup_rows} rows across {n_dup_keys} keys")
    if n_dup_keys > 0:
        dup_sub = tr_m[dup_mask].sort_values(["feeder_id", "ts_utc"])
        exact_dups = int(tr_m.duplicated(subset=["feeder_id", "ts_utc", "load", "voltage_kv"], keep=False).sum())
        conflict_keys = dup_sub.groupby(["feeder_id", "ts_utc"])["load"].nunique(dropna=False)
        n_conflict = int((conflict_keys > 1).sum())
        print(f"  Exact identical duplicate rows: {exact_dups} | Keys with CONFLICTING load values: {n_conflict}")
        print("  Sample duplicate rows (first 10):")
        print(dup_sub.head(10).to_string(index=False))
        if n_conflict > 0:
            ck = conflict_keys[conflict_keys > 1].index[:5]
            print("  Sample CONFLICTING duplicate keys:")
            print(dup_sub.set_index(["feeder_id", "ts_utc"]).loc[ck].reset_index().to_string(index=False))

    # Test duplicates
    te_dup_mask = te_m.duplicated(subset=["window_id", "feeder_id", "ts_utc"], keep=False)
    te_dup_keys = int(te_m[te_dup_mask].groupby(["window_id", "feeder_id", "ts_utc"]).ngroups)
    print(f"TEST  meter_readings duplicate (window_id, feeder_id, ts) rows: {int(te_dup_mask.sum())} rows across {te_dup_keys} keys")
    if te_dup_keys > 0:
        te_dup_sub = te_m[te_dup_mask].sort_values(["window_id", "feeder_id", "ts_utc"])
        te_conf = te_dup_sub.groupby(["window_id", "feeder_id", "ts_utc"])["load"].nunique(dropna=False)
        print(f"  Test conflicting duplicate keys: {int((te_conf > 1).sum())}")
        print(te_dup_sub.head(6).to_string(index=False))

    # Missing timestamps in TRAIN per feeder (relative to [max(train_start, commissioned), train_end])
    t_start = tr_m["ts_pkt"].min()
    t_end = tr_m["ts_pkt"].max()
    full_grid = pd.date_range(t_start, t_end, freq="h")
    print(f"\nTRAIN full hourly grid: {t_start} to {t_end} = {len(full_grid)} hours")
    tr_dedup = tr_m.drop_duplicates(subset=["feeder_id", "ts_pkt"])
    miss_rows = []
    all_missing_ts = []
    for row in feeders.itertuples():
        fid = row.feeder_id
        comm = pd.to_datetime(row.commissioned)
        eff_start = max(t_start, comm)
        exp_grid = pd.date_range(eff_start, t_end, freq="h")
        sub = tr_dedup[tr_dedup["feeder_id"] == fid]
        present = set(sub["ts_pkt"])
        missing = sorted(set(exp_grid) - present)
        all_missing_ts.extend(missing)
        # Longest contiguous missing streak
        max_streak = 0
        if missing:
            cur = 1
            for i in range(1, len(missing)):
                if (missing[i] - missing[i - 1]) == pd.Timedelta(hours=1):
                    cur += 1
                else:
                    max_streak = max(max_streak, cur)
                    cur = 1
            max_streak = max(max_streak, cur)
        miss_rows.append(
            {
                "fid": fid,
                "exp_hrs": len(exp_grid),
                "obs_hrs": len(sub),
                "miss_hrs": len(missing),
                "miss_%": round(100 * len(missing) / len(exp_grid), 2),
                "max_gap_hrs": max_streak,
                "nan_load": int(sub["load"].isna().sum()),
                "nan_volt": int(sub["voltage_kv"].isna().sum()),
            }
        )
    miss_df = pd.DataFrame(miss_rows)
    print(f"TRAIN missing timestamp summary across 40 feeders: min={miss_df['miss_%'].min()}%, med={miss_df['miss_%'].median():.2f}%, max={miss_df['miss_%'].max()}%")
    print("Top 12 feeders with highest missingness or longest gap:")
    print(miss_df.sort_values(["max_gap_hrs", "miss_%"], ascending=False).head(12).to_string(index=False))

    # Check if there are fleet-wide simultaneous outages (many feeders missing at the same timestamp)
    if all_missing_ts:
        miss_ts_counts = pd.Series(all_missing_ts).value_counts()
        fleet_outages = miss_ts_counts[miss_ts_counts >= 10].sort_index()
        print(f"Timestamps where >=10 feeders are simultaneously missing in TRAIN: {len(fleet_outages)}")
        if len(fleet_outages) > 0:
            print("  First 15 fleet-wide missing timestamps:")
            print(fleet_outages.head(15).to_string())

    # Missing timestamps in TEST per window
    te_dedup = te_m.drop_duplicates(subset=["window_id", "feeder_id", "ts_pkt"])
    te_miss_by_w = []
    for wid, g in te_dedup.groupby("window_id"):
        exp_n = 40 * 168  # 40 feeders * 7*24 hours
        obs_n = len(g)
        nan_l = int(g["load"].isna().sum())
        nan_v = int(g["voltage_kv"].isna().sum())
        # Max missing per feeder in this window
        per_f = g.groupby("feeder_id").size()
        min_f_hrs = int(per_f.min()) if len(per_f) else 0
        min_f_id = per_f.idxmin() if len(per_f) else ""
        te_miss_by_w.append(
            {
                "wid": wid,
                "n_feeders": g["feeder_id"].nunique(),
                "obs_rows": obs_n,
                "miss_rows": exp_n - obs_n,
                "miss_%": round(100 * (exp_n - obs_n) / exp_n, 2),
                "nan_load": nan_l,
                "nan_volt": nan_v,
                "worst_feeder": f"{min_f_id}({min_f_hrs}/168)",
            }
        )
    print("\nTEST missingness per window (expected 40 * 168 = 6720 unique rows/window):")
    print(pd.DataFrame(te_miss_by_w).to_string(index=False))

    # Weather missingness & anomalies
    header("4.7 Weather Data Integrity (Train & Test)", 2)
    for name, df in [("TRAIN", dfs["train/weather.csv"]), ("TEST", dfs["test/weather.csv"])]:
        w = df.copy()
        w["dt"] = pd.to_datetime(w["ts_local"])
        print(f"[{name}] weather shape={w.shape}, nulls={w.isna().sum().to_dict()}")
        if name == "TRAIN":
            w_grid = pd.date_range(w["dt"].min(), w["dt"].max(), freq="h")
            w_dups = int(w.duplicated(subset=["dt"]).sum())
            w_miss = len(set(w_grid) - set(w["dt"]))
            print(f"  Train weather expected={len(w_grid)}, actual={len(w)}, dups={w_dups}, missing={w_miss}")
        else:
            per_w = w.groupby("window_id").size()
            print(f"  Test weather rows per window: min={per_w.min()}, max={per_w.max()} (expected 8*24=192)")
            w_dups = int(w.duplicated(subset=["window_id", "dt"]).sum())
            print(f"  Test weather duplicate (window_id, ts_local): {w_dups}")
        print(w[["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]].describe().round(2).to_string())

    # ------------------------------------------------------------------
    # 4.8 Hand-Typed Logs (shedding_log.csv & trip_log.csv)
    # ------------------------------------------------------------------
    header("4.8 Hand-Typed Logs Audit: shedding_log.csv (Train & Test)", 2)
    for name, key in [("TRAIN", "train/shedding_log.csv"), ("TEST", "test/shedding_log.csv")]:
        raw = dfs[key].copy()
        parsed = parse_shedding_dates(raw)
        print(f"\n[{name}] {key}: rows={len(raw)}")

        # Feeder ID checks
        bad_fids = raw[~raw["feeder_id"].isin(valid_fids)]["feeder_id"]
        print(f"  Non-standard feeder_ids ({len(bad_fids)} rows, {bad_fids.nunique(dropna=False)} unique):")
        if len(bad_fids) > 0:
            vc = bad_fids.value_counts(dropna=False)
            for k, v in vc.head(30).items():
                print(f"    {repr(k):15s} -> count={v:4d} | normalized={normalize_feeder_id(k)}")
            if len(vc) > 30:
                print(f"    ... ({len(vc)-30} more unique malformed IDs)")

        # Date format checks
        print(f"  Date format breakdown: {parsed['_date_fmt'].value_counts().to_dict()}")
        unparsed_dates = parsed[parsed["parsed_date"].isna()]
        print(f"  Unparseable dates: {len(unparsed_dates)}")
        if len(unparsed_dates) > 0:
            print("    Samples:", unparsed_dates["date"].head(10).tolist())

        # Time & duration checks
        bad_start = parsed["start_hr"].isna().sum()
        bad_end = parsed["end_hr"].isna().sum()
        neg_dur = parsed[parsed["duration_hr"] < 0]
        zero_dur = parsed[parsed["duration_hr"] == 0]
        long_dur = parsed[parsed["duration_hr"] > 8]
        gt24 = parsed[(parsed["start_hr"] >= 24) | (parsed["end_hr"] > 24)]
        print(f"  Unparseable start_time: {bad_start} | end_time: {bad_end}")
        print(f"  end_time < start_time : {len(neg_dur)}")
        if len(neg_dur) > 0:
            print(neg_dur[["feeder_id", "date", "start_time", "end_time", "duration_hr", "type"]].head(10).to_string(index=False))
        print(f"  duration == 0         : {len(zero_dur)}")
        print(f"  duration > 8 hours    : {len(long_dur)}")
        if len(long_dur) > 0:
            print(long_dur[["feeder_id", "date", "start_time", "end_time", "duration_hr", "type"]].head(10).to_string(index=False))
        print(f"  hour >= 24 (or end>24): {len(gt24)}")
        if len(gt24) > 0:
            print(gt24[["feeder_id", "date", "start_time", "end_time"]].head(5).to_string(index=False))

        # Duration value distribution
        print("  Duration (hours) value counts (top 15):", parsed["duration_hr"].round(2).value_counts().head(15).to_dict())

        # 'type' column values
        print("  'type' value counts:", raw["type"].value_counts(dropna=False).to_dict())

        # Exact & normalized duplicates
        exact_dup = int(raw.duplicated().sum())
        norm_cols = (["window_id"] if "window_id" in raw.columns else []) + ["fid_clean", "parsed_date", "start_hr", "end_hr"]
        parsed["fid_clean"] = parsed["feeder_id"].map(normalize_feeder_id)
        norm_dup = int(parsed.duplicated(subset=norm_cols).sum())
        print(f"  Exact duplicate rows: {exact_dup} | Normalized (feeder,date,start,end) duplicates: {norm_dup}")

    header("4.9 Hand-Typed Logs Audit: trip_log.csv (Train & Test)", 2)
    for name, key in [("TRAIN", "train/trip_log.csv"), ("TEST", "test/trip_log.csv")]:
        raw = dfs[key].copy()
        print(f"\n[{name}] {key}: rows={len(raw)}")
        bad_fids = raw[~raw["feeder_id"].isin(valid_fids)]["feeder_id"]
        print(f"  Non-standard feeder_ids ({len(bad_fids)} rows, {bad_fids.nunique(dropna=False)} unique):")
        if len(bad_fids) > 0:
            for k, v in bad_fids.value_counts(dropna=False).head(30).items():
                print(f"    {repr(k):15s} -> count={v:4d} | normalized={normalize_feeder_id(k)}")

        t0 = pd.to_datetime(raw["trip_time"], errors="coerce")
        t1 = pd.to_datetime(raw["restored_time"], errors="coerce")
        dur_h = (t1 - t0).dt.total_seconds() / 3600.0
        print(f"  Unparseable trip_time: {t0.isna().sum()} | restored_time: {t1.isna().sum()}")
        if t0.isna().any():
            print("    Bad trip_time samples:", raw.loc[t0.isna(), "trip_time"].head(10).tolist())
        if t1.isna().any():
            print("    Bad restored_time samples:", raw.loc[t1.isna(), "restored_time"].head(10).tolist())
        print(f"  restored_time < trip_time : {(dur_h < 0).sum()}")
        if (dur_h < 0).any():
            print(raw.loc[dur_h < 0].head(10).to_string(index=False))
        print(f"  duration == 0             : {(dur_h == 0).sum()}")
        print(f"  duration > 12 hours       : {(dur_h > 12).sum()} | > 24 hours: {(dur_h > 24).sum()}")
        if (dur_h > 12).any():
            tmp = raw.loc[dur_h > 12].copy()
            tmp["dur_h"] = dur_h.loc[dur_h > 12].round(2)
            print(tmp.head(10).to_string(index=False))
        print(f"  Duration stats (valid >0 & <=24h): min={dur_h[(dur_h>0)&(dur_h<=24)].min():.2f}h, med={dur_h[(dur_h>0)&(dur_h<=24)].median():.2f}h, p95={dur_h[(dur_h>0)&(dur_h<=24)].quantile(0.95):.2f}h, max={dur_h[(dur_h>0)&(dur_h<=24)].max():.2f}h")
        print("  'cause' value counts:", raw["cause"].value_counts(dropna=False).to_dict())
        exact_dup = int(raw.duplicated().sum())
        raw["fid_clean"] = raw["feeder_id"].map(normalize_feeder_id)
        norm_cols = (["window_id"] if "window_id" in raw.columns else []) + ["fid_clean", "trip_time"]
        norm_dup = int(raw.duplicated(subset=norm_cols).sum())
        print(f"  Exact duplicate rows: {exact_dup} | Normalized (feeder, trip_time) duplicates: {norm_dup}")

    # ------------------------------------------------------------------
    # 4.10 Rearranged / Commissioned Feeders & Structural Profile Shifts
    # ------------------------------------------------------------------
    header("4.10 Rearranged / Commissioned Feeders & Diurnal/Category Profile Shifts", 2)
    # Check F40 (or any recently commissioned feeder)
    print("Feeders commissioned after 2020:")
    print(feeders[feeders["commissioned"] >= "2020-01-01"].to_string(index=False))

    la = dfs["train/task_a_labels.csv"]
    for fid in ["F40"]:
        m_sub = tr_m[tr_m["feeder_id"] == fid]
        l_sub = la[la["feeder_id"] == fid]
        print(f"\n[{fid}] presence in TRAIN:")
        print(f"  meter_readings: rows={len(m_sub)}, ts_pkt=[{m_sub['ts_pkt'].min()} .. {m_sub['ts_pkt'].max()}]")
        print(f"  task_a_labels : rows={len(l_sub)}, dates=[{l_sub['date'].min()} .. {l_sub['date'].max()}]")

    # Compare diurnal curve (24-hr normalized vector) in first half vs second half of train, AND train vs test!
    tr_clean = tr_m.drop_duplicates(["feeder_id", "ts_pkt"]).merge(feeders[["feeder_id", "capacity_mw", "category", "grid_station"]], on="feeder_id")
    # Filter obvious zero/huge-flip points for shape comparison
    tr_clean_ok = tr_clean[(tr_clean["load"] > 0.05) & (tr_clean["load"] < 2.0 * tr_clean["capacity_mw"])].copy()
    tr_clean_ok["hr"] = tr_clean_ok["ts_pkt"].dt.hour
    mid_ts = pd.Timestamp("2025-11-01")

    te_clean = te_m.drop_duplicates(["window_id", "feeder_id", "ts_pkt"]).merge(feeders[["feeder_id", "capacity_mw"]], on="feeder_id")
    te_clean_ok = te_clean[(te_clean["load"] > 0.05) & (te_clean["load"] < 2.0 * te_clean["capacity_mw"])].copy()
    te_clean_ok["hr"] = te_clean_ok["ts_pkt"].dt.hour

    shift_rows = []
    for fid in sorted(valid_fids):
        g = tr_clean_ok[tr_clean_ok["feeder_id"] == fid]
        g1 = g[g["ts_pkt"] < mid_ts].groupby("hr")["load"].median()
        g2 = g[g["ts_pkt"] >= mid_ts].groupby("hr")["load"].median()
        gt = te_clean_ok[te_clean_ok["feeder_id"] == fid].groupby("hr")["load"].median()

        corr_12 = g1.corr(g2) if len(g1) == 24 and len(g2) == 24 else np.nan
        corr_2t = g2.corr(gt) if len(g2) == 24 and len(gt) == 24 else np.nan
        corr_1t = g1.corr(gt) if len(g1) == 24 and len(gt) == 24 else np.nan
        ratio_2_1 = g2.mean() / g1.mean() if len(g1) > 0 and g1.mean() > 0 else np.nan
        ratio_t_tr = gt.mean() / g["load"].median() if len(g) > 0 and len(gt) > 0 else np.nan
        peak1 = int(g1.idxmax()) if len(g1) else -1
        peak2 = int(g2.idxmax()) if len(g2) else -1
        peakt = int(gt.idxmax()) if len(gt) else -1
        shift_rows.append(
            {
                "fid": fid,
                "cat": feeders.loc[feeders["feeder_id"] == fid, "category"].values[0],
                "gs": feeders.loc[feeders["feeder_id"] == fid, "grid_station"].values[0],
                "corr_H1_H2": round(corr_12, 3) if pd.notna(corr_12) else np.nan,
                "corr_H2_Te": round(corr_2t, 3) if pd.notna(corr_2t) else np.nan,
                "mean_H2/H1": round(ratio_2_1, 3) if pd.notna(ratio_2_1) else np.nan,
                "mean_Te/Tr": round(ratio_t_tr, 3) if pd.notna(ratio_t_tr) else np.nan,
                "peak_H1": peak1,
                "peak_H2": peak2,
                "peak_Te": peakt,
            }
        )
    sh_df = pd.DataFrame(shift_rows)
    print("\nFeeders with lowest diurnal shape correlation (H1 vs H2 or H2 vs Test) or largest level shift:")
    flagged_sh = sh_df[(sh_df["corr_H1_H2"] < 0.90) | (sh_df["corr_H2_Te"] < 0.90) | (sh_df["mean_H2/H1"] > 1.35) | (sh_df["mean_H2/H1"] < 0.70) | (sh_df["mean_Te/Tr"] > 1.45) | (sh_df["mean_Te/Tr"] < 0.65) | (sh_df["fid"] == "F40")]
    print(flagged_sh.to_string(index=False))

    # Also check pairwise simultaneous step changes (load transfer between two feeders!)
    # Compute monthly normalized load (load / feeder_overall_median) per feeder, then look for any feeder whose monthly series changes sharply relative to same-category peers!
    tr_clean_ok["ym"] = tr_clean_ok["ts_pkt"].dt.to_period("M").astype(str)
    mo_f = tr_clean_ok.pivot_table(index="ym", columns="feeder_id", values="load", aggfunc="median")
    mo_cat = tr_clean_ok.pivot_table(index="ym", columns="category", values="load", aggfunc="median")
    cat_map = feeders.set_index("feeder_id")["category"].to_dict()
    print("\nMonthly ratio (feeder_median / category_median), normalized by each feeder's median ratio — flagging feeders with max/min > 1.35:")
    rel_anoms = []
    for fid in sorted(valid_fids):
        if fid not in mo_f.columns:
            continue
        s = mo_f[fid] / mo_cat[cat_map[fid]]
        s_norm = s / s.median()
        s_valid = s_norm.dropna()
        if len(s_valid) >= 3 and (s_valid.max() / s_valid.min() > 1.35):
            rel_anoms.append((fid, round(s_valid.min(), 3), round(s_valid.max(), 3), {k: round(v, 2) for k, v in s_valid.items()}))
    for fid, mn, mx, d_dict in rel_anoms:
        print(f"  {fid} ({cat_map[fid]}, {feeders.loc[feeders['feeder_id']==fid,'grid_station'].values[0]}): min={mn}, max={mx}")
        print(f"    by month: {d_dict}")

    # Check station_supply vs feeder capacities
    header("4.11 Test station_supply.csv vs Feeder Capacity per Grid Station", 2)
    ss = dfs["test/station_supply.csv"]
    cap_by_gs = feeders.groupby("grid_station").agg(n_feeders=("feeder_id", "count"), total_cap_mw=("capacity_mw", "sum"))
    ss_stats = ss.groupby("grid_station")["available_mw"].agg(["count", "min", "median", "mean", "max"])
    print(cap_by_gs.join(ss_stats).round(2).to_string())

    # ------------------------------------------------------------------
    # 4.12 Cold-Load Pick-Up (CLPU) Verification
    # ------------------------------------------------------------------
    header("4.12 Cold-Load Pick-Up (CLPU) Verification: *(1 + 0.12 * k)", 2)
    tr_shed = parse_shedding_dates(dfs["train/shedding_log.csv"])
    tr_shed["fid_clean"] = tr_shed["feeder_id"].map(normalize_feeder_id)
    # Keep clean integer-hour shedding intervals
    clean_shed = tr_shed[
        tr_shed["fid_clean"].isin(valid_fids)
        & tr_shed["parsed_date"].notna()
        & (tr_shed["duration_hr"] >= 1)
        & (tr_shed["duration_hr"] <= 6)
        & (tr_shed["start_hr"] % 1 == 0)
        & (tr_shed["end_hr"] % 1 == 0)
    ].drop_duplicates(subset=["fid_clean", "parsed_date", "start_hr", "end_hr"])

    # Build fast lookup of clean meter load indexed by (feeder_id, ts_pkt)
    m_clpu = tr_m.drop_duplicates(["feeder_id", "ts_pkt"]).merge(feeders[["feeder_id", "capacity_mw"]], on="feeder_id")
    # Exclude unit flips and negative values
    m_clpu.loc[(m_clpu["load"] < 0) | (m_clpu["load"] > 1.8 * m_clpu["capacity_mw"]), "load"] = np.nan
    m_idx = m_clpu.set_index(["feeder_id", "ts_pkt"])["load"]

    # Build a set of all shedding & trip hours so our baseline days are guaranteed non-shedding & non-post-shedding
    all_shed_hours = set()
    for row in clean_shed.itertuples():
        for h in range(int(row.start_hr), int(row.end_hr)):
            all_shed_hours.add((row.fid_clean, row.parsed_date + pd.Timedelta(hours=h)))

    # For each shedding event ending at t_end = parsed_date + end_hr, compare load(t_end), load(t_end+1h), load(t_end+2h)
    # against median of same (feeder_id, hour) on days {-3,-2,-1,+1,+2,+3} where neither t_ref nor t_ref-1h was shed
    clpu_records = []
    for row in clean_shed.itertuples():
        k = int(row.duration_hr)
        fid = row.fid_clean
        t_end = row.parsed_date + pd.Timedelta(hours=int(row.end_hr))
        # Verify the shed hour itself actually had ~0 load (confirm real outage, not typo/unmatched)
        v_shed = m_idx.get((fid, t_end - pd.Timedelta(hours=1)), np.nan)
        if pd.isna(v_shed) or v_shed > 0.1:
            continue
        # Ensure t_end is not immediately followed by another shedding hour
        if (fid, t_end) in all_shed_hours:
            continue
        v_h0 = m_idx.get((fid, t_end), np.nan)
        v_h1 = m_idx.get((fid, t_end + pd.Timedelta(hours=1)), np.nan)
        v_h2 = m_idx.get((fid, t_end + pd.Timedelta(hours=2)), np.nan)
        if pd.isna(v_h0) or v_h0 <= 0.1:
            continue

        # Baseline: same hour-of-day on nearby days (-3..+3 excl 0) with no shedding at t_ref or t_ref-1h
        base_vals_0, base_vals_1, base_vals_2 = [], [], []
        for d_off in [-7, -3, -2, -1, 1, 2, 3, 7]:
            t_ref = t_end + pd.Timedelta(days=d_off)
            if (fid, t_ref) not in all_shed_hours and (fid, t_ref - pd.Timedelta(hours=1)) not in all_shed_hours:
                bv = m_idx.get((fid, t_ref), np.nan)
                if pd.notna(bv) and bv > 0.2:
                    base_vals_0.append(bv)
            t_ref1 = t_ref + pd.Timedelta(hours=1)
            if (fid, t_ref1) not in all_shed_hours and (fid, t_ref1 - pd.Timedelta(hours=1)) not in all_shed_hours:
                bv1 = m_idx.get((fid, t_ref1), np.nan)
                if pd.notna(bv1) and bv1 > 0.2:
                    base_vals_1.append(bv1)
            t_ref2 = t_ref + pd.Timedelta(hours=2)
            if (fid, t_ref2) not in all_shed_hours and (fid, t_ref2 - pd.Timedelta(hours=1)) not in all_shed_hours:
                bv2 = m_idx.get((fid, t_ref2), np.nan)
                if pd.notna(bv2) and bv2 > 0.2:
                    base_vals_2.append(bv2)

        if len(base_vals_0) >= 2:
            b0 = np.median(base_vals_0)
            r0 = v_h0 / b0
            r1 = v_h1 / np.median(base_vals_1) if (pd.notna(v_h1) and v_h1 > 0.1 and len(base_vals_1) >= 2 and (fid, t_end + pd.Timedelta(hours=1)) not in all_shed_hours) else np.nan
            r2 = v_h2 / np.median(base_vals_2) if (pd.notna(v_h2) and v_h2 > 0.1 and len(base_vals_2) >= 2 and (fid, t_end + pd.Timedelta(hours=2)) not in all_shed_hours) else np.nan
            clpu_records.append({"k": k, "r_h0": r0, "r_h1": r1, "r_h2": r2})

    clpu_df = pd.DataFrame(clpu_records)
    if len(clpu_df) > 0:
        clpu_summary = clpu_df.groupby("k").agg(
            n=("r_h0", "count"),
            expected_1_12k=("k", lambda s: round(1.0 + 0.12 * s.iloc[0], 3)),
            med_r_1st_hr=("r_h0", "median"),
            mean_r_1st_hr=("r_h0", "mean"),
            med_r_2nd_hr=("r_h1", "median"),
            med_r_3rd_hr=("r_h2", "median"),
        ).reset_index()
        print("Post-shedding load ratio (actual / nearby-days same-hour baseline) by shedding duration k (hours):")
        print(clpu_summary.round(4).to_string(index=False))

    # Also check CLPU after TRIPS (trip_log)!
    tr_t = dfs["train/trip_log.csv"].copy()
    tr_t["fid_clean"] = tr_t["feeder_id"].map(normalize_feeder_id)
    tr_t["t0"] = pd.to_datetime(tr_t["trip_time"], errors="coerce")
    tr_t["t1"] = pd.to_datetime(tr_t["restored_time"], errors="coerce")
    tr_t["dur_h"] = (tr_t["t1"] - tr_t["t0"]).dt.total_seconds() / 3600.0
    valid_t = tr_t[tr_t["fid_clean"].isin(valid_fids) & (tr_t["dur_h"] >= 0.5) & (tr_t["dur_h"] <= 8)]
    trip_clpu = []
    for row in valid_t.itertuples():
        fid = row.fid_clean
        t_rest_hr = row.t1.ceil("h")
        v_h0 = m_idx.get((fid, t_rest_hr), np.nan)
        if pd.isna(v_h0) or v_h0 <= 0.1 or (fid, t_rest_hr) in all_shed_hours:
            continue
        bvals = []
        for d_off in [-3, -2, -1, 1, 2, 3]:
            t_ref = t_rest_hr + pd.Timedelta(days=d_off)
            if (fid, t_ref) not in all_shed_hours and (fid, t_ref - pd.Timedelta(hours=1)) not in all_shed_hours:
                bv = m_idx.get((fid, t_ref), np.nan)
                if pd.notna(bv) and bv > 0.2:
                    bvals.append(bv)
        if len(bvals) >= 2:
            trip_clpu.append({"k_round": int(round(row.dur_h)), "r_h0": v_h0 / np.median(bvals)})
    if trip_clpu:
        tc_df = pd.DataFrame(trip_clpu)
        print("\nPost-TRIP load ratio (1st full hour after restored_time) by rounded trip duration:")
        print(tc_df.groupby("k_round")["r_h0"].agg(["count", "median", "mean"]).round(4).to_string())


def section_5_deep_dive(dfs: Dict[str, pd.DataFrame]) -> None:
    header("5. DEEP-DIVE VERIFICATION OF DISCOVERED ANOMALIES", 1)

    feeders = dfs["feeders.csv"].copy()
    cap_map = feeders.set_index("feeder_id")["capacity_mw"].to_dict()
    cat_map = feeders.set_index("feeder_id")["category"].to_dict()
    gs_map = feeders.set_index("feeder_id")["grid_station"].to_dict()

    tr_m = dfs["train/meter_readings.csv"].copy()
    tr_m["ts_utc"] = pd.to_datetime(tr_m["ts"])
    tr_m["ts_pkt"] = tr_m["ts_utc"] + pd.Timedelta(hours=5)
    tr_m = tr_m.drop_duplicates(["feeder_id", "ts_pkt"]).sort_values(["feeder_id", "ts_pkt"]).reset_index(drop=True)

    te_m = dfs["test/meter_readings.csv"].copy()
    te_m["ts_utc"] = pd.to_datetime(te_m["ts"])
    te_m["ts_pkt"] = te_m["ts_utc"] + pd.Timedelta(hours=5)
    te_m = te_m.drop_duplicates(["window_id", "feeder_id", "ts_pkt"]).sort_values(["window_id", "feeder_id", "ts_pkt"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 5.1 Exact complaints_24h Definition Proof (prev_day_c_b3 vs Test)
    # ------------------------------------------------------------------
    header("5.1 Exact complaints_24h Definition Proof: Train prev_day_c_b3 vs Test", 2)
    la = dfs["train/task_a_labels.csv"].copy()
    ta = dfs["test/task_a_rows.csv"].copy()
    piv_c = la.pivot(index=["feeder_id", "date"], columns="block", values="complaints_24h")
    piv_t = la.pivot(index=["feeder_id", "date"], columns="block", values="trip")
    piv = pd.concat({"c": piv_c, "trip": piv_t}, axis=1)
    piv.columns = [f"{a}_b{b}" for a, b in piv.columns]
    piv = piv.reset_index().sort_values(["feeder_id", "date"])
    piv["prev_c_b3"] = piv.groupby("feeder_id")["c_b3"].shift(1)
    piv["prev_trips_day"] = piv.groupby("feeder_id")[["trip_b0", "trip_b1", "trip_b2", "trip_b3"]].shift(1).sum(axis=1)

    # Also count exact trips in [d-1 00:00, d 00:00) from train/trip_log
    tr_t = dfs["train/trip_log.csv"].copy()
    tr_t["t0"] = pd.to_datetime(tr_t["trip_time"])
    tr_t["date"] = tr_t["t0"].dt.strftime("%Y-%m-%d")
    trips_per_fdate = tr_t.groupby(["feeder_id", "date"]).size().rename("exact_trips_day")
    piv = piv.merge(trips_per_fdate, on=["feeder_id", "date"], how="left")
    piv["exact_trips_day"] = piv["exact_trips_day"].fillna(0).astype(int)
    piv["prev_exact_trips_24h"] = piv.groupby("feeder_id")["exact_trips_day"].shift(1)

    valid_p = piv.dropna(subset=["prev_c_b3", "prev_exact_trips_24h"])
    print(f"TRAIN corr(prev_c_b3, prev_exact_trips_24h): {valid_p['prev_c_b3'].corr(valid_p['prev_exact_trips_24h']):.4f}")
    print("TRAIN mean prev_c_b3 by prev_exact_trips_24h (compare with TEST mean complaints_24h by hist_trips_last24h!):")
    print(valid_p.groupby("prev_exact_trips_24h")["prev_c_b3"].agg(["count", "mean", "median", "std"]).round(3).to_string())

    # Compare July-Oct in Train (same season as Test!) for prev_c_b3 vs Test complaints_24h
    jul_oct = valid_p[(valid_p["date"] >= "2025-07-01") & (valid_p["date"] <= "2025-10-31")]
    print(f"\nTRAIN (Jul-Oct 2025) prev_c_b3 stats: mean={jul_oct['prev_c_b3'].mean():.3f}, std={jul_oct['prev_c_b3'].std():.3f}, med={jul_oct['prev_c_b3'].median():.1f}, zero%={100*(jul_oct['prev_c_b3']==0).mean():.2f}%")
    print(f"TEST  (Jul-Oct 2026) complaints_24h : mean={ta['complaints_24h'].mean():.3f}, std={ta['complaints_24h'].std():.3f}, med={ta['complaints_24h'].median():.1f}, zero%={100*(ta['complaints_24h']==0).mean():.2f}%")

    from sklearn.metrics import roc_auc_score
    print("\nNon-leaky predictive signal of prev_c_b3 (available at 00:00, identical to test!) on today's trip_b0..b3:")
    for j in range(4):
        auc = roc_auc_score(valid_p[f"trip_b{j}"], valid_p["prev_c_b3"])
        r = valid_p["prev_c_b3"].corr(valid_p[f"trip_b{j}"])
        print(f"  prev_c_b3 -> trip_b{j}: Pearson r = {r:.4f}, ROC-AUC = {auc:.4f}")

    # Verify whether c_b{k} depends on prev_day blocks vs today blocks via OLS regression!
    # Regress c_b0 on prev_day trip_b0..b3 and today trip_b0..b3
    piv["p_b0"] = piv.groupby("feeder_id")["trip_b0"].shift(1)
    piv["p_b1"] = piv.groupby("feeder_id")["trip_b1"].shift(1)
    piv["p_b2"] = piv.groupby("feeder_id")["trip_b2"].shift(1)
    piv["p_b3"] = piv.groupby("feeder_id")["trip_b3"].shift(1)
    reg_df = piv.dropna(subset=["p_b0", "p_b1", "p_b2", "p_b3"])
    feat_cols = ["p_b0", "p_b1", "p_b2", "p_b3", "trip_b0", "trip_b1", "trip_b2", "trip_b3"]
    X = np.column_stack([np.ones(len(reg_df)), reg_df[feat_cols].values])
    print("\nOLS coefficients of trip indicators predicting c_b0, c_b1, c_b2, c_b3 (proves EXACT 24h rolling window!):")
    coef_tbl = {}
    for b in range(4):
        y = reg_df[f"c_b{b}"].values
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        coef_tbl[f"c_b{b}"] = [round(v, 3) for v in beta]
    print(pd.DataFrame(coef_tbl, index=["intercept"] + feat_cols).to_string())

    # ------------------------------------------------------------------
    # 5.2 Exact kW->MW Flip Boundaries & Post-Fix Residual Shift Audit
    # ------------------------------------------------------------------
    header("5.2 Exact kW->MW Flip Boundaries (7 Feeders) & Post-Fix Audit", 2)
    kw_feeders = ["F04", "F05", "F13", "F15", "F24", "F26", "F33"]
    tr_fixed = tr_m.copy()
    tr_fixed["cap"] = tr_fixed["feeder_id"].map(cap_map)

    for fid in kw_feeders:
        sub = tr_fixed[tr_fixed["feeder_id"] == fid].sort_values("ts_pkt")
        nz = sub[sub["load"] > 0]
        # Identify kW rows (> 2*cap or > 20 MW, wait check low positive loads during kW era!)
        # Find exact transition timestamp where rolling 5-point median drops from >50 to <20
        rmed = nz["load"].rolling(5, center=True, min_periods=1).median()
        last_kw_ts = nz.loc[rmed > 20, "ts_pkt"].max()
        first_mw_ts = nz.loc[(nz["ts_pkt"] > last_kw_ts) & (rmed <= 20), "ts_pkt"].min()
        # Check boundary rows around transition
        boundary = sub[(sub["ts_pkt"] >= last_kw_ts - pd.Timedelta(hours=4)) & (sub["ts_pkt"] <= first_mw_ts + pd.Timedelta(hours=4))]
        # Check if ANY row before last_kw_ts is in MW or ANY row after first_mw_ts is in kW
        pre_nz = nz[nz["ts_pkt"] <= last_kw_ts]
        post_nz = nz[nz["ts_pkt"] >= first_mw_ts]
        print(
            f"  {fid} (cap={cap_map[fid]}): last_kW_PKT={last_kw_ts} (UTC={last_kw_ts - pd.Timedelta(hours=5)}), "
            f"first_MW_PKT={first_mw_ts} | pre_nz min={pre_nz['load'].min():.2f}, med={pre_nz['load'].median():.1f}, "
            f"post_nz min={post_nz['load'].min():.3f}, max={post_nz['load'].max():.3f}"
        )
        print("    Boundary rows:", [(str(r.ts_pkt)[5:16], round(r.load, 3)) for r in boundary.itertuples()])
        # Apply exact 1/1000 fix on ts_pkt <= last_kw_ts
        tr_fixed.loc[(tr_fixed["feeder_id"] == fid) & (tr_fixed["ts_pkt"] <= last_kw_ts), "load"] /= 1000.0

    # Verify NO remaining values > 2*cap across ALL 40 feeders!
    rem_hi = tr_fixed[tr_fixed["load"] > 1.5 * tr_fixed["cap"]]
    print(f"\nAfter dividing 7 kW spans by 1000: rows with load > 1.5*cap = {len(rem_hi)}, > 2.0*cap = {(tr_fixed['load'] > 2.0*tr_fixed['cap']).sum()}")
    if len(rem_hi) > 0:
        print(rem_hi[["feeder_id", "ts_pkt", "load", "cap", "voltage_kv"]].to_string(index=False))

    # Re-run monthly normalized ratio (feeder / category median) on ALL 40 feeders after kW fix!
    header("5.3 Post-kW-Fix Structural Shift Scan (All 40 Feeders, Including F12+F40 Split)", 2)
    cal = dfs["calendar.csv"].copy()
    tr_fixed["date"] = tr_fixed["ts_pkt"].dt.strftime("%Y-%m-%d")
    tr_fixed = tr_fixed.merge(cal, on="date", how="left")
    tr_fixed["ym"] = tr_fixed["ts_pkt"].dt.to_period("M").astype(str)
    tr_fixed["category"] = tr_fixed["feeder_id"].map(cat_map)
    tr_fixed["grid_station"] = tr_fixed["feeder_id"].map(gs_map)

    # Filter out holidays and zeros to isolate pure structural shifts
    ok = tr_fixed[(tr_fixed["load"] > 0.05) & (tr_fixed["is_holiday"] == 0)]
    mo_f = ok.pivot_table(index="ym", columns="feeder_id", values="load", aggfunc="median")
    mo_cat = ok.pivot_table(index="ym", columns="category", values="load", aggfunc="median")

    print("All feeders with monthly (feeder/category) normalized max/min > 1.25 (after kW fix & holiday exclusion):")
    for fid in sorted(cap_map.keys()):
        s = mo_f[fid] / mo_cat[cat_map[fid]]
        s_norm = (s / s.median()).dropna()
        if len(s_norm) >= 3 and (s_norm.max() / s_norm.min() > 1.25):
            print(f"  {fid} ({cat_map[fid]:11s}, {gs_map[fid]}): min={s_norm.min():.3f}, max={s_norm.max():.3f}, ratio={s_norm.max()/s_norm.min():.3f}")
            print(f"    { {k: round(v, 2) for k, v in s_norm.items()} }")

    # Specifically inspect F12 and F40 before & after 2026-02-01!
    print("\nDetailed F12 vs F40 Load Transfer Analysis (around 2026-02-01 on GS2):")
    f12_pre = ok[(ok["feeder_id"] == "F12") & (ok["ts_pkt"] < "2026-02-01")]
    f12_post = ok[(ok["feeder_id"] == "F12") & (ok["ts_pkt"] >= "2026-02-01")]
    f40_post = ok[(ok["feeder_id"] == "F40") & (ok["ts_pkt"] >= "2026-02-01")]
    # Same-season comparison: Mar-Jun 2025 vs Mar-Jun 2026!
    f12_mj25 = ok[(ok["feeder_id"] == "F12") & (ok["ts_pkt"] >= "2025-03-01") & (ok["ts_pkt"] < "2025-07-01")]
    f12_mj26 = ok[(ok["feeder_id"] == "F12") & (ok["ts_pkt"] >= "2026-03-01") & (ok["ts_pkt"] < "2026-07-01")]
    f40_mj26 = ok[(ok["feeder_id"] == "F40") & (ok["ts_pkt"] >= "2026-03-01") & (ok["ts_pkt"] < "2026-07-01")]
    print(f"  F12 Mar-Jun 2025: mean={f12_mj25['load'].mean():.3f}, med={f12_mj25['load'].median():.3f}")
    print(f"  F12 Mar-Jun 2026: mean={f12_mj26['load'].mean():.3f}, med={f12_mj26['load'].median():.3f} (ratio={f12_mj26['load'].mean()/f12_mj25['load'].mean():.3f})")
    print(f"  F40 Mar-Jun 2026: mean={f40_mj26['load'].mean():.3f}, med={f40_mj26['load'].median():.3f}")
    print(f"  F12+F40 Mar-Jun 2026 mean sum = {f12_mj26['load'].mean() + f40_mj26['load'].mean():.3f} vs F12 Mar-Jun 2025 mean = {f12_mj25['load'].mean():.3f}")
    # Check F12 diurnal curve Mar-Jun 2025 vs Mar-Jun 2026
    d25 = f12_mj25.groupby(f12_mj25["ts_pkt"].dt.hour)["load"].mean()
    d26 = f12_mj26.groupby(f12_mj26["ts_pkt"].dt.hour)["load"].mean()
    print(f"  F12 diurnal ratio (2026/2025) by hour (0,6,12,15,18,20,22): { {h: round(d26[h]/d25[h], 3) for h in [0,6,12,15,18,20,22]} }")

    # Also check ALL 40 feeders Mar-Jun 2026 vs Mar-Jun 2025 mean load ratio!
    print("\nYear-over-Year (Mar-Jun 2026 / Mar-Jun 2025) mean non-zero load ratio across ALL feeders:")
    yoy = []
    for fid in sorted(cap_map.keys()):
        a = ok[(ok["feeder_id"] == fid) & (ok["ts_pkt"] >= "2025-03-01") & (ok["ts_pkt"] < "2025-07-01")]["load"].mean()
        b = ok[(ok["feeder_id"] == fid) & (ok["ts_pkt"] >= "2026-03-01") & (ok["ts_pkt"] < "2026-07-01")]["load"].mean()
        r = b / a if pd.notna(a) and a > 0 else np.nan
        yoy.append({"fid": fid, "cat": cat_map[fid], "gs": gs_map[fid], "mj25": round(a, 3) if pd.notna(a) else np.nan, "mj26": round(b, 3), "ratio_26_25": round(r, 3) if pd.notna(r) else np.nan})
    yoy_df = pd.DataFrame(yoy)
    print("  Summary of YoY ratio (excl F40):", yoy_df["ratio_26_25"].describe().round(3).to_dict())
    print("  Outliers (ratio < 0.90 or > 1.12):")
    print(yoy_df[(yoy_df["ratio_26_25"] < 0.90) | (yoy_df["ratio_26_25"] > 1.12) | (yoy_df["fid"] == "F40")].to_string(index=False))

    # ------------------------------------------------------------------
    # 5.4 Flatline / Stuck Meter Deep-Dive (Voltage, Shedding Overlap, Test End-of-Window)
    # ------------------------------------------------------------------
    header("5.4 Flatline / Stuck Meter Deep-Dive", 2)
    for name, df, grp_cols in [("TRAIN", tr_fixed, ["feeder_id"]), ("TEST", te_m, ["window_id", "feeder_id"])]:
        run_counts = {}
        volt_same_pct = []
        end_of_win_stuck = []
        total_stuck_hrs_ge3 = 0
        for keys, g in df.groupby(grp_cols):
            loads = g["load"].values
            volts = g["voltage_kv"].values
            ts = g["ts_pkt"].values
            run_start = 0
            for i in range(1, len(loads) + 1):
                same = (
                    i < len(loads)
                    and loads[i] == loads[i - 1]
                    and loads[i] > 0.01
                    and (ts[i] - ts[i - 1]) == np.timedelta64(1, "h")
                )
                if not same:
                    rl = i - run_start
                    if rl >= 2 and loads[run_start] > 0.01:
                        run_counts[rl] = run_counts.get(rl, 0) + 1
                        if rl >= 3:
                            total_stuck_hrs_ge3 += rl
                            v_same = np.all(volts[run_start:i] == volts[run_start])
                            volt_same_pct.append(v_same)
                            if name == "TEST" and i == len(loads):
                                end_of_win_stuck.append((keys, str(pd.Timestamp(ts[run_start]))[:16], str(pd.Timestamp(ts[i - 1]))[:16], rl, round(float(loads[run_start]), 3)))
                    run_start = i
        print(f"[{name}] Non-zero identical-load consecutive run counts (len 2..10): { {k: run_counts.get(k, 0) for k in range(2, 11)} }")
        print(f"  Total runs len>=3: {sum(v for k, v in run_counts.items() if k >= 3)} | total hours in len>=3 runs: {total_stuck_hrs_ge3} ({100*total_stuck_hrs_ge3/len(df):.3f}%)")
        print(f"  Fraction of len>=3 runs where voltage_kv is ALSO 100% identical: {100*np.mean(volt_same_pct):.2f}%")
        if name == "TEST":
            print(f"  TEST runs extending right up to the FINAL hour of the 7-day history window: {len(end_of_win_stuck)}")
            for e in end_of_win_stuck:
                print(f"    {e}")

    # Check if the 1.27% non-zero shedding hours in train are explained by stuck meters!
    tr_s = parse_shedding_dates(dfs["train/shedding_log.csv"])
    # Fix midnight wraparound: if end_hr == 0 and start_hr > 0 -> end_hr = 24
    tr_s.loc[(tr_s["end_hr"] == 0) & (tr_s["start_hr"] > 0), "end_hr"] = 24.0
    tr_s["duration_hr"] = tr_s["end_hr"] - tr_s["start_hr"]
    int_shed = tr_s[(tr_s["start_hr"] % 1 == 0) & (tr_s["end_hr"] % 1 == 0)]
    shed_set = set()
    for r in int_shed.itertuples():
        for h in range(int(r.start_hr), int(r.end_hr)):
            shed_set.add((r.feeder_id, r.parsed_date + pd.Timedelta(hours=h)))

    # Mark stuck hours in tr_fixed (run_len >= 3)
    tr_fixed["is_stuck"] = False
    for fid, g in tr_fixed.groupby("feeder_id"):
        idx = g.index.values
        loads = g["load"].values
        ts = g["ts_pkt"].values
        rs = 0
        for i in range(1, len(loads) + 1):
            same = i < len(loads) and loads[i] == loads[i - 1] and loads[i] > 0.01 and (ts[i] - ts[i - 1]) == np.timedelta64(1, "h")
            if not same:
                if (i - rs) >= 3 and loads[rs] > 0.01:
                    tr_fixed.loc[idx[rs:i], "is_stuck"] = True
                rs = i

    tr_fixed["in_int_shed"] = [x in shed_set for x in zip(tr_fixed["feeder_id"], tr_fixed["ts_pkt"])]
    nz_in_shed = tr_fixed[tr_fixed["in_int_shed"] & (tr_fixed["load"] > 0.05)]
    print(f"\nTRAIN integer shedding hours total={tr_fixed['in_int_shed'].sum()}, with load>0.05={len(nz_in_shed)} ({100*len(nz_in_shed)/tr_fixed['in_int_shed'].sum():.2f}%)")
    print(f"  Of those {len(nz_in_shed)} non-zero shedding hours, how many are flagged is_stuck (len>=3)? {nz_in_shed['is_stuck'].sum()} ({100*nz_in_shed['is_stuck'].mean():.1f}%)")
    if (~nz_in_shed["is_stuck"]).any():
        print("  Sample non-stuck, non-zero shedding hours:")
        print(nz_in_shed[~nz_in_shed["is_stuck"]][["feeder_id", "ts_pkt", "load", "voltage_kv"]].head(8).to_string(index=False))

    # ------------------------------------------------------------------
    # 5.5 Zero-Load Accounting & Never-Shed Feeders
    # ------------------------------------------------------------------
    header("5.5 Zero-Load Accounting, Voltage==0 Check & Never-Shed Feeders", 2)
    zero_l = tr_fixed["load"] == 0
    zero_v = tr_fixed["voltage_kv"] == 0
    print(f"TRAIN (load == 0) exactly matches (voltage_kv == 0): {(zero_l == zero_v).all()} (count={zero_l.sum()})")
    print(f"TEST  (load == 0) exactly matches (voltage_kv == 0): {((te_m['load'] == 0) == (te_m['voltage_kv'] == 0)).all()} (count={(te_m['load']==0).sum()})")

    # Check which feeders NEVER appear in shedding_log
    tr_shed_fids = set(dfs["train/shedding_log.csv"]["feeder_id"].unique())
    te_shed_fids = set(dfs["test/shedding_log.csv"]["feeder_id"].unique())
    never_shed = sorted(set(feeders["feeder_id"]) - tr_shed_fids)
    print(f"Feeders NEVER in train/shedding_log ({len(never_shed)}): {never_shed}")
    print(f"Feeders NEVER in test/shedding_log  ({len(set(feeders['feeder_id'])-te_shed_fids)}): {sorted(set(feeders['feeder_id'])-te_shed_fids)}")
    print(feeders[feeders["feeder_id"].isin(never_shed)][["feeder_id", "grid_station", "category", "critical", "loss_band", "priority_weight"]].to_string(index=False))

    # Check ALL negative-duration shedding_log rows (verify ONLY end_time=='00:00')
    for name, key in [("TRAIN", "train/shedding_log.csv"), ("TEST", "test/shedding_log.csv")]:
        sp = parse_shedding_dates(dfs[key])
        neg = sp[sp["duration_hr"] < 0]
        print(f"[{name}] shedding_log rows with end_time < start_time: {len(neg)} | unique (start_time, end_time): {neg.groupby(['start_time', 'end_time']).size().to_dict()}")

    # Check unexplained zero-load hours (not in shedding_log and not in trip_log!)
    all_shed_or_trip = set(shed_set)
    # Also add half-hour shedding (both floor and floor+1 just in case)
    for r in tr_s.itertuples():
        h0 = int(np.floor(r.start_hr))
        h1 = int(np.ceil(r.end_hr))
        for h in range(h0, h1):
            all_shed_or_trip.add((r.feeder_id, r.parsed_date + pd.Timedelta(hours=h)))
    tr_t = dfs["train/trip_log.csv"].copy()
    tr_t["t0"] = pd.to_datetime(tr_t["trip_time"])
    tr_t["t1"] = pd.to_datetime(tr_t["restored_time"])
    for r in tr_t.itertuples():
        cur = r.t0.floor("h")
        while cur <= r.t1.floor("h"):
            all_shed_or_trip.add((r.feeder_id, cur))
            cur += pd.Timedelta(hours=1)
    tr_fixed["in_any_outage"] = [x in all_shed_or_trip for x in zip(tr_fixed["feeder_id"], tr_fixed["ts_pkt"])]
    unexp_zero = tr_fixed[(tr_fixed["load"] == 0) & (~tr_fixed["in_any_outage"])].copy()
    lb_map = feeders.set_index("feeder_id")["loss_band"].to_dict()
    cr_map = feeders.set_index("feeder_id")["critical"].to_dict()
    print(f"TRAIN zero-load hours OUTSIDE shedding_log + trip_log: {len(unexp_zero)} / {zero_l.sum()} ({100*len(unexp_zero)/zero_l.sum():.2f}%)")
    if len(unexp_zero) > 0:
        unexp_zero["loss_band"] = unexp_zero["feeder_id"].map(lb_map)
        unexp_zero["critical"] = unexp_zero["feeder_id"].map(cr_map)
        print("  By loss_band:", unexp_zero["loss_band"].value_counts().sort_index().to_dict())
        print("  By critical :", unexp_zero["critical"].value_counts().to_dict())
        print("  Top feeders :", unexp_zero["feeder_id"].value_counts().head(10).to_dict())

    # ------------------------------------------------------------------
    # 5.6 Weather Forecast Jump & Calendar Holidays in Test History
    # ------------------------------------------------------------------
    header("5.6 Weather Forecast Boundary & Test History Calendar Events", 2)
    tw = dfs["test/weather.csv"].copy()
    tw["dt"] = pd.to_datetime(tw["ts_local"])
    jumps = []
    for wid, g in tw.groupby("window_id"):
        g = g.sort_values("dt")
        h23 = g[g["source"] == "observed"].iloc[-1]
        h00 = g[g["source"] == "forecast"].iloc[0]
        jumps.append({
            "wid": wid,
            "obs_23_temp": h23["temp_c"],
            "fc_00_temp": h00["temp_c"],
            "d_temp": round(h00["temp_c"] - h23["temp_c"], 2),
            "obs_23_hum": h23["humidity"],
            "fc_00_hum": h00["humidity"],
            "d_hum": round(h00["humidity"] - h23["humidity"], 2),
        })
    jdf = pd.DataFrame(jumps)
    print("Observed (day 7 23:00) -> Forecast (day 8 00:00) jumps in test/weather.csv:")
    print(f"  d_temp: mean={jdf['d_temp'].mean():.2f}, std={jdf['d_temp'].std():.2f}, min={jdf['d_temp'].min():.2f}, max={jdf['d_temp'].max():.2f}")
    print(f"  d_hum : mean={jdf['d_hum'].mean():.2f}, std={jdf['d_hum'].std():.2f}, min={jdf['d_hum'].min():.2f}, max={jdf['d_hum'].max():.2f}")

    # Compare with normal 23:00 -> 00:00 jump in train weather!
    trw = dfs["train/weather.csv"].copy()
    trw["dt"] = pd.to_datetime(trw["ts_local"])
    trw = trw.sort_values("dt")
    trw["d_temp"] = trw["temp_c"].diff()
    trw["d_hum"] = trw["humidity"].diff()
    m00 = trw[trw["dt"].dt.hour == 0]
    print(f"  TRAIN observed 23:00->00:00 baseline: d_temp mean={m00['d_temp'].mean():.2f} (std={m00['d_temp'].std():.2f}), d_hum mean={m00['d_hum'].mean():.2f} (std={m00['d_hum'].std():.2f})")

    # Check calendar holidays inside test 7-day history windows
    cal_hol = set(cal[cal["is_holiday"] == 1]["date"])
    cal_ram = set(cal[cal["ramadan"] == 1]["date"])
    tw["date"] = tw["dt"].dt.strftime("%Y-%m-%d")
    hol_in_test = tw[tw["date"].isin(cal_hol)][["window_id", "date", "source"]].drop_duplicates()
    print(f"\nCalendar holidays appearing in TEST windows (history or target): {len(hol_in_test)}")
    if len(hol_in_test) > 0:
        print(hol_in_test.to_string(index=False))
    print(f"Calendar Ramadan days appearing in TEST windows: {tw['date'].isin(cal_ram).sum()}")

    # ------------------------------------------------------------------
    # 5.7 CLPU Re-Check on Clean (kW-fixed, flatline-removed, holiday-excluded) Data
    # ------------------------------------------------------------------
    header("5.7 Clean CLPU Check by Duration k and by Feeder Category", 2)
    m_cl = tr_fixed[~tr_fixed["is_stuck"]].set_index(["feeder_id", "ts_pkt"])["load"]
    clpu_rows = []
    for r in int_shed.itertuples():
        k = int(r.duration_hr)
        fid = r.feeder_id
        t_end = r.parsed_date + pd.Timedelta(hours=int(r.end_hr))
        v_shed = m_cl.get((fid, t_end - pd.Timedelta(hours=1)), np.nan)
        if pd.isna(v_shed) or v_shed > 0.05:
            continue
        if (fid, t_end) in shed_set:
            continue
        v_h0 = m_cl.get((fid, t_end), np.nan)
        if pd.isna(v_h0) or v_h0 <= 0.1:
            continue
        bvals = []
        for d_off in [-7, 7]:  # EXACT same day-of-week!
            t_ref = t_end + pd.Timedelta(days=d_off)
            if (fid, t_ref) not in all_shed_or_trip and (fid, t_ref - pd.Timedelta(hours=1)) not in all_shed_or_trip:
                bv = m_cl.get((fid, t_ref), np.nan)
                if pd.notna(bv) and bv > 0.2:
                    bvals.append(bv)
        if bvals:
            clpu_rows.append({"k": k, "cat": cat_map[fid], "r_h0": v_h0 / np.mean(bvals)})
    cdf = pd.DataFrame(clpu_rows)
    print("Clean same-day-of-week (+/-7d) CLPU ratio by k:")
    print(cdf.groupby("k")["r_h0"].agg(["count", "median", "mean"]).round(4).to_string())
    print("\nClean same-day-of-week CLPU ratio by (category, k):")
    print(cdf.groupby(["cat", "k"])["r_h0"].agg(["count", "median", "mean"]).round(4).to_string())


def main() -> None:
    deep_only = "--deep-only" in sys.argv
    print("# TECHNOVERSE 5.0 'FEEDER-24' — FORENSIC DATA DIAGNOSTIC REPORT")
    print(f"Data directory: {DATA_DIR}")

    csv_files = sorted(DATA_DIR.rglob("*.csv"))
    dfs: Dict[str, pd.DataFrame] = {}
    for p in csv_files:
        rel = p.relative_to(DATA_DIR).as_posix()
        dfs[rel] = pd.read_csv(p)

    if not deep_only:
        section_1_schemas(dfs)
        section_2_timezone(dfs)
        section_3_complaints_leakage(dfs)
        section_4_anomalies(dfs)
    section_5_deep_dive(dfs)

    print("\n" + "=" * 100)
    print("FORENSIC INSPECTION COMPLETE.")
    print("=" * 100)


if __name__ == "__main__":
    main()
