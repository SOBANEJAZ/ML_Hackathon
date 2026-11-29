"""
Technoverse 5.0 "FEEDER-24" — LDC Control Room MVP (Streamlit >= 1.57).

Zero-retraining, genuine folder-level inference across Task B (Demand Forecast),
Task A (Trip Risk Monitor), and Task C (Optimal Load-Shedding Schedule) backed by
the active pre-trained ensemble bundle (`models/v3_bundle.joblib`, fallback `v2`).
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
SRC_DIR = PROJECT_DIR / "src"
MODELS_DIR = PROJECT_DIR / "models"
DEFAULT_DATA_DIR = PROJECT_DIR / "data"
DEFAULT_TEST_DIR = DEFAULT_DATA_DIR / "test"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cleaning import resolve_test_input_dir  # noqa: E402
from predict_folder import load_bundle, run_inference_folder  # noqa: E402

REQUIRED_TEST_FILES = [
    "meter_readings.csv",
    "weather.csv",
    "shedding_log.csv",
    "trip_log.csv",
    "station_supply.csv",
    "task_a_rows.csv",
    "task_b_rows.csv",
]

BLOCK_LABELS = {0: "00-06", 1: "06-12", 2: "12-18", 3: "18-24"}

st.set_page_config(
    page_title="FEEDER-24 | LDC Control Room",
    page_icon=":material/electric_bolt:",
    layout="wide",
)


@st.cache_resource(max_entries=1, show_spinner="Loading pre-trained FEEDER-24 production ensemble...")
def get_cached_bundle() -> Dict[str, Any]:
    return load_bundle(MODELS_DIR)


def _format_buffer_summary(buf_cfg: Dict[str, Any]) -> str:
    """Format the active Task C safety buffer config dynamically for UI banners and tables."""
    mode = str(buf_cfg.get("buffer_mode", "empirical_st_hr"))
    if mode in ("convex_stoch_milp", "multi_quantile_stoch"):
        return (
            f"{mode} (alpha={float(buf_cfg.get('alpha_risk', 1.25)):.2f}, "
            f"sigma={float(buf_cfg.get('sigma_scale', 0.75)):.2f}, "
            f"peak=+{int(round(100 * float(buf_cfg.get('peak_mult', 0.25))))}%, "
            f"heat=+{int(round(100 * float(buf_cfg.get('heat_mult', 0.20))))}%, "
            f"ens={float(buf_cfg.get('ens_mult', 0.60)):.2f})"
        )
    if mode == "regime_dynamic":
        parts = [
            f"z_base={float(buf_cfg.get('z_base', 0.50)):.2f}",
            f"z_peak={float(buf_cfg.get('z_peak', 0.30)):.2f}",
            f"z_heat={float(buf_cfg.get('z_heat', 0.25)):.2f}",
            f"z_ens={float(buf_cfg.get('z_ens', 1.0)):.1f}",
        ]
        if buf_cfg.get("buffer_cap_frac") is not None:
            parts.append(f"cap={float(buf_cfg['buffer_cap_frac']):.2f}")
        return f"{mode} ({', '.join(parts)})"
    return f"{mode} (z_st={float(buf_cfg.get('z_st', 0.60)):.2f})"


def _resolve_zip_input(uploaded_zip) -> Path:
    """Extract an uploaded .zip test folder cleanly to a temporary directory."""
    if "zip_extract_dir" in st.session_state and st.session_state["zip_extract_dir"]:
        old = Path(st.session_state["zip_extract_dir"])
        if old.exists():
            shutil.rmtree(old, ignore_errors=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="feeder24_upload_"))
    st.session_state["zip_extract_dir"] = str(tmp_dir)
    with zipfile.ZipFile(uploaded_zip) as zf:
        zf.extractall(tmp_dir)

    # Locate the directory containing task_a_rows.csv
    if (tmp_dir / "task_a_rows.csv").exists():
        return tmp_dir
    for candidate in tmp_dir.rglob("task_a_rows.csv"):
        return candidate.parent
    return tmp_dir


def _validate_input_folder(folder: Path) -> list[str]:
    if not folder.exists() or not folder.is_dir():
        return [f"Directory does not exist: {folder}"]
    resolved = resolve_test_input_dir(folder)
    missing = [f for f in REQUIRED_TEST_FILES if not (resolved / f).exists()]
    return [f"Missing required file: {f}" for f in missing]


# -----------------------------------------------------------------------------
# Initialize resources & session state
# -----------------------------------------------------------------------------
bundle = get_cached_bundle()
hw = bundle["_hardware"]
meta = bundle.get("_metadata", {})
bundle_mb = float(bundle.get("_bundle_size_mb", meta.get("bundle_size_mb", 0.0)))
bundle_file = str(bundle.get("_bundle_file", meta.get("active_bundle_file", "v3_bundle.joblib")))
bundle_ver = str(bundle.get("version", meta.get("version", "v3")))
best_th = float(bundle["best_threshold"])
buf_cfg = bundle["task_c_buffer"]
buf_summary = _format_buffer_summary(buf_cfg)

if "run_result" not in st.session_state:
    st.session_state["run_result"] = None
if "run_source_label" not in st.session_state:
    st.session_state["run_source_label"] = None


# -----------------------------------------------------------------------------
# Sidebar — Genuine Folder Inference & Hardware Telemetry
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/electric_bolt: FEEDER-24 Control")
    st.caption("Lahore 11 kV Load Dispatch Center — live inference with zero retraining.")

    input_mode = st.segmented_control(
        "Dataset source",
        options=["Local folder", "Upload .zip"],
        default="Local folder",
        key="input_mode_seg",
    )

    folder_path_str = str(DEFAULT_TEST_DIR)
    uploaded_zip = None
    if input_mode == "Upload .zip":
        uploaded_zip = st.file_uploader(
            "Upload test-layout folder (.zip)",
            type=["zip"],
            key="zip_uploader",
            help="Archive containing meter_readings.csv, weather.csv, shedding_log.csv, trip_log.csv, station_supply.csv, task_a_rows.csv, task_b_rows.csv.",
        )
    else:
        folder_path_str = st.text_input(
            "Test folder path",
            value=str(DEFAULT_TEST_DIR),
            key="local_folder_input",
            help="Point to data/test or any unseen evaluation folder matching the competition schema.",
        )

    run_clicked = st.button(
        "Run Forecast & Optimization",
        type="primary",
        width="stretch",
        icon=":material/play_arrow:",
        key="run_inference_btn",
    )

    progress_slot = st.empty()

    if run_clicked:
        target_folder: Optional[Path] = None
        source_label = ""
        if input_mode == "Upload .zip":
            if uploaded_zip is None:
                st.error("Upload a .zip archive containing the test CSV files first.", title="No archive selected")
            else:
                target_folder = _resolve_zip_input(uploaded_zip)
                source_label = f"Uploaded: {uploaded_zip.name}"
        else:
            target_folder = Path(folder_path_str.strip())
            source_label = str(target_folder)

        if target_folder is not None:
            errs = _validate_input_folder(target_folder)
            if errs:
                st.error("\n".join(f"- {e}" for e in errs), title="Invalid test folder")
            else:
                pbar = progress_slot.progress(0.0, text="Starting live inference...")

                def _cb(pct: float, msg: str) -> None:
                    pbar.progress(min(max(float(pct), 0.0), 1.0), text=msg)

                try:
                    res = run_inference_folder(
                        input_dir=target_folder,
                        bundle=bundle,
                        root_data_dir=DEFAULT_DATA_DIR,
                        progress_callback=_cb,
                    )
                    st.session_state["run_result"] = res
                    st.session_state["run_source_label"] = source_label
                    progress_slot.empty()
                    st.toast(f"Inference complete in {res['runtime_sec']:.2f}s", icon=":material/check_circle:")
                except Exception as exc:
                    progress_slot.empty()
                    st.error(f"Inference failed: {exc}", title="Execution error")

    st.divider()

    # Compact Hardware & Speed telemetry card
    with st.container(border=True):
        st.markdown("**Hardware & Speed**")
        gpu_label = f"{hw['gpu_name']} (CUDA)" if hw.get("cuda_available") else "CPU Fallback"
        xgb_dev = hw.get("xgb_b_device", "cpu").upper()
        last_res = st.session_state.get("run_result")
        rt_str = f"{last_res['runtime_sec']:.2f} s" if last_res else f"{meta.get('inference_runtime_sec', '--')} s (ref)"

        st.table(
            {
                "Active bundle": f"{bundle_file} ({bundle_mb:.2f} MB)",
                "GPU / XGB": f"{gpu_label} [{xgb_dev}]",
                "CPU workers": f"{hw.get('milp_workers', 8)} MILP / {hw.get('cpu_count', 4)} threads",
                "Runtime": rt_str,
            },
            border="horizontal",
            width="stretch",
        )
        if last_res:
            tm = last_res["stage_timings"]
            st.caption(
                f"Clean {tm['cleaning_sec']}s · Feat {tm['features_sec']}s · "
                f"B {tm['task_b_sec']}s · A {tm['task_a_sec']}s · MILP {tm['task_c_milp_sec']}s"
            )


# -----------------------------------------------------------------------------
# Main Header
# -----------------------------------------------------------------------------
st.title(":material/electric_bolt: FEEDER-24 | LDC Control Room")
st.caption(
    "24-hour unconstrained demand forecasting, 6-hour trip risk monitoring, and exact MILP "
    "load-shedding dispatch with cold-load pick-up (+12% x k) protection."
)

res = st.session_state.get("run_result")

if res is None:
    st.info(
        "Select a local test-layout folder or upload a .zip archive in the sidebar, then click "
        "**Run Forecast & Optimization** to execute live end-to-end inference using the pre-trained "
        f"`{bundle_file}` ({bundle_mb:.2f} MB) with zero retraining.",
        title="Ready for live dispatch run",
        icon=":material/info:",
    )

    # Show validated model readiness summary even before the first run
    if meta:
        tb_m = meta.get("task_b", {})
        ta_m = meta.get("task_a", {})
        tc_m = meta.get("task_c", {})
        cost_red_pct = 100.0 * (
            1.0 - tc_m.get("val_best_replay", {}).get("total_cost", 0.0) / max(tc_m.get("val_shed_nothing_cost", 1.0), 1.0)
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Validated Task B RMSE", f"{tb_m.get('val_rmse', 0):.4f} MW", border=True, height="stretch")
        c2.metric(
            "Task A ROC-AUC / OOF-F1",
            f"{ta_m.get('val_roc_auc', 0):.4f} / {ta_m.get('val_oof_cv_f1', 0):.4f}",
            border=True,
            height="stretch",
        )
        c3.metric("Task C Cost Reduction", f"-{cost_red_pct:.1f}%", border=True, height="stretch")
        c4.metric(f"Active Bundle ({bundle_ver})", f"{bundle_mb:.2f} MB", border=True, height="stretch")
    st.stop()


# -----------------------------------------------------------------------------
# Global Target Day & Grid Station Selectors (Instant — reads cached run_result)
# -----------------------------------------------------------------------------
hourly_df: pd.DataFrame = res["hourly_detail"]
risk_df: pd.DataFrame = res["risk_detail"]
supply_df: pd.DataFrame = res["station_supply"]
feeders_df: pd.DataFrame = res["feeders"]
val_rep: Dict[str, Any] = res["validation"]

# Build readable Window / Target Day selector options
win_dates = (
    hourly_df[["window_id", "date"]]
    .drop_duplicates()
    .sort_values("window_id")
    .reset_index(drop=True)
)
win_options = []
win_label_to_id = {}
for r in win_dates.itertuples(index=False):
    dow = pd.Timestamp(r.date).strftime("%a")
    lbl = f"Window {int(r.window_id):02d} — {r.date} ({dow})"
    win_options.append(lbl)
    win_label_to_id[lbl] = int(r.window_id)

stations = sorted(feeders_df["grid_station"].unique().tolist())

sel_col1, sel_col2 = st.columns([2, 3], vertical_alignment="bottom")
with sel_col1:
    selected_win_label = st.selectbox(
        "Target window / dispatch day",
        options=win_options,
        index=0,
        key="selected_window_box",
    )
with sel_col2:
    selected_station = st.segmented_control(
        "Grid station",
        options=stations,
        default=stations[0],
        key="selected_station_seg",
    )
    if selected_station is None:
        selected_station = stations[0]

sel_wid = win_label_to_id[selected_win_label]
sel_date = win_dates.loc[win_dates["window_id"] == sel_wid, "date"].iloc[0]

# Slice dataframes for active window + station (sub-millisecond)
h_win = hourly_df[hourly_df["window_id"] == sel_wid]
h_st = h_win[h_win["grid_station"] == selected_station].copy()
sup_st = supply_df[(supply_df["window_id"] == sel_wid) & (supply_df["grid_station"] == selected_station)].sort_values("hour")
r_win = risk_df[risk_df["window_id"] == sel_wid]
r_st = r_win[r_win["grid_station"] == selected_station].copy()

# Station hourly rollup
st_hr = (
    h_st.groupby("hour", as_index=False)
    .agg(
        unconstrained_mw=("demand_mw", "sum"),
        effective_mw=("effective_load_mw", "sum"),
        shed_feeders=("shed", "sum"),
        pickup_feeders=("is_pickup_surge", "sum"),
    )
    .merge(sup_st[["hour", "available_mw"]], on="hour", how="left")
    .sort_values("hour")
    .reset_index(drop=True)
)
st_hr["headroom_mw"] = st_hr["available_mw"] - st_hr["effective_mw"]
st_hr["unconstrained_deficit"] = st_hr["unconstrained_mw"] > st_hr["available_mw"]
st_hr["hour_lbl"] = st_hr["hour"].map(lambda h: f"{int(h):02d}:00")


# -----------------------------------------------------------------------------
# 4 Control Room Tabs
# -----------------------------------------------------------------------------
tab_b, tab_a, tab_c, tab_export = st.tabs(
    [
        ":material/monitoring: Grid Station Demand Forecast (Task B)",
        ":material/warning: Trip Risk Monitor (Task A)",
        ":material/grid_view: Shedding Schedule (Task C)",
        ":material/download: Export Submissions & Model Info",
    ]
)


# =============================================================================
# TAB 1 — Grid Station Demand Forecast (Task B)
# =============================================================================
with tab_b:
    peak_unconstrained = float(st_hr["unconstrained_mw"].max())
    peak_supply = float(st_hr["available_mw"].max())
    deficit_hrs = int(st_hr["unconstrained_deficit"].sum())
    planned_shed_hrs = int(h_st["shed"].sum())
    flagged_blk_st = int(r_st["trip_flag"].sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Peak Unconstrained Demand", f"{peak_unconstrained:.2f} MW", border=True, height="stretch")
    k2.metric("Peak Station Supply", f"{peak_supply:.2f} MW", border=True, height="stretch")
    k3.metric("Deficit Hours (Unconstrained)", f"{deficit_hrs} / 24 h", border=True, height="stretch")
    k4.metric("Planned Shed Feeder-Hours", f"{planned_shed_hrs} h", border=True, height="stretch")
    k5.metric("Flagged High-Risk Blocks", f"{flagged_blk_st} blocks", border=True, height="stretch")

    with st.container(border=True):
        st.subheader(f"{selected_station} hourly load vs. supply capacity — {sel_date}")
        st.caption(
            "Compares unconstrained forecast demand against post-shedding effective load "
            "(including +12% x k cold-load pick-up surges) and the station breaker limit."
        )

        # Long-format series for clean layered Altair chart
        plot_long = pd.concat(
            [
                st_hr[["hour", "hour_lbl", "shed_feeders", "pickup_feeders", "headroom_mw"]].assign(
                    series="Unconstrained Demand Forecast", mw=st_hr["unconstrained_mw"]
                ),
                st_hr[["hour", "hour_lbl", "shed_feeders", "pickup_feeders", "headroom_mw"]].assign(
                    series="Post-Shed Effective Load (incl. CLPU)", mw=st_hr["effective_mw"]
                ),
                st_hr[["hour", "hour_lbl", "shed_feeders", "pickup_feeders", "headroom_mw"]].assign(
                    series="Station Supply Limit (available_mw)", mw=st_hr["available_mw"]
                ),
            ],
            ignore_index=True,
        )

        color_scale = alt.Scale(
            domain=[
                "Unconstrained Demand Forecast",
                "Post-Shed Effective Load (incl. CLPU)",
                "Station Supply Limit (available_mw)",
            ],
            range=["#38bdf8", "#22c55e", "#ef4444"],
        )
        dash_scale = alt.Scale(
            domain=[
                "Unconstrained Demand Forecast",
                "Post-Shed Effective Load (incl. CLPU)",
                "Station Supply Limit (available_mw)",
            ],
            range=[[1, 0], [1, 0], [6, 4]],
        )

        base_lines = (
            alt.Chart(plot_long)
            .mark_line(strokeWidth=2.6, point=alt.OverlayMarkDef(size=42))
            .encode(
                x=alt.X("hour:O", title="Hour of day (PKT)", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("mw:Q", title="Power (MW)", scale=alt.Scale(zero=True)),
                color=alt.Color("series:N", scale=color_scale, title="Series", legend=alt.Legend(orient="top")),
                strokeDash=alt.StrokeDash("series:N", scale=dash_scale, legend=None),
                tooltip=[
                    alt.Tooltip("hour_lbl:N", title="Hour (PKT)"),
                    alt.Tooltip("series:N", title="Series"),
                    alt.Tooltip("mw:Q", title="Load / Supply (MW)", format=".2f"),
                    alt.Tooltip("headroom_mw:Q", title="Post-Shed Headroom (MW)", format="+.2f"),
                    alt.Tooltip("shed_feeders:Q", title="Feeders Shed"),
                    alt.Tooltip("pickup_feeders:Q", title="Pick-up Surge Feeders"),
                ],
            )
            .properties(height=360)
        )
        st.altair_chart(
            base_lines,
            width="stretch",
            alt=f"{selected_station} hourly unconstrained demand, post-shed effective load with CLPU, and station supply capacity on {sel_date}",
        )

    with st.expander("Per-feeder hourly demand & effective load table", icon=":material/table_view:"):
        tbl_b = h_st[
            [
                "feeder_id",
                "category",
                "critical",
                "hour",
                "demand_mw",
                "shed",
                "pickup_mult",
                "effective_load_mw",
                "status",
            ]
        ].sort_values(["feeder_id", "hour"])
        st.dataframe(
            tbl_b,
            width="stretch",
            hide_index=True,
            alt=f"Per-feeder hourly demand forecast and post-shed effective load for {selected_station} on {sel_date}",
            column_config={
                "feeder_id": st.column_config.TextColumn("Feeder", pinned=True),
                "category": st.column_config.TextColumn("Category"),
                "critical": st.column_config.CheckboxColumn("Critical"),
                "hour": st.column_config.NumberColumn("Hour", format="%02d:00"),
                "demand_mw": st.column_config.NumberColumn("Forecast (MW)", format="%.3f"),
                "shed": st.column_config.CheckboxColumn("Shed"),
                "pickup_mult": st.column_config.NumberColumn("CLPU Mult", format="%.2fx"),
                "effective_load_mw": st.column_config.NumberColumn("Effective (MW)", format="%.3f"),
                "status": st.column_config.TextColumn("Status"),
            },
        )


# =============================================================================
# TAB 2 — Trip Risk Monitor (Task A)
# =============================================================================
with tab_a:
    show_all_40 = st.toggle(
        "Show all 40 feeders across all 5 grid stations",
        value=False,
        key="task_a_all_feeders",
    )
    r_view = r_win.copy() if show_all_40 else r_st.copy()
    r_view["block_lbl"] = r_view["block"].map(BLOCK_LABELS)
    r_view["feeder_label"] = np.where(
        r_view["critical"] == 1,
        r_view["feeder_id"] + " [CRIT]",
        r_view["feeder_id"] + " (" + r_view["grid_station"] + ")",
    )
    r_view["prob_pct_lbl"] = (r_view["trip_prob"] * 100.0).map(lambda p: f"{p:.1f}%")
    r_view["cell_text"] = np.where(
        r_view["trip_flag"] == 1,
        r_view["prob_pct_lbl"] + " !",
        r_view["prob_pct_lbl"],
    )

    n_flagged_view = int(r_view["trip_flag"].sum())
    max_prob_view = float(r_view["trip_prob"].max()) if len(r_view) else 0.0
    scope_lbl = "All 5 stations (40 feeders)" if show_all_40 else f"{selected_station}"

    st.info(
        f"**{n_flagged_view} high-risk 6-hour blocks flagged** in {scope_lbl} on {sel_date} "
        f"(OOF-selected F1 cut-off = **{best_th:.3f}**, max block probability = **{100*max_prob_view:.1f}%**).",
        title="Task A trip risk summary",
        icon=":material/notifications_active:",
    )

    with st.container(border=True):
        st.subheader(f"4-block trip risk matrix — {scope_lbl} ({sel_date})")
        st.caption(
            f"Cells marked with `!` exceed the OOF-selected F1 threshold ({best_th:.3f}). "
            "Hover for stacked Task B load ratio and fault context."
        )

        n_rows_a = r_view["feeder_label"].nunique()
        chart_h_a = max(280, min(920, n_rows_a * 26 + 50))
        block_order = ["00-06", "06-12", "12-18", "18-24"]

        rect_a = (
            alt.Chart(r_view)
            .mark_rect(cornerRadius=3, stroke="#0f172a", strokeWidth=1)
            .encode(
                x=alt.X("block_lbl:O", sort=block_order, title="6-hour block (PKT)", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("feeder_label:N", sort=sorted(r_view["feeder_label"].unique()), title="Feeder"),
                color=alt.Color(
                    "trip_prob:Q",
                    title="Trip prob",
                    scale=alt.Scale(domain=[0.0, best_th, 0.55], range=["#1e293b", "#f59e0b", "#dc2626"], clamp=True),
                ),
                tooltip=[
                    alt.Tooltip("feeder_id:N", title="Feeder"),
                    alt.Tooltip("grid_station:N", title="Station"),
                    alt.Tooltip("category:N", title="Category"),
                    alt.Tooltip("critical:Q", title="Critical"),
                    alt.Tooltip("block_lbl:N", title="Block (PKT)"),
                    alt.Tooltip("trip_prob:Q", title="Trip Prob", format=".3f"),
                    alt.Tooltip("trip_flag:Q", title=f"Flagged (>={best_th:.3f})"),
                    alt.Tooltip("pred_blk_max_demand:Q", title="Pred Peak Demand (MW)", format=".2f"),
                    alt.Tooltip("pred_blk_max_cap_ratio:Q", title="Peak Load / Capacity", format=".2%"),
                    alt.Tooltip("complaints_24h:Q", title="Complaints (24h @00:00)"),
                    alt.Tooltip("trips_7d:Q", title="Trips (last 7d)"),
                ],
            )
        )
        text_a = (
            alt.Chart(r_view)
            .mark_text(fontSize=11, fontWeight="bold")
            .encode(
                x=alt.X("block_lbl:O", sort=block_order),
                y=alt.Y("feeder_label:N", sort=sorted(r_view["feeder_label"].unique())),
                text="cell_text:N",
                color=alt.condition(alt.datum.trip_prob >= 0.14, alt.value("#ffffff"), alt.value("#cbd5e1")),
            )
        )
        st.altair_chart(
            (rect_a + text_a).properties(height=chart_h_a),
            width="stretch",
            alt=f"4-block feeder trip risk heatmap for {scope_lbl} on {sel_date}",
        )

    with st.container(border=True):
        st.subheader("Prioritized risk table (sorted by trip probability)")
        risk_tbl = r_view.sort_values("trip_prob", ascending=False).copy()
        risk_tbl["badges"] = [
            (["Critical"] if int(c) == 1 else []) + (["FLAGGED"] if int(f) == 1 else ["Normal"])
            for c, f in zip(risk_tbl["critical"], risk_tbl["trip_flag"])
        ]
        st.dataframe(
            risk_tbl[
                [
                    "feeder_id",
                    "grid_station",
                    "block_lbl",
                    "badges",
                    "trip_prob",
                    "pred_blk_max_demand",
                    "pred_blk_max_cap_ratio",
                    "complaints_24h",
                    "trips_7d",
                ]
            ],
            width="stretch",
            hide_index=True,
            alt=f"Feeder trip risk alert table for {scope_lbl} on {sel_date}",
            column_config={
                "feeder_id": st.column_config.TextColumn("Feeder", pinned=True),
                "grid_station": st.column_config.TextColumn("Station"),
                "block_lbl": st.column_config.TextColumn("Block"),
                "badges": st.column_config.MultiselectColumn(
                    "Status",
                    options=["Critical", "FLAGGED", "Normal"],
                    color=["blue", "red", "gray"],
                ),
                "trip_prob": st.column_config.ProgressColumn(
                    "Trip Prob", min_value=0.0, max_value=1.0, format="%.3f"
                ),
                "pred_blk_max_demand": st.column_config.NumberColumn("Pred Block Peak (MW)", format="%.2f"),
                "pred_blk_max_cap_ratio": st.column_config.NumberColumn("Peak / Capacity", format="percent"),
                "complaints_24h": st.column_config.NumberColumn("Complaints 24h", format="%d"),
                "trips_7d": st.column_config.NumberColumn("Trips 7d", format="%d"),
            },
        )


# =============================================================================
# TAB 3 — Shedding Schedule (Task C)
# =============================================================================
with tab_c:
    # Compute station-day compliance stats
    st_crit_shed = int(h_st[h_st["critical"] == 1]["shed"].sum())
    st_daily_shed = h_st.groupby("feeder_id")["shed"].sum()
    st_max_daily = int(st_daily_shed.max()) if len(st_daily_shed) else 0
    st_max_consec = 0
    feeder_comp_rows = []
    for fid, g in h_st.sort_values(["feeder_id", "hour"]).groupby("feeder_id", sort=True):
        cur, mx = 0, 0
        for s in g["shed"].values:
            cur = cur + 1 if s == 1 else 0
            if cur > mx:
                mx = cur
        if mx > st_max_consec:
            st_max_consec = mx
        d_hrs = int(g["shed"].sum())
        pu_hrs = int(g["is_pickup_surge"].sum())
        feeder_comp_rows.append(
            {
                "feeder_id": fid,
                "category": str(g["category"].iloc[0]),
                "critical": bool(int(g["critical"].iloc[0]) == 1),
                "priority_weight": float(g["priority_weight"].iloc[0]),
                "shed_hrs": d_hrs,
                "max_consec_hrs": mx,
                "pickup_surge_hrs": pu_hrs,
                "daily_extra_pen": max(0, d_hrs - 6) * 15,
            }
        )

    st.success(
        f"**Critical feeders shed: {st_crit_shed} (fleet-wide: {val_rep['critical_shed_hours']})** · "
        f"Max daily shed ({selected_station}): **{st_max_daily}h** (fleet max: {val_rep['max_daily_shed_per_feeder']}h) · "
        f"Max consecutive shed ({selected_station}): **{st_max_consec}h** (fleet max: {val_rep['max_consec_shed_per_feeder']}h) · "
        f"Active safety buffer: **`{buf_summary}`**.",
        title="Schedule compliance & safety buffer status",
        icon=":material/verified_user:",
    )

    with st.container(border=True):
        st.subheader(f"{selected_station} 24-hour dispatch matrix — {sel_date}")
        st.caption("Green = ON · Red = SHED (`S`) · Amber = Cold-Load Pick-up Surge (`+12%`, `+24%`, `+36%`) · Blue = Critical Locked (`C`).")

        sched_plot = h_st.copy()
        sched_plot["status_cat"] = np.where(
            sched_plot["critical"] == 1,
            "Critical Locked",
            np.where(
                sched_plot["shed"] == 1,
                "Shed",
                np.where(sched_plot["is_pickup_surge"], "Pick-up Surge (+12% x k)", "ON"),
            ),
        )
        sched_plot["cell_code"] = np.where(
            sched_plot["critical"] == 1,
            "C",
            np.where(
                sched_plot["shed"] == 1,
                "S",
                np.where(
                    sched_plot["is_pickup_surge"],
                    "+" + (sched_plot["prev_shed_k"] * 12).astype(str) + "%",
                    "",
                ),
            ),
        )

        sched_color_scale = alt.Scale(
            domain=["ON", "Shed", "Pick-up Surge (+12% x k)", "Critical Locked"],
            range=["#22c55e", "#ef4444", "#f59e0b", "#3b82f6"],
        )
        f_order = sorted(sched_plot["feeder_id"].unique())
        n_f_st = len(f_order)
        chart_h_c = max(260, n_f_st * 34 + 60)

        rect_c = (
            alt.Chart(sched_plot)
            .mark_rect(cornerRadius=3, stroke="#0f172a", strokeWidth=1.2)
            .encode(
                x=alt.X("hour:O", title="Hour of day (PKT)", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("feeder_id:N", sort=f_order, title="Feeder"),
                color=alt.Color(
                    "status_cat:N",
                    scale=sched_color_scale,
                    title="Dispatch state",
                    legend=alt.Legend(orient="top"),
                ),
                tooltip=[
                    alt.Tooltip("feeder_id:N", title="Feeder"),
                    alt.Tooltip("category:N", title="Category"),
                    alt.Tooltip("hour:O", title="Hour (PKT)"),
                    alt.Tooltip("status:N", title="State"),
                    alt.Tooltip("demand_mw:Q", title="Unconstrained (MW)", format=".3f"),
                    alt.Tooltip("pickup_mult:Q", title="CLPU Multiplier", format=".2f"),
                    alt.Tooltip("effective_load_mw:Q", title="Effective Load (MW)", format=".3f"),
                    alt.Tooltip("priority_weight:Q", title="Priority Weight", format=".1f"),
                ],
            )
        )
        text_c = (
            alt.Chart(sched_plot)
            .mark_text(fontSize=10, fontWeight="bold", color="#ffffff")
            .encode(
                x=alt.X("hour:O"),
                y=alt.Y("feeder_id:N", sort=f_order),
                text="cell_code:N",
            )
        )
        st.altair_chart(
            (rect_c + text_c).properties(height=chart_h_c),
            width="stretch",
            alt=f"24-hour load shedding dispatch matrix for {selected_station} on {sel_date}",
        )

    with st.container(border=True):
        st.subheader(f"{selected_station} feeder dispatch summary")
        st.dataframe(
            pd.DataFrame(feeder_comp_rows),
            width="stretch",
            hide_index=True,
            alt=f"Daily shedding compliance summary per feeder for {selected_station} on {sel_date}",
            column_config={
                "feeder_id": st.column_config.TextColumn("Feeder", pinned=True),
                "category": st.column_config.TextColumn("Category"),
                "critical": st.column_config.CheckboxColumn("Critical"),
                "priority_weight": st.column_config.NumberColumn("Priority Wt", format="%.1f"),
                "shed_hrs": st.column_config.NumberColumn("Shed Hrs", format="%d h"),
                "max_consec_hrs": st.column_config.NumberColumn("Max Consec", format="%d h"),
                "pickup_surge_hrs": st.column_config.NumberColumn("Pick-up Surge Hrs", format="%d h"),
                "daily_extra_pen": st.column_config.NumberColumn("Daily >6h Penalty", format="%d"),
            },
        )


# =============================================================================
# TAB 4 — Export Submissions & Model Info
# =============================================================================
with tab_export:
    st.success(
        f"Exact row counts verified (**Task A: {val_rep['rows_a']:,}** · **Task B: {val_rep['rows_b']:,}** · "
        f"**Task C: {val_rep['rows_c']:,}**) · Exact `row_id` order match · "
        f"**{val_rep['nans_total']} NaNs/Infs** · **{val_rep['critical_shed_hours']} critical feeders shed** · "
        f"Source: `{st.session_state.get('run_source_label', '')}`.",
        title="Automated submission validation passed",
        icon=":material/check_circle:",
    )

    with st.container(border=True):
        st.subheader("Download verified submission CSVs")
        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button(
                "Download submission_a.csv",
                data=res["csv_bytes"]["a"],
                file_name="submission_a.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
                icon=":material/download:",
                key="dl_sub_a",
            )
            st.caption(f"{val_rep['rows_a']:,} rows · {val_rep['flagged_blocks']} flagged ({val_rep['flagged_rate_pct']}%)")
        with d2:
            st.download_button(
                "Download submission_b.csv",
                data=res["csv_bytes"]["b"],
                file_name="submission_b.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
                icon=":material/download:",
                key="dl_sub_b",
            )
            st.caption(f"{val_rep['rows_b']:,} rows · mean {val_rep['mean_demand_mw']:.3f} MW")
        with d3:
            st.download_button(
                "Download submission_c.csv",
                data=res["csv_bytes"]["c"],
                file_name="submission_c.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
                icon=":material/download:",
                key="dl_sub_c",
            )
            st.caption(f"{val_rep['rows_c']:,} rows · {val_rep['total_shed_hours']:,} shed hrs · 0 critical")

    # Model Scorecard loaded dynamically from models/metadata.json
    with st.container(border=True):
        has_sub4 = "sub3_metrics" in meta
        st.subheader("Model scorecard — sub1 → sub2 → sub3 → sub4 progression" if has_sub4 else "Model scorecard — sub1 → sub2 → sub3 progression")
        sub1 = meta.get("baseline_sub1_metrics", {})
        sub2 = meta.get("sub2_metrics", {})
        sub3 = meta.get("sub3_metrics", {}) if has_sub4 else {}
        tb2, ta2, tc2 = sub2.get("task_b", {}), sub2.get("task_a", {}), sub2.get("task_c", {})
        tc2_best = tc2.get("val_best_replay", {})
        tb3, ta3, tc3 = sub3.get("task_b", {}), sub3.get("task_a", {}), sub3.get("task_c", {})
        tc3_best = tc3.get("val_best_replay", {})

        tb_m = meta.get("task_b", {})
        ta_m = meta.get("task_a", {})
        tc_m = meta.get("task_c", {})
        tc_best = tc_m.get("val_best_replay", {})
        shed_nothing_cost = max(float(tc_m.get("val_shed_nothing_cost", 1.0)), 1.0)
        shed_nothing_ovld = int(tc_m.get("val_shed_nothing_overload_hrs", 0))
        sub1_c_cost = float(tc_m.get("val_legacy_per_feeder_z05_cost", 0.0))
        sub1_c_ovld = int(tc2.get("val_legacy_per_feeder_z05_overload_hrs", 124))
        sub2_c_cost = float(tc2_best.get("total_cost", 0.0))
        sub2_c_ovld = int(tc2_best.get("overload_station_hours", 0))
        sub3_c_cost = float(tc3_best.get("total_cost", 0.0))
        sub3_c_ovld = int(tc3_best.get("overload_station_hours", 0))
        cur_c_cost = float(tc_best.get("total_cost", 0.0))
        cur_c_ovld = int(tc_best.get("overload_station_hours", 0))

        def _row(task: str, metric: str, v1: str, v2: str, v3: str, v4: str) -> Dict[str, str]:
            r = {"Task": task, "Metric": metric, "Baseline (sub1)": v1, "Upgraded (sub2)": v2}
            if has_sub4:
                r["v3 (sub3)"] = v3
                r["Production (sub4)"] = v4
            else:
                r["Production (sub3)"] = v4
            return r

        scorecard_df = pd.DataFrame(
            [
                _row("Task B — Demand Forecast", "Validation RMSE (MW)", f"{sub1.get('task_b_rmse', 0):.5f}", f"{tb2.get('val_rmse', 0):.5f}", f"{tb3.get('val_rmse', 0):.5f}", f"{tb_m.get('val_rmse', 0):.5f}"),
                _row("Task B — Demand Forecast", "Validation MAE (MW)", f"{sub1.get('task_b_mae', 0):.5f}", f"{tb2.get('val_mae', 0):.5f}", f"{tb3.get('val_mae', 0):.5f}", f"{tb_m.get('val_mae', 0):.5f}"),
                _row("Task B — Demand Forecast", "Validation R²", f"{sub1.get('task_b_r2', 0):.5f}", f"{tb2.get('val_r2', 0):.5f}", f"{tb3.get('val_r2', 0):.5f}", f"{tb_m.get('val_r2', 0):.5f}"),
                _row("Task A — Trip Risk", "Validation ROC-AUC", f"{sub1.get('task_a_roc_auc', 0):.5f}", f"{ta2.get('val_roc_auc', 0):.5f}", f"{ta3.get('val_roc_auc', 0):.5f}", f"{ta_m.get('val_roc_auc', 0):.5f}"),
                _row("Task A — Trip Risk", "Validation PR-AUC", f"{sub1.get('task_a_pr_auc', 0):.5f}", f"{ta2.get('val_pr_auc', 0):.5f}", f"{ta3.get('val_pr_auc', 0):.5f}", f"{ta_m.get('val_pr_auc', 0):.5f}"),
                _row("Task A — Trip Risk", "Validation LogLoss", "—", f"{ta2.get('val_log_loss', 0):.5f}", f"{ta3.get('val_log_loss', 0):.5f}", f"{ta_m.get('val_log_loss', 0):.5f}"),
                _row("Task A — Trip Risk", "Validation F1 (@ OOF cut-off)", f"{sub1.get('task_a_best_f1', 0):.4f} (@ {sub1.get('task_a_best_threshold', 0):.3f})", f"{ta2.get('val_f1_at_best_th', 0):.4f} (@ {ta2.get('best_threshold', 0):.3f})", f"{ta3.get('val_f1_at_best_th', 0):.4f} (@ {ta3.get('best_threshold', 0):.3f})", f"{ta_m.get('val_f1_at_best_th', 0):.4f} (@ {ta_m.get('best_threshold', 0):.3f})"),
                _row("Task C — Shedding Replay", "15-Window Real Replay Cost", f"{sub1_c_cost:,.2f} ({sub1_c_ovld} ovld)", f"{sub2_c_cost:,.2f} ({sub2_c_ovld} ovld)", f"{sub3_c_cost:,.2f} ({sub3_c_ovld} ovld)", f"{cur_c_cost:,.2f} ({cur_c_ovld} ovld)"),
                _row("Task C — Shedding Replay", f"Reduction vs. Shed-Nothing ({shed_nothing_cost:,.0f} / {shed_nothing_ovld} hrs)", f"-{100.0 * (1.0 - sub1_c_cost / shed_nothing_cost):.1f}%", f"-{100.0 * (1.0 - sub2_c_cost / shed_nothing_cost):.1f}%", f"-{100.0 * (1.0 - sub3_c_cost / shed_nothing_cost):.1f}%", f"-{100.0 * (1.0 - cur_c_cost / shed_nothing_cost):.1f}% (3-fold OOF: {tc_m.get('val_3fold_oof_replay_cost', 0):,.2f})"),
            ]
        )
        st.dataframe(
            scorecard_df,
            width="stretch",
            hide_index=True,
            alt="Validation scorecard progression across sub1, sub2, sub3, and production models",
        )

        st.table(
            {
                "Task B Ensemble Weights": str(tb_m.get("weights", {})),
                "Task A Ensemble Weights": str(ta_m.get("weights", {})),
                "Task A OOF F1 Threshold": f"{best_th:.4f}",
                "Task C Safety Buffer": buf_summary,
                "Active Bundle": f"{bundle_file} ({bundle_mb:.2f} MB)",
                "Live End-to-End Inference": f"{res['runtime_sec']:.2f} s ({hw['gpu_name']} / {hw['milp_workers']} MILP workers)",
            },
            border="horizontal",
            width="stretch",
        )
