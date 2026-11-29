"""UI styling, SVG icons, Altair charts, and reusable components for the FEEDER-24 Control Room."""
from __future__ import annotations

import csv
import html
import io
import math
from zipfile import ZIP_DEFLATED, ZipFile

import altair as alt
import pandas as pd
import streamlit as st

from app_core.registry import MODEL_BY_KEY, MODEL_SPECS, ModelSpec

TASK_FILES = ("submission_a.csv", "submission_b.csv", "submission_c.csv")

SVGS: dict[str, str] = {
    "bolt": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>'
    ),
    "layers": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/>'
        '<polyline points="2 12 12 17 22 12"/></svg>'
    ),
    "activity": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
    ),
    "shield": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
    ),
    "check": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="20 6 9 17 4 12"/></svg>'
    ),
    "alert": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
        '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
    ),
    "book": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>'
    ),
}


def inject_styles() -> None:
    """Inject typography, color tokens, and layout CSS for the control room."""
    st.html(
        """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Fira+Sans:wght@400;500;600;700&display=swap');

          :root {
            --f24-ink: #0F172A;
            --f24-muted: #475569;
            --f24-border: #CBD5E1;
            --f24-surface: #FFFFFF;
            --f24-bg: #F6F8FA;
            --f24-dark: #0F1E2E;
            --f24-dark-2: #162B40;
            --f24-teal: #0F766E;
            --f24-blue: #1E40AF;
            --f24-amber: #D97706;
            --f24-crimson: #BE123C;
            --f24-mono: 'Fira Code', ui-monospace, SFMono-Regular, monospace;
            --f24-sans: 'Fira Sans', system-ui, -apple-system, sans-serif;
          }

          html, body, [class*="css"] {
            font-family: var(--f24-sans);
            color: var(--f24-ink);
          }

          .stMainBlockContainer {
            max-width: 1240px;
            padding-top: 2.2rem;
            padding-bottom: 4rem;
          }

          /* Top Hero Header */
          .f24-hero {
            position: relative;
            background:
              radial-gradient(circle at 92% 18%, rgba(15, 118, 110, 0.09) 0%, transparent 45%),
              linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
            border: 1px solid var(--f24-border);
            border-top: 4px solid var(--f24-dark);
            border-radius: 12px;
            padding: 1.35rem 1.6rem 1.25rem;
            margin-bottom: 1.25rem;
          }
          .f24-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-family: var(--f24-mono);
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: var(--f24-teal);
          }
          .f24-hero h1 {
            font-family: var(--f24-sans);
            font-size: clamp(1.75rem, 3.2vw, 2.45rem);
            font-weight: 700;
            line-height: 1.12;
            letter-spacing: -0.03em;
            color: var(--f24-ink);
            margin: 0.35rem 0 0.4rem;
            padding: 0;
          }
          .f24-hero p {
            color: var(--f24-muted);
            font-size: 0.96rem;
            line-height: 1.5;
            margin: 0;
            max-width: 78ch;
          }
          .f24-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.9rem;
          }
          .f24-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.24rem 0.62rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: #FFFFFF;
            border: 1px solid var(--f24-border);
            color: var(--f24-ink);
            font-family: var(--f24-mono);
          }
          .f24-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
          }

          /* Telemetry Dark Preview Panel */
          .f24-telemetry {
            background: linear-gradient(155deg, #0F1E2E 0%, #152A40 100%);
            border-radius: 12px;
            border: 1px solid #1E3A56;
            color: #F8FAFC;
            padding: 1.25rem 1.35rem;
          }
          .f24-telemetry-kicker {
            font-family: var(--f24-mono);
            font-size: 0.72rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #5EEAD4;
            margin-bottom: 0.3rem;
          }
          .f24-telemetry h3 {
            font-size: 1.22rem;
            font-weight: 600;
            color: #FFFFFF;
            margin: 0 0 0.25rem;
            padding: 0;
          }
          .f24-telemetry p {
            color: #CBD5E1;
            font-size: 0.86rem;
            line-height: 1.45;
            margin: 0;
          }
          .f24-stat-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.65rem;
            margin: 1rem 0 0.85rem;
          }
          .f24-stat-box {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 8px;
            padding: 0.55rem 0.7rem;
          }
          .f24-stat-label {
            font-size: 0.72rem;
            color: #CBD5E1;
            text-transform: uppercase;
            letter-spacing: 0.04em;
          }
          .f24-stat-val {
            font-family: var(--f24-mono);
            font-variant-numeric: tabular-nums;
            font-size: 1.22rem;
            font-weight: 600;
            color: #FFFFFF;
            margin-top: 0.12rem;
          }
          .f24-spark {
            display: flex;
            align-items: flex-end;
            gap: 3px;
            height: 62px;
            padding-top: 0.35rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.35);
          }
          .f24-spark i {
            flex: 1;
            min-width: 0;
            background: linear-gradient(180deg, #2DD4BF 0%, #0D9488 100%);
            border-radius: 2px 2px 0 0;
          }
          .f24-spark-caption {
            display: flex;
            justify-content: space-between;
            font-family: var(--f24-mono);
            font-size: 0.72rem;
            color: #94A3B8;
            margin-top: 0.32rem;
          }

          /* Model Cards */
          .f24-card {
            background: var(--f24-surface);
            border: 1px solid var(--f24-border);
            border-radius: 10px;
            padding: 1.05rem 1.15rem;
            height: 100%;
            transition: border-color 180ms ease, box-shadow 180ms ease;
          }
          .f24-card:hover {
            border-color: #94A3B8;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
          }
          .f24-card-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.45rem;
          }
          .f24-card-title {
            font-weight: 700;
            font-size: 1.02rem;
            color: var(--f24-ink);
          }
          .f24-card-badge {
            font-family: var(--f24-mono);
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.16rem 0.5rem;
            border-radius: 999px;
            background: #F1F5F9;
            color: #334155;
            border: 1px solid #CBD5E1;
          }
          .f24-card-desc {
            font-size: 0.87rem;
            color: var(--f24-muted);
            line-height: 1.45;
            margin: 0 0 0.75rem;
          }
          .f24-card-meta {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.45rem;
            border-top: 1px solid #E2E8F0;
            padding-top: 0.65rem;
            font-size: 0.8rem;
          }
          .f24-card-meta span {
            color: #64748B;
            display: block;
            font-size: 0.72rem;
          }
          .f24-card-meta strong {
            font-family: var(--f24-mono);
            font-variant-numeric: tabular-nums;
            color: var(--f24-ink);
            font-weight: 600;
          }

          /* KPI Strip */
          .f24-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 0.75rem;
            margin: 0.75rem 0 1rem;
          }
          .f24-kpi {
            background: #FFFFFF;
            border: 1px solid var(--f24-border);
            border-radius: 10px;
            padding: 0.8rem 0.95rem;
          }
          .f24-kpi-label {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--f24-muted);
          }
          .f24-kpi-value {
            font-family: var(--f24-mono);
            font-variant-numeric: tabular-nums;
            font-size: 1.48rem;
            font-weight: 700;
            color: var(--f24-ink);
            margin-top: 0.2rem;
            line-height: 1.15;
          }
          .f24-kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.22rem;
          }

          /* Status Badges */
          .f24-status-ok {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: #F0FDF4;
            color: #166534;
            border: 1px solid #BBF7D0;
            border-radius: 6px;
            padding: 0.22rem 0.55rem;
            font-size: 0.8rem;
            font-weight: 600;
          }
          .f24-status-warn {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: #FEF2F2;
            color: #991B1B;
            border: 1px solid #FECACA;
            border-radius: 6px;
            padding: 0.22rem 0.55rem;
            font-size: 0.8rem;
            font-weight: 600;
          }

          /* Interactive buttons & tabs polish */
          button, [role="tab"] {
            cursor: pointer !important;
            transition: background-color 180ms ease, border-color 180ms ease, color 180ms ease !important;
          }
          button:focus-visible, [role="tab"]:focus-visible {
            outline: 2px solid var(--f24-teal) !important;
            outline-offset: 2px !important;
          }

          @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
              transition: none !important;
              animation: none !important;
            }
          }
        </style>
        """
    )


def render_hero(active_run: dict | None = None) -> None:
    pills = "".join(
        f'<span class="f24-pill">'
        f'<span class="f24-dot" style="background:{spec.color}"></span>'
        f'{html.escape(spec.label)} ({html.escape(spec.folder_name)})</span>'
        for spec in MODEL_SPECS
    )
    subtitle = (
        "Unified forecasting and load-shedding dispatch bench across all four FEEDER-24 models. "
        "Run any model standalone, compare models head-to-head on scored scenarios or custom data, "
        "and inspect hourly station schedules."
    )
    if active_run:
        labels = ", ".join(MODEL_BY_KEY[k].label for k in active_run["models"])
        subtitle = (
            f"Active run on <strong>{html.escape(str(active_run['source']))}</strong> &middot; "
            f"Models executed: <strong>{html.escape(labels)}</strong> &middot; "
            f"{len(active_run['windows'])} window(s) &middot; {len(active_run['stations'])} stations."
        )
    st.html(
        f"""
        <div class="f24-hero">
          <div class="f24-eyebrow">{SVGS['bolt']} FEEDER-24 · GRID DISPATCH CONTROL ROOM</div>
          <h1>Multi-Model Forecasting &amp; Load-Shedding Workbench</h1>
          <p>{subtitle}</p>
          <div class="f24-pill-row">{pills}</div>
        </div>
        """
    )


def render_input_preview(preview: dict, title: str, description: str) -> None:
    supply = preview["hourly_supply"]
    peak = max(supply) if supply else 1.0
    bars = "".join(
        f'<i style="height:{max(8, int(round(100 * (val / peak))))}%" '
        f'title="Hour {h:02d}:00 · {val:.2f} MW avg"></i>'
        for h, val in enumerate(supply)
    )
    date_span = (
        preview["date_start"]
        if preview["date_start"] == preview["date_end"]
        else f"{preview['date_start']} to {preview['date_end']}"
    )
    st.html(
        f"""
        <div class="f24-telemetry">
          <div class="f24-telemetry-kicker">INPUT TELEMETRY PREVIEW</div>
          <h3>{html.escape(title)}</h3>
          <p>{html.escape(description)}</p>
          <div class="f24-stat-grid">
            <div class="f24-stat-box">
              <div class="f24-stat-label">Target Windows</div>
              <div class="f24-stat-val">{preview['n_windows']:,}</div>
            </div>
            <div class="f24-stat-box">
              <div class="f24-stat-label">Stations / Feeders</div>
              <div class="f24-stat-val">{preview['n_stations']} / {preview['n_feeders']}</div>
            </div>
            <div class="f24-stat-box">
              <div class="f24-stat-label">Critical Feeders</div>
              <div class="f24-stat-val">{preview['n_critical']}</div>
            </div>
            <div class="f24-stat-box">
              <div class="f24-stat-label">Trip Queries (A)</div>
              <div class="f24-stat-val">{preview['task_a_rows']:,}</div>
            </div>
            <div class="f24-stat-box">
              <div class="f24-stat-label">Hourly Queries (B/C)</div>
              <div class="f24-stat-val">{preview['task_b_rows']:,}</div>
            </div>
            <div class="f24-stat-box">
              <div class="f24-stat-label">Supply Range</div>
              <div class="f24-stat-val">{preview['min_supply']:.1f}–{preview['peak_supply']:.1f} MW</div>
            </div>
          </div>
          <div class="f24-spark">{bars}</div>
          <div class="f24-spark-caption">
            <span>00:00 PKT</span>
            <span>Mean Hourly Available Supply ({html.escape(date_span)})</span>
            <span>23:00 PKT</span>
          </div>
          <p style="margin-top:0.65rem; font-size:0.76rem; color:#94A3B8;">
            Static catalog: {html.escape(str(preview['static_source']))}
          </p>
        </div>
        """
    )


def render_model_card(spec: ModelSpec) -> None:
    st.html(
        f"""
        <div class="f24-card" style="border-top: 3px solid {spec.color};">
          <div class="f24-card-head">
            <span class="f24-card-title">{html.escape(spec.label)}</span>
            <span class="f24-card-badge">{html.escape(spec.folder_name)}</span>
          </div>
          <p class="f24-card-desc">{html.escape(spec.tagline)}</p>
          <div class="f24-card-meta">
            <div><span>Weight Footprint</span><strong>{html.escape(spec.weight_size)}</strong></div>
            <div><span>Trip Cutoff</span><strong>{html.escape(spec.trip_cutoff)}</strong></div>
            <div><span>Typical 15-Win CPU</span><strong>{html.escape(spec.typical_runtime)}</strong></div>
            <div><span>Official Solutions</span><strong>{html.escape(spec.submission_relpath)}</strong></div>
          </div>
        </div>
        """
    )


def fmt_num(value: float | None, precision: int = 4) -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value:,.{precision}f}"


def make_zip_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as zf:
        for name in TASK_FILES:
            if name in files:
                zf.writestr(name, files[name])
    return buf.getvalue()


def render_downloads(model_key: str, files: dict[str, bytes], prefix: str = "dl") -> None:
    spec = MODEL_BY_KEY[model_key]
    cols = st.columns(4)
    labels = [
        ("submission_a.csv", "Task A · Trips CSV"),
        ("submission_b.csv", "Task B · Demand CSV"),
        ("submission_c.csv", "Task C · Shedding CSV"),
    ]
    for col, (fname, btn_label) in zip(cols[:3], labels):
        col.download_button(
            btn_label,
            data=files[fname],
            file_name=f"{spec.folder_name}_{fname}",
            mime="text/csv",
            key=f"{prefix}_{model_key}_{fname}",
            width="stretch",
        )
    cols[3].download_button(
        "All 3 CSVs (ZIP)",
        data=make_zip_bytes(files),
        file_name=f"{spec.folder_name}_predictions.zip",
        mime="application/zip",
        key=f"{prefix}_{model_key}_zip",
        width="stretch",
        type="primary",
    )


def render_kpi_strip(items: list[tuple[str, str, str]]) -> None:
    cards = "".join(
        f'<div class="f24-kpi">'
        f'<div class="f24-kpi-label">{html.escape(label)}</div>'
        f'<div class="f24-kpi-value">{html.escape(val)}</div>'
        f'<div class="f24-kpi-sub">{html.escape(sub)}</div>'
        f"</div>"
        for label, val, sub in items
    )
    st.html(f'<div class="f24-kpi-grid">{cards}</div>')


def format_shed_spans(hours: list[int]) -> str:
    spans = []
    start = None
    for hr, active in enumerate([*hours, 0]):
        if active and start is None:
            start = hr
        elif not active and start is not None:
            spans.append(f"{start:02d}:00–{hr:02d}:00")
            start = None
    return ", ".join(spans) if spans else "None"


def station_load_chart(view: dict, model_color: str) -> alt.Chart:
    """24-hour station load, supply limit, and CLPU-adjusted online draw chart."""
    df = pd.DataFrame({
        "Hour": view["hours"],
        "Available Supply (MW)": view["available_mw"],
        "Uncontrolled Demand (MW)": view["uncontrolled_mw"],
        "Online Load w/ Pickup (MW)": view["net_load_mw"],
    })
    melted = df.melt(id_vars="Hour", var_name="Series", value_name="MW")
    color_scale = alt.Scale(
        domain=[
            "Available Supply (MW)",
            "Uncontrolled Demand (MW)",
            "Online Load w/ Pickup (MW)",
        ],
        range=["#DC2626", "#64748B", model_color],
    )
    dash_scale = alt.Scale(
        domain=[
            "Available Supply (MW)",
            "Uncontrolled Demand (MW)",
            "Online Load w/ Pickup (MW)",
        ],
        range=[[6, 4], [3, 3], [1, 0]],
    )
    base = (
        alt.Chart(melted)
        .mark_line(strokeWidth=2.6, point=alt.OverlayMarkDef(size=42))
        .encode(
            x=alt.X("Hour:O", title="Hour (PKT)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("MW:Q", title="Power (MW)"),
            color=alt.Color("Series:N", scale=color_scale, legend=alt.Legend(orient="top", title=None)),
            strokeDash=alt.StrokeDash("Series:N", scale=dash_scale, legend=None),
            tooltip=[
                alt.Tooltip("Hour:O", title="Hour"),
                alt.Tooltip("Series:N", title="Metric"),
                alt.Tooltip("MW:Q", title="MW", format=".2f"),
            ],
        )
        .properties(height=320)
    )
    return base.configure_view(strokeWidth=0).configure_axis(gridColor="#E2E8F0")


def multi_model_station_chart(views_by_model: dict[str, dict], metric_key: str) -> alt.Chart:
    """Compare hourly online load or uncontrolled demand across multiple models for one station-day."""
    rows = []
    first_view = next(iter(views_by_model.values()))
    for h, sup in zip(first_view["hours"], first_view["available_mw"]):
        rows.append({"Hour": h, "Series": "Available Supply", "MW": sup})
    for key, view in views_by_model.items():
        spec = MODEL_BY_KEY[key]
        for h, val in zip(view["hours"], view[metric_key]):
            rows.append({"Hour": h, "Series": spec.label, "MW": val})

    df = pd.DataFrame(rows)
    domain = ["Available Supply"] + [MODEL_BY_KEY[k].label for k in views_by_model]
    colors = ["#DC2626"] + [MODEL_BY_KEY[k].color for k in views_by_model]
    dashes = [[6, 4]] + [[1, 0] for _ in views_by_model]

    return (
        alt.Chart(df)
        .mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=36))
        .encode(
            x=alt.X("Hour:O", title="Hour (PKT)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("MW:Q", title="Power (MW)"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=domain, range=colors),
                legend=alt.Legend(orient="top", title=None),
            ),
            strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=domain, range=dashes), legend=None),
            tooltip=[
                alt.Tooltip("Hour:O", title="Hour"),
                alt.Tooltip("Series:N", title="Series"),
                alt.Tooltip("MW:Q", title="MW", format=".2f"),
            ],
        )
        .properties(height=320)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#E2E8F0")
    )


def shedding_heatmap_chart(view: dict) -> alt.Chart:
    """Feeder-by-hour shedding schedule grid highlighting active, shed, and critical-locked states."""
    rows = []
    for f in view["feeders"]:
        label = f"{f['feeder_id']} (CRIT)" if f["critical"] else f["feeder_id"]
        for h in range(24):
            if f["critical"]:
                state = "Critical (Protected)"
            elif f["shed_h"][h] == 1:
                state = "Scheduled Off"
            else:
                state = "Energized"
            rows.append({
                "Feeder": label,
                "Hour": h,
                "State": state,
                "Demand MW": round(f["demand_h"][h], 2),
            })
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_rect(cornerRadius=3, stroke="#FFFFFF", strokeWidth=1.5)
        .encode(
            x=alt.X("Hour:O", title="Hour (PKT)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Feeder:N", title=None),
            color=alt.Color(
                "State:N",
                scale=alt.Scale(
                    domain=["Energized", "Scheduled Off", "Critical (Protected)"],
                    range=["#E2E8F0", "#DC2626", "#0F766E"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Feeder", "Hour", "State", "Demand MW"],
        )
        .properties(height=max(210, 28 * len(view["feeders"])))
        .configure_view(strokeWidth=0)
    )


def pairwise_official_diff(files_a: dict[str, bytes], files_b: dict[str, bytes]) -> dict:
    """Compute exact row-aligned differences between two models' official submission CSVs."""
    def _load(raw: bytes) -> dict[str, dict]:
        reader = csv.DictReader(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline=""))
        return {str(r["row_id"]): r for r in reader}

    a1, a2 = _load(files_a["submission_a.csv"]), _load(files_b["submission_a.csv"])
    b1, b2 = _load(files_a["submission_b.csv"]), _load(files_b["submission_b.csv"])
    c1, c2 = _load(files_a["submission_c.csv"]), _load(files_b["submission_c.csv"])

    common_a = sorted(set(a1) & set(a2))
    common_b = sorted(set(b1) & set(b2))
    common_c = sorted(set(c1) & set(c2))

    flag_diffs = sum(
        int(float(a1[k]["trip_flag"])) != int(float(a2[k]["trip_flag"])) for k in common_a
    )
    prob_mae = (
        sum(abs(float(a1[k]["trip_prob"]) - float(a2[k]["trip_prob"])) for k in common_a) / len(common_a)
        if common_a
        else 0.0
    )
    demand_mae = (
        sum(abs(float(b1[k]["demand_mw"]) - float(b2[k]["demand_mw"])) for k in common_b) / len(common_b)
        if common_b
        else 0.0
    )
    shed_diffs = sum(
        int(float(c1[k]["shed"])) != int(float(c2[k]["shed"])) for k in common_c
    )
    return {
        "trip_rows": len(common_a),
        "trip_flag_diffs": flag_diffs,
        "trip_prob_mae": prob_mae,
        "demand_rows": len(common_b),
        "demand_mae_mw": demand_mae,
        "shed_rows": len(common_c),
        "shed_diffs": shed_diffs,
    }
