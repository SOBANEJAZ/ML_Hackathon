"""Unified Streamlit Control Room for all four FEEDER-24 models (Codex, AGY, Retro, Hybrid)."""
from __future__ import annotations

import uuid
from pathlib import Path
from zipfile import BadZipFile

import altair as alt
import pandas as pd
import streamlit as st

from app_core.inputs import default_folder, inspect_input, prepare_input
from app_core.registry import MODEL_BY_KEY, MODEL_KEYS, MODEL_SPECS, REPO_ROOT, SCENARIOS
from app_core.runner import load_official_submissions, run_models
from app_core.scoring import score_predictions
from app_core.ui import (
    SVGS,
    fmt_num,
    format_shed_spans,
    inject_styles,
    multi_model_station_chart,
    pairwise_official_diff,
    render_downloads,
    render_hero,
    render_input_preview,
    render_kpi_strip,
    render_model_card,
    shedding_heatmap_chart,
    station_load_chart,
)

EXAMPLES_DIR = REPO_ROOT / "examples"
INPUT_ERRORS = (OSError, ValueError, BadZipFile, EOFError, RuntimeError)


def _score_active_run(run_state: dict, answer_bytes: bytes | Path, label: str) -> None:
    scores: dict[str, dict] = {}
    for key in run_state["models"]:
        scores[key] = score_predictions(
            answer_bytes,
            run_state["results"][key]["files"],
            **run_state["scoring_inputs"],
        )
    run_state["scores"] = scores
    run_state["score_source"] = label
    run_state["score_error"] = None


def _render_run_and_compare() -> None:
    left, right = st.columns([1.05, 0.95], gap="large")

    source_kind: str
    preview_data: dict | None = None
    preview_error: str | None = None
    preview_title = ""
    preview_desc = ""
    source_label = ""
    prepare_kwargs: dict = {}
    bundled_answers: Path | None = None

    with left:
        st.markdown("#### 1. Select Model(s)")
        run_mode = st.radio(
            "Execution mode",
            ["Single model", "Compare models"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if run_mode == "Single model":
            chosen_key = st.selectbox(
                "Model",
                options=list(MODEL_KEYS),
                format_func=lambda k: MODEL_BY_KEY[k].label,
                index=3,
                help="Choose which model to run on the selected dataset.",
            )
            selected_keys = [chosen_key]
            spec = MODEL_BY_KEY[chosen_key]
            st.caption(
                f"{spec.tagline} Weight footprint: {spec.weight_size}. Typical 15-window runtime: {spec.typical_runtime}."
            )
        else:
            selected_keys = st.multiselect(
                "Models to compare",
                options=list(MODEL_KEYS),
                default=list(MODEL_KEYS),
                format_func=lambda k: MODEL_BY_KEY[k].label,
                help="Hybrid automatically reuses Codex, AGY, and Retro outputs when all four are selected.",
            )
            if "hybrid" in selected_keys and all(k in selected_keys for k in ("codex", "agy", "retro")):
                st.caption("Hybrid will reuse Codex, AGY, and Retro outputs from this run (~1.3s extra).")

        st.markdown("#### 2. Select Input Dataset")
        source_kind = st.radio(
            "Input source",
            ["Bundled scenario", "Upload ZIP", "Local folder"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if source_kind == "Bundled scenario":
            scenario_key = st.selectbox(
                "Scenario",
                options=list(SCENARIOS),
                format_func=lambda k: SCENARIOS[k][0],
            )
            win_zip = EXAMPLES_DIR / f"{scenario_key}_window.zip"
            ans_zip = EXAMPLES_DIR / f"{scenario_key}_answers.zip"
            preview_title, preview_desc = SCENARIOS[scenario_key]
            source_label = f"Bundled scenario · {preview_title}"
            try:
                raw_bytes = win_zip.read_bytes()
                preview_data = inspect_input(archive_bytes=raw_bytes)
                prepare_kwargs = {"archive_bytes": raw_bytes}
                bundled_answers = ans_zip if ans_zip.is_file() else None
            except INPUT_ERRORS as exc:
                preview_error = str(exc)
        elif source_kind == "Upload ZIP":
            upload = st.file_uploader(
                "Organizer test archive (.zip)",
                type=["zip"],
                help="Include task_a_rows.csv, task_b_rows.csv, station_supply.csv, meter_readings.csv, trip_log.csv, shedding_log.csv, weather.csv, plus feeders.csv and calendar.csv.",
            )
            if upload is not None:
                raw_bytes = upload.getvalue()
                preview_title = upload.name
                preview_desc = "Uploaded organizer input archive."
                source_label = upload.name
                try:
                    preview_data = inspect_input(archive_bytes=raw_bytes)
                    prepare_kwargs = {"archive_bytes": raw_bytes}
                except INPUT_ERRORS as exc:
                    preview_error = str(exc)
        else:
            folder_str = st.text_input(
                "Local organizer folder path",
                value=st.session_state.get("f24_local_folder", default_folder()),
                placeholder="/path/to/data/test",
            )
            st.session_state["f24_local_folder"] = folder_str
            if folder_str.strip():
                preview_title = Path(folder_str).name or folder_str
                preview_desc = f"Local folder at {folder_str}"
                source_label = folder_str
                try:
                    preview_data = inspect_input(folder=folder_str)
                    prepare_kwargs = {"folder": folder_str}
                except INPUT_ERRORS as exc:
                    preview_error = str(exc)

        can_run = bool(selected_keys) and preview_data is not None and preview_error is None
        run_clicked = st.button(
            "Run Inference" if len(selected_keys) == 1 else f"Run & Compare ({len(selected_keys)} Models)",
            type="primary",
            disabled=not can_run,
            width="stretch",
        )

    with right:
        if preview_error:
            st.error(preview_error)
        elif preview_data is not None:
            render_input_preview(preview_data, preview_title, preview_desc)
        else:
            st.info("Choose a bundled scenario, upload a test ZIP, or enter a local folder path to preview inputs.")

    if run_clicked and can_run:
        prog = st.progress(0.0, text="Preparing input tables...")
        try:
            with prepare_input(**prepare_kwargs) as prepared:
                def _on_progress(step: int, total: int, message: str) -> None:
                    prog.progress(max(0.05, (step - 1) / total), text=message)

                output = run_models(selected_keys, prepared, progress_callback=_on_progress)
            prog.progress(1.0, text="Inference complete.")
            run_state = {
                "run_id": uuid.uuid4().hex[:8],
                "source": source_label,
                "scores": None,
                "score_source": None,
                "score_error": None,
                **output,
            }
            if bundled_answers is not None:
                try:
                    _score_active_run(run_state, bundled_answers, "Bundled synthetic answer key")
                except INPUT_ERRORS as exc:
                    run_state["score_error"] = str(exc)
            st.session_state["f24_active_run"] = run_state
            prog.empty()
        except Exception as exc:  # noqa: BLE001
            prog.empty()
            st.error(f"Inference failed: {exc}")
            return

    run_state = st.session_state.get("f24_active_run")
    if not run_state:
        return

    st.divider()
    st.markdown(f"### Run Results · `{run_state['source']}`")

    # Optional answer-key scoring upload for custom runs
    with st.expander("Score against custom answer key ZIP (optional)", expanded=False):
        ans_upload = st.file_uploader(
            "Upload answer key ZIP (task_a_truth.csv + task_b_truth.csv)",
            type=["zip"],
            key=f"ans_upload_{run_state['run_id']}",
        )
        if ans_upload is not None:
            try:
                _score_active_run(run_state, ans_upload.getvalue(), f"Uploaded answer key ({ans_upload.name})")
                st.success("Scored all models against uploaded answer key.")
            except INPUT_ERRORS as exc:
                st.error(str(exc))

    if run_state.get("score_error"):
        st.warning(f"Scoring skipped: {run_state['score_error']}")

    # Multi-model comparison leaderboard
    if len(run_state["models"]) > 1:
        st.markdown("#### Side-by-Side Model Comparison")
        rows = []
        for key in run_state["models"]:
            res = run_state["results"][key]
            summ = res["summary"]
            sc = (run_state.get("scores") or {}).get(key)
            row = {
                "Model": res["label"],
                "Runtime (s)": res["elapsed_sec"],
                "Flagged Trips": f"{summ['task_a']['flagged_count']} / {summ['task_a']['rows']}",
                "Mean Demand (MW)": round(summ["task_b"]["mean_mw"], 3),
                "Shed Feeder-Hrs": summ["task_c"]["total_shed_feeder_hours"],
                "Crit Violations": summ["task_c"]["critical_shed_violations"],
            }
            if sc:
                row.update({
                    "Trip ROC-AUC": round(sc["task_a"]["roc_auc"], 4) if sc["task_a"]["roc_auc"] is not None else None,
                    "Trip F1": round(sc["task_a"]["f1"], 4),
                    "Demand RMSE (MW)": round(sc["task_b"]["rmse"], 4),
                    "Demand R²": round(sc["task_b"]["r2"], 4) if sc["task_b"]["r2"] is not None else None,
                    "Replay Cost": round(sc["task_c"]["total_cost"], 2),
                    "Overload Hrs": sc["task_c"]["overload_station_hours"],
                    "Cost Saved (%)": round(sc["task_c"]["savings_pct"], 1),
                })
            rows.append(row)
        comp_df = pd.DataFrame(rows)
        st.dataframe(comp_df, width="stretch", hide_index=True)

        if run_state.get("scores"):
            c1, c2 = st.columns(2)
            domain = [MODEL_BY_KEY[k].label for k in run_state["models"]]
            colors = [MODEL_BY_KEY[k].color for k in run_state["models"]]
            with c1:
                st.markdown("**Demand Error (RMSE MW · lower is better)**")
                chart_rmse = (
                    alt.Chart(comp_df)
                    .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                    .encode(
                        x=alt.X("Model:N", sort=domain, title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Demand RMSE (MW):Q", title="RMSE (MW)"),
                        color=alt.Color("Model:N", scale=alt.Scale(domain=domain, range=colors), legend=None),
                        tooltip=["Model", "Demand RMSE (MW)", "Demand R²"],
                    )
                    .properties(height=230)
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(chart_rmse, width="stretch")
            with c2:
                st.markdown("**Station Replay Cost (lower is better)**")
                chart_cost = (
                    alt.Chart(comp_df)
                    .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                    .encode(
                        x=alt.X("Model:N", sort=domain, title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Replay Cost:Q", title="Replay Cost"),
                        color=alt.Color("Model:N", scale=alt.Scale(domain=domain, range=colors), legend=None),
                        tooltip=["Model", "Replay Cost", "Overload Hrs", "Cost Saved (%)"],
                    )
                    .properties(height=230)
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(chart_cost, width="stretch")

    # Detailed single-model drilldown & downloads
    inspect_key = (
        run_state["models"][0]
        if len(run_state["models"]) == 1
        else st.selectbox(
            "Inspect model details and downloads",
            options=run_state["models"],
            format_func=lambda k: MODEL_BY_KEY[k].label,
            key=f"inspect_{run_state['run_id']}",
        )
    )
    res = run_state["results"][inspect_key]
    summ = res["summary"]
    sc = (run_state.get("scores") or {}).get(inspect_key)

    if sc:
        st.caption(f"Scored using: {run_state['score_source']}")
        render_kpi_strip([
            ("Trip ROC-AUC", fmt_num(sc["task_a"]["roc_auc"], 4), f"{sc['task_a']['tp']} / {sc['task_a']['positives']} trips caught"),
            ("Trip F1", fmt_num(sc["task_a"]["f1"], 4), f"Prec {sc['task_a']['precision']:.2f} · Rec {sc['task_a']['recall']:.2f}"),
            ("Demand RMSE", f"{fmt_num(sc['task_b']['rmse'], 4)} MW", f"R² {fmt_num(sc['task_b']['r2'], 4)} · MAE {sc['task_b']['mae']:.3f}"),
            ("Replay Cost", fmt_num(sc["task_c"]["total_cost"], 1), f"-{sc['task_c']['savings_pct']:.1f}% vs all-on ({sc['task_c']['all_on_cost']:,.0f})"),
            ("Overload Hrs", f"{sc['task_c']['overload_station_hours']:,}", f"All-on baseline: {sc['task_c']['all_on_overload_hours']:,} hrs"),
            ("Runtime", f"{res['elapsed_sec']:.2f} s", f"Crit violations: {sc['task_c']['critical_violations']}"),
        ])
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Missed Trip Blocks (lowest predicted probability)**")
            if sc["task_a"]["missed_trips"]:
                st.dataframe(pd.DataFrame(sc["task_a"]["missed_trips"]), width="stretch", hide_index=True)
            else:
                st.success("Zero missed trips on this dataset.")
        with d2:
            st.markdown("**Largest Demand Forecast Errors**")
            st.dataframe(pd.DataFrame(sc["task_b"]["worst_errors"]), width="stretch", hide_index=True)
    else:
        render_kpi_strip([
            ("Flagged Trips", f"{summ['task_a']['flagged_count']:,} / {summ['task_a']['rows']:,}", f"Mean prob {summ['task_a']['mean_prob']:.4f}"),
            ("Mean Demand", f"{summ['task_b']['mean_mw']:.2f} MW", f"Range {summ['task_b']['min_mw']:.2f}–{summ['task_b']['max_mw']:.2f} MW"),
            ("Shed Feeder-Hrs", f"{summ['task_c']['total_shed_feeder_hours']:,}", f"Rate {100 * summ['task_c']['shed_rate']:.1f}%"),
            ("Critical Shed", f"{summ['task_c']['critical_shed_violations']:,}", "Protected critical feeder violations"),
            ("Runtime", f"{res['elapsed_sec']:.2f} s", f"{summ['n_windows']} target window(s)"),
        ])

    st.markdown(f"#### Download Predictions · {res['label']}")
    render_downloads(inspect_key, res["files"], prefix=f"run_{run_state['run_id']}")


def _render_station_explorer() -> None:
    run_state = st.session_state.get("f24_active_run")
    if not run_state:
        st.info("Run at least one model in the **Run & Compare** tab to explore hourly station dispatch and risk.")
        return

    c1, c2, c3 = st.columns([1.2, 0.8, 1.0])
    windows = run_state["windows"]
    stations = run_state["stations"]

    with c1:
        win_idx = st.selectbox(
            "Target window / date",
            options=range(len(windows)),
            format_func=lambda i: f"{windows[i]['date']} (window {windows[i]['window_id']})",
        )
    with c2:
        station = st.selectbox("Grid station", options=stations)
    with c3:
        active_model = st.selectbox(
            "Active model view",
            options=run_state["models"],
            format_func=lambda k: MODEL_BY_KEY[k].label,
        )

    view_key = f"{windows[win_idx]['window_id']}:{station}"
    view = run_state["results"][active_model]["station_views"][view_key]
    spec = MODEL_BY_KEY[active_model]

    status_badge = (
        f'<span class="f24-status-ok">{SVGS["check"]} Zero predicted overloads · '
        f'Min headroom +{view["min_headroom_mw"]:.2f} MW</span>'
        if view["overload_hours"] == 0
        else f'<span class="f24-status-warn">{SVGS["alert"]} {view["overload_hours"]} predicted overload hour(s) · '
        f'Min headroom {view["min_headroom_mw"]:.2f} MW</span>'
    )
    st.html(f"<div style='margin:0.35rem 0 0.75rem'>{status_badge}</div>")

    if len(run_state["models"]) > 1:
        overlay_mode = st.radio(
            "Chart view",
            ["Single model supply & load", "Compare all models: Online load", "Compare all models: Uncontrolled demand"],
            horizontal=True,
        )
    else:
        overlay_mode = "Single model supply & load"

    if overlay_mode == "Single model supply & load":
        st.altair_chart(station_load_chart(view, spec.color), width="stretch")
    else:
        metric = "net_load_mw" if "Online" in overlay_mode else "uncontrolled_mw"
        views_by_model = {k: run_state["results"][k]["station_views"][view_key] for k in run_state["models"]}
        st.altair_chart(multi_model_station_chart(views_by_model, metric), width="stretch")

    st.markdown(f"#### Feeder Shedding Schedule · {spec.label} ({station} · {view['date']})")
    st.altair_chart(shedding_heatmap_chart(view), width="stretch")

    st.markdown("#### Feeder Risk & Dispatch Breakdown")
    table_rows = []
    for f in view["feeders"]:
        blk_map = {b["block"]: b for b in f["blocks"]}
        row = {
            "Feeder": f["feeder_id"],
            "Category": f["category"],
            "Critical": "Yes" if f["critical"] else "No",
            "Priority": f["priority_weight"],
            "Mean MW": round(sum(f["demand_h"]) / 24.0, 2),
            "Shed Hrs": int(sum(f["shed_h"])),
            "Shed Spans": format_shed_spans(f["shed_h"]),
        }
        for b_idx, label in enumerate(("00–06", "06–12", "12–18", "18–24")):
            b = blk_map.get(b_idx)
            if b:
                mark = " [FLAG]" if b["trip_flag"] else ""
                row[f"Risk {label}"] = f"{100 * b['trip_prob']:.1f}%{mark}"
            else:
                row[f"Risk {label}"] = "—"
        table_rows.append(row)
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)


def _render_official_solutions() -> None:
    st.markdown("### Archived Official Submissions (All 4 Models)")
    st.caption(
        "Pre-computed predictions stored inside each numbered folder for the 15 official organizer windows "
        "(2,400 trip blocks and 14,400 feeder-hours)."
    )
    official = load_official_submissions()
    if not official:
        st.warning("No archived submission CSVs were found in the model folders.")
        return

    summary_rows = []
    for key, item in official.items():
        spec = item["spec"]
        s = item["summary"]
        summary_rows.append({
            "Model": spec.label,
            "Folder": spec.submission_relpath,
            "Trip Blocks Flagged": f"{s['task_a']['flagged_count']:,} / {s['task_a']['rows']:,}",
            "Mean Trip Prob": round(s["task_a"]["mean_prob"], 4),
            "Mean Demand (MW)": round(s["task_b"]["mean_mw"], 4),
            "Demand Range (MW)": f"{s['task_b']['min_mw']:.2f} – {s['task_b']['max_mw']:.2f}",
            "Scheduled Shed Hrs": f"{s['task_c']['total_shed_feeder_hours']:,} / {s['task_c']['rows']:,}",
            "Shed Share (%)": round(100 * s["task_c"]["shed_rate"], 1),
        })
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    st.markdown("#### Pairwise Submission Agreement")
    keys = list(official)
    if len(keys) >= 2:
        p1, p2 = st.columns(2)
        with p1:
            m1 = st.selectbox("Model A", options=keys, format_func=lambda k: MODEL_BY_KEY[k].label, index=0)
        with p2:
            m2 = st.selectbox(
                "Model B",
                options=keys,
                format_func=lambda k: MODEL_BY_KEY[k].label,
                index=min(3, len(keys) - 1),
            )
        if m1 != m2:
            diff = pairwise_official_diff(official[m1]["files"], official[m2]["files"])
            render_kpi_strip([
                ("Trip Flag Disagreements", f"{diff['trip_flag_diffs']:,}", f"out of {diff['trip_rows']:,} blocks"),
                ("Mean Prob Diff", f"{diff['trip_prob_mae']:.4f}", "Mean absolute probability delta"),
                ("Mean Demand Diff", f"{diff['demand_mae_mw']:.4f} MW", f"across {diff['demand_rows']:,} feeder-hours"),
                ("Shed Decision Diffs", f"{diff['shed_diffs']:,}", f"out of {diff['shed_rows']:,} feeder-hours"),
            ])
        else:
            st.caption("Select two different models to measure forecast and schedule divergence.")

    st.markdown("#### Download Official Submissions")
    dl_key = st.selectbox(
        "Choose model archive to download",
        options=keys,
        format_func=lambda k: f"{MODEL_BY_KEY[k].label} ({MODEL_BY_KEY[k].submission_relpath})",
        key="official_dl_select",
    )
    render_downloads(dl_key, official[dl_key]["files"], prefix="official")


def _render_models_and_docs() -> None:
    st.markdown("### Four-Model Portfolio")
    cols = st.columns(2, gap="medium")
    for idx, spec in enumerate(MODEL_SPECS):
        with cols[idx % 2]:
            render_model_card(spec)
            st.code(spec.cli_example, language="bash")

    st.markdown("### Verified Benchmark Reference")
    b_tab1, b_tab2 = st.tabs(["Standalone Models (45 Unseen Days)", "Hybrid vs Calibrated Components (90 Fresh Days)"])
    with b_tab1:
        st.caption(
            "Original standalone models evaluated on 45 unseen synthetic days (7,200 trip blocks, 43,200 feeder-hours). "
            "All-on baseline: replay cost 159,326 and 2,043 overloaded station-hours."
        )
        bench_45 = pd.DataFrame([
            {
                "Model": "01 · Codex",
                "ROC-AUC": 0.7180,
                "F1": 0.2618,
                "RMSE (MW)": 0.5426,
                "R²": 0.8913,
                "Replay Cost": 54987,
                "Breaker Hrs": 369,
                "Weight Size": "0.18 MiB",
            },
            {
                "Model": "02 · AGY",
                "ROC-AUC": 0.7289,
                "F1": 0.2885,
                "RMSE (MW)": 0.5456,
                "R²": 0.8901,
                "Replay Cost": 56430,
                "Breaker Hrs": 529,
                "Weight Size": "161.6 MiB",
            },
            {
                "Model": "03 · Retro",
                "ROC-AUC": 0.7261,
                "F1": 0.1987,
                "RMSE (MW)": 0.5351,
                "R²": 0.8943,
                "Replay Cost": 61035,
                "Breaker Hrs": 574,
                "Weight Size": "6.5 MiB",
            },
        ])
        st.dataframe(bench_45, width="stretch", hide_index=True)

    with b_tab2:
        st.caption(
            "Apples-to-apples comparison on 90 fresh synthetic days (14,400 trip blocks, 86,400 feeder-hours) "
            "from 04_hybrid/validation/fresh_synthetic.csv. Zero critical feeder violations across all four."
        )
        bench_90 = pd.DataFrame([
            {
                "Model": "01 · Codex (calibrated)",
                "ROC-AUC": 0.7164,
                "F1": 0.2887,
                "RMSE (MW)": 0.3802,
                "R²": 0.9466,
                "Replay Cost": 69555,
                "Breaker Hrs": 231,
            },
            {
                "Model": "02 · AGY (calibrated)",
                "ROC-AUC": 0.7108,
                "F1": 0.2740,
                "RMSE (MW)": 0.3442,
                "R²": 0.9562,
                "Replay Cost": 68188,
                "Breaker Hrs": 234,
            },
            {
                "Model": "03 · Retro (calibrated)",
                "ROC-AUC": 0.7229,
                "F1": 0.2905,
                "RMSE (MW)": 0.3464,
                "R²": 0.9556,
                "Replay Cost": 68340,
                "Breaker Hrs": 236,
            },
            {
                "Model": "04 · Hybrid",
                "ROC-AUC": 0.7213,
                "F1": 0.2891,
                "RMSE (MW)": 0.3348,
                "R²": 0.9586,
                "Replay Cost": 66985,
                "Breaker Hrs": 265,
            },
        ])
        st.dataframe(bench_90, width="stretch", hide_index=True)

    st.markdown("### Model Cards & Documentation")
    doc_key = st.selectbox(
        "Read model documentation",
        options=list(MODEL_KEYS),
        format_func=lambda k: MODEL_BY_KEY[k].label,
        key="doc_model_select",
    )
    doc_kind = st.radio("Document", ["README.md", "MODEL_CARD.md"], horizontal=True)
    spec = MODEL_BY_KEY[doc_key]
    target_path = spec.readme_path if doc_kind == "README.md" else spec.model_card_path
    if target_path.is_file():
        with st.container(border=True):
            st.markdown(target_path.read_text(encoding="utf-8"))
    else:
        st.info(f"Document not found: {target_path}")


def main() -> None:
    st.set_page_config(
        page_title="FEEDER-24 Control Room",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_styles()
    render_hero(st.session_state.get("f24_active_run"))

    tab_run, tab_station, tab_official, tab_docs = st.tabs([
        "Run & Compare",
        "Station Explorer",
        "Official Solutions",
        "Models & Docs",
    ])

    with tab_run:
        _render_run_and_compare()
    with tab_station:
        _render_station_explorer()
    with tab_official:
        _render_official_solutions()
    with tab_docs:
        _render_models_and_docs()


if __name__ == "__main__":
    main()
