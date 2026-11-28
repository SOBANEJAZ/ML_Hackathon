"""Streamlit workbench for testing the fitted AGY model on FEEDER-24 inputs."""
import html
import tempfile
import uuid
from pathlib import Path
from zipfile import BadZipFile

import streamlit as st

from mvp.station_view import MODEL_DIR, load_station_views
from mvp.inputs import default_folder, inspect_input, prepare_input, scoring_inputs
from mvp.results import render_results
from src.predict import run_inference


ROOT = Path(__file__).resolve().parent
SCENARIOS = {
    "tight_supply": ("Tight supply", "Stress the shedding planner during a constrained supply day."),
    "meter_disruptions": ("Meter disruptions", "Test demand forecasts with gaps, duplicate readings and changes in meter units."),
    "seasonal": ("Seasonal demand", "Test the demand and trip forecasts against a synthetic seasonal load pattern."),
}
OUTPUTS = tuple(f"submission_{task}.csv" for task in "abc")
INPUT_ERRORS = (OSError, ValueError, BadZipFile, EOFError, RuntimeError)


def page_header(result=None):
    title = "AGY test bench"
    subheading = "Test trip risk, demand forecasts and shedding decisions on a known case or your own data."
    if result:
        title = "AGY test results"
        counts = result["summary"]
        n = counts["n_windows"]
        subheading = (f"<strong>{html.escape(str(result['source']))}</strong><br>"
                      f"{n:,} target window{'s' if n != 1 else ''} · {len(result['stations'])} stations · "
                      f"{counts['task_a']['rows']:,} trip blocks · {counts['task_b']['rows']:,} feeder-hours · "
                      f"{counts['elapsed_sec']:.1f} seconds")
    st.html("""
    <style>
      .stMainBlockContainer {max-width:1180px; padding-top:3.25rem; padding-bottom:4rem}
      .ag-header {padding:clamp(.5rem,1.5vw,1.1rem) 0 1.45rem; border-bottom:1px solid #cad6d6; margin-bottom:.45rem}
      .ag-brand {display:flex; align-items:center; gap:.55rem; color:#176757;
                 font:700 .86rem/1.2 "Work Sans",system-ui,sans-serif; letter-spacing:.06em}
      .ag-mark {display:inline-flex; align-items:center; gap:3px; height:21px}
      .ag-mark i {display:block; width:4px; height:11px; background:#0f7966; transform:skewY(-12deg)}
      .ag-mark i:nth-child(2) {height:20px} .ag-mark i:nth-child(3) {height:14px}
      .ag-header h1 {font:700 clamp(2.05rem,4.5vw,3.45rem)/1.08 "Work Sans",system-ui,sans-serif;
                     margin:.48rem 0 0; padding:0; color:#132e39; letter-spacing:-.055em}
      .ag-header p {color:#48616a; margin:.65rem 0 0; font-size:1.04rem; max-width:70ch; overflow-wrap:anywhere}
      .st-key-testcontrols {border-top:3px solid #167361; padding-top:.8rem}
      .ag-preview {background:#173d45; border-radius:12px; color:#fff;
                   padding:clamp(1rem,2.2vw,1.65rem); font-family:"Work Sans",system-ui,sans-serif}
      .ag-preview h3 {font-size:1.32rem; font-weight:650; margin:0; padding:0; color:#fff}
      .ag-preview p {color:#d1e4e1; font-size:.9rem; line-height:1.5; margin:.28rem 0 0}
      .ag-stats {display:grid; grid-template-columns:repeat(3,1fr); gap:.6rem; margin:.95rem 0}
      .ag-stats dt {font-size:.78rem; line-height:1.3; color:#c6ddd9}
      .ag-stats dd {margin:.1rem 0 0; font-variant-numeric:tabular-nums; color:white;
                    font-size:clamp(1.25rem,2.1vw,1.68rem); line-height:1.2; font-weight:650}
      .ag-bars {height:64px; display:flex; align-items:flex-end; gap:3px;
                border-bottom:1px solid #90aaa9; margin:.65rem 0 .15rem}
      .ag-bars i {background:#89d8c0; flex:1; min-width:0; border-radius:2px 2px 0 0}
      .ag-axis {display:flex; justify-content:space-between; color:#d1e4e1; font-size:.76rem}
      .ag-profile {margin:.8rem 0 0; padding-top:.65rem; border-top:1px solid #527377}
      .ag-profile figcaption {font-size:.86rem; line-height:1.4; color:#e9f5f2}
      .ag-profile b {color:white}
      .ag-prompt {background:#f1f6f4; border-left:3px solid #17806d; padding:1rem 1.1rem; color:#314b53}
      [data-testid="stMetric"] {border-top:2px solid #3e8375; background:#eff4f2;
          padding:.7rem .9rem; border-radius:0 0 6px 6px}
      [data-testid="stMetricValue"] {font-variant-numeric:tabular-nums}
      .ag-prompt strong {display:block; color:#18373c; margin-bottom:.3rem}
      @media (max-width:640px) {
        .stMainBlockContainer {padding-top:4.2rem}
        .ag-header {padding-bottom:1rem}
        .ag-bars {height:48px}
      }
    </style>
    """ + f"""
    <header class="ag-header">
      <div class="ag-brand"><span class="ag-mark" aria-hidden="true"><i></i><i></i><i></i></span>FEEDER-24</div>
      <h1>{title}</h1><p>{subheading}</p>
    </header>
    """)


def input_key(mode, source):
    if mode == "Upload ZIP":
        return (mode, source.file_id)
    path = Path(source).expanduser().resolve()
    if mode == "Example":
        return (mode, str(path), path.stat().st_mtime_ns)
    test = path / "test" if (path / "test/task_a_rows.csv").is_file() else path
    files = set(test.glob("*.csv"))
    for parent in (test.parent, MODEL_DIR):
        files.update(p for p in (parent / "feeders.csv", parent / "calendar.csv") if p.is_file())
    signature = []
    for file in sorted(files):
        stat = file.stat()
        signature.append((str(file), stat.st_mtime_ns, stat.st_size))
    return (mode, str(test), tuple(signature))


def preview(mode, source):
    try:
        key = input_key(mode, source)
        cached = st.session_state.get("input_preview")
        if cached and cached[0] == key:
            return cached[1:]
        info = inspect_input(mode, source)
    except INPUT_ERRORS as exc:
        return None, str(exc)
    st.session_state.input_preview = (key, info, "")
    return info, ""


def show_profile(info):
    windows = info["windows"]
    dates = sorted({w["date"] for w in windows})
    date_text = str(dates[0]) if len(dates) == 1 else f"{dates[0]} to {dates[-1]}"
    window = str(windows[0]["window_id"])
    stations = info["supply_profiles"][window]
    station = sorted(stations)[0]
    values = stations[station]
    bars = []
    scale = max(max(values), 0.001)
    for hour, value in enumerate(values):
        bars.append(f'<i style="height:{100 * value / scale:.2f}%" title="{hour:02}:00 · {value:.2f} MW"></i>')
    trip_rows = info["task_a_rows"]
    hourly_rows = info["task_b_rows"]
    st.html(f"""
      <aside class="ag-preview" aria-label="Dataset preview">
        <h3>Dataset preview</h3><p>{html.escape(date_text)} · Pakistan time</p>
        <dl class="ag-stats">
          <div><dt>Windows</dt><dd>{info["window_count"]:,}</dd></div>
          <div><dt>Stations</dt><dd>{info["station_count"]:,}</dd></div>
          <div><dt>Feeders</dt><dd>{info["feeder_count"]:,}</dd></div>
        </dl>
        <p>{trip_rows:,} trip blocks &nbsp;·&nbsp; {hourly_rows:,} feeder-hours</p>
        <figure class="ag-profile">
          <figcaption><b>Available supply · {html.escape(str(station))}</b><br>
            {html.escape(str(windows[0]["date"]))} · {min(values):.2f}–{max(values):.2f} MW</figcaption>
          <div class="ag-bars" aria-hidden="true">{''.join(bars)}</div>
          <div class="ag-axis" aria-hidden="true"><span>00:00</span><span>12:00</span><span>23:00</span></div>
        </figure>
      </aside>
    """)


def live_run(mode, source, label, answers):
    with prepare_input(mode, source) as prepared, tempfile.TemporaryDirectory(prefix="agy-test-") as scratch:
        out = Path(scratch)
        summary = run_inference(prepared.test, MODEL_DIR, out, prepared.static)
        panels = load_station_views(prepared.test, out)
        return {
            "run_id": uuid.uuid4().hex, "input_key": input_key(mode, source), "source": label,
            "windows": panels["windows"], "stations": panels["stations"], "views": panels["station_views"],
            "summary": summary, "files": {name: (out / name).read_bytes() for name in OUTPUTS},
            "scoring_inputs": scoring_inputs(prepared), "example_answers": answers,
        }


def select_input():
    mode = st.segmented_control("Input source", ("Example", "Upload ZIP", "Local folder"),
                                default="Example", required=True, key="source_mode")
    if mode == "Example":
        case = st.selectbox("Test case", list(SCENARIOS), format_func=lambda key: SCENARIOS[key][0], key="scenario")
        label, description = SCENARIOS[case]
        st.caption(description)
        return mode, ROOT / "examples" / f"{case}_window.zip", label, ROOT / "examples" / f"{case}_answers.zip"
    if mode == "Local folder":
        value = st.text_input("Organizer folder", value=default_folder(), placeholder="Path to data/ or test/",
                              key="input_folder").strip()
        return mode, value, value, None
    upload = st.file_uploader("Organizer ZIP", type=["zip"], key="input_zip",
                              help="Choose one test folder. Put feeders.csv and calendar.csv beside it to use your own catalog.")
    return mode, upload, upload.name if upload else "", None


def set_screen(screen):
    st.session_state.test_screen = screen


def test_setup(previous):
    controls, chart = st.columns([1.08, 1], gap="large")
    with controls, st.container(key="testcontrols"):
        st.subheader("Choose test data")
        mode, source, label, answer_path = select_input()
        info, error = preview(mode, source) if source else (None, "")
        if error:
            st.error(error)
        elif info and info["static_source"] == "bundled":
            st.caption("Using AGY’s bundled feeder catalog and calendar.")
        run = st.button("Run test", type="primary", disabled=info is None, key="run",
                        help="Generate fresh forecasts for the selected input.")
        if mode == "Example" and info:
            with st.expander("Download this test case"):
                st.caption("Use the input ZIP to run AGY. Use the answer key to score its predictions.")
                inputs, labels = st.columns(2)
                inputs.download_button("Input ZIP", source.read_bytes(), file_name=source.name,
                                       mime="application/zip", on_click="ignore")
                labels.download_button("Answer key ZIP", answer_path.read_bytes(), file_name=answer_path.name,
                                       mime="application/zip", on_click="ignore")
        if previous:
            st.button("Back to last result", on_click=set_screen, args=("results",))
    with chart:
        if info:
            show_profile(info)
        else:
            st.html('<aside class="ag-prompt"><strong>Dataset preview</strong>Choose a valid input to check the target dates, feeder count and supply before running AGY.</aside>')
    if run:
        try:
            with st.spinner("Running AGY forecasts and scheduling station demand…", show_time=True):
                result = live_run(mode, source, label, answer_path.read_bytes() if answer_path else None)
        except Exception as exc:
            st.error(f"Test failed. {exc}")
        else:
            st.session_state.last_result = result
            set_screen("results")
            st.rerun()


def main():
    st.set_page_config(page_title="FEEDER-24 · AGY test bench", layout="wide")
    previous = st.session_state.get("last_result")
    if previous and "run_id" not in previous:
        previous = None
    if previous and st.session_state.get("test_screen") == "results":
        page_header(previous)
        st.button("New test", on_click=set_screen, args=("setup",))
        render_results(previous)
    else:
        page_header()
        test_setup(previous)


if __name__ == "__main__":
    main()
