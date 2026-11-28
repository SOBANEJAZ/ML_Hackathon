"""Browse and score the output of a single completed AGY inference run."""
from io import BytesIO
import math
from zipfile import ZIP_DEFLATED, ZipFile

import altair as alt
import pandas as pd
import streamlit as st


TASK_FILES = ('submission_a.csv', 'submission_b.csv', 'submission_c.csv')


def _display(value, precision=3):
    return f'{value:,.{precision}f}' if value is not None and math.isfinite(value) else 'N/A'


def _ranges(hours):
    spans = []
    start = None
    for hour, active in enumerate([*hours, False]):
        if active and start is None:
            start = hour
        elif not active and start is not None:
            spans.append(f'{start:02}:00–{hour:02}:00')
            start = None
    return ', '.join(spans) or 'None'


def _score(result, answer_key):
    from mvp.scoring import score_predictions

    return score_predictions(answer_key, result['files'], **result['scoring_inputs'])


def _current_score(result):
    cache = st.session_state.get('agy_run_scores')
    if cache is None or cache['run_id'] != result['run_id']:
        cache = {'run_id': result['run_id'], 'report': None, 'source': None, 'error': None}
        st.session_state['agy_run_scores'] = cache
        if result.get('example_answers'):
            try:
                cache['report'] = _score(result, result['example_answers'])
                cache['source'] = 'Bundled synthetic answer key'
            except ValueError as exc:
                cache['error'] = str(exc)
    return cache


def _prediction_diagnostics(summary):
    risk, demand, plan = (summary[f'task_{key}'] for key in 'abc')
    st.markdown('#### Forecast summary')
    first, second, third = st.columns(3)
    first.metric('Flagged trip blocks', f"{risk['flagged_count']:,} / {risk['rows']:,}")
    second.metric('Mean forecast demand', f"{demand['mean_mw']:.2f} MW")
    third.metric('Scheduled feeder-hours off', f"{plan['total_shed_feeder_hours']:,}")
    st.caption(f"Demand ranges from {demand['min_mw']:.2f} to {demand['max_mw']:.2f} MW per feeder-hour. "
               f"Critical feeder-hours scheduled off: {plan['critical_shed_violations']:,}.")


def _answer_input(result, cache):
    st.markdown('#### Score against your answers')
    st.caption('Upload a ZIP with task_a_truth.csv (row_id, trip) and task_b_truth.csv (row_id, demand_mw). '
               'The rows must match this run. Scoring reuses the completed predictions.')
    run_id = result['run_id']
    upload = st.file_uploader('Answer-key ZIP', type=['zip'], key=f'agy_answers_{run_id}')
    if st.button('Score this run', disabled=upload is None, key=f'agy_score_{run_id}'):
        try:
            with st.spinner('Checking row IDs and scoring predictions…'):
                report = _score(result, upload.getvalue())
        except ValueError as exc:
            cache['error'] = str(exc)
        else:
            cache.update(report=report, source=upload.name, error=None)
    feedback = st.empty()
    if cache['error']:
        feedback.error(cache['error'])


def _error_table(records, columns):
    frame = pd.DataFrame.from_records(records)[list(columns)].rename(columns=columns)
    st.dataframe(frame, hide_index=True, width='stretch')


def _test_scores(result):
    cache = _current_score(result)
    metrics = st.container()
    if not result.get('example_answers') or cache['error']:
        _answer_input(result, cache)
    with metrics:
        if cache['report'] is None:
            st.caption('Accuracy and replay cost require an answer key for these rows.')
            _prediction_diagnostics(result['summary'])
        else:
            _show_scores(cache['report'], cache['source'])


def _show_scores(report, source):
    risk, demand, dispatch = report['task_a'], report['task_b'], report['task_c']
    st.caption(f"Answers used: {source}")
    auc, f1, rmse, cost = st.columns(4)
    auc.metric('Trip ROC-AUC', _display(risk['roc_auc']), help='How well trip probabilities rank blocks. Higher is better.')
    f1.metric('Trip F1', _display(risk['f1']), help='Uses the binary trip flags issued by the model. Higher is better.')
    rmse.metric('Demand RMSE', f"{_display(demand['rmse_mw'])} MW", help='Root mean squared error across feeder-hours. Lower is better.')
    cost.metric('Dispatch cost', _display(dispatch['cost'], 2), help='Total priority-weighted replay cost and penalties. Lower is better.')
    st.caption(f"Demand R²: {_display(demand['r2'])} · Overloaded station-hours: {dispatch['overload_hours']:,} · "
               f"Scheduled feeder-hours off: {dispatch['shed_feeder_hours']:,}.")
    if risk['roc_auc'] is None:
        st.caption('ROC-AUC requires both trip and non-trip blocks in the answer key.')
    with st.expander('Largest demand errors and missed trips'):
        st.caption(f"Trip alerts caught {risk['true_positives']:,} of {risk['positive_blocks']:,} recorded trips, "
                   f"with {risk['false_positives']:,} false alerts. Each table shows up to 20 rows.")
        st.markdown('**Largest demand errors**')
        if report['high_errors']:
            _error_table(report['high_errors'], {'date':'Target day', 'grid_station':'Station', 'feeder_id':'Feeder', 'hour':'Hour (PKT)',
                                                'actual_mw':'Actual MW', 'forecast_mw':'Forecast MW', 'error_mw':'Forecast − actual MW'})
        else:
            st.caption('No demand errors to display.')
        st.markdown('**Actual trips without a model alert**')
        if report['missed_trips']:
            missed = [dict(row, time=f"{int(row['block'])*6:02}:00–{(int(row['block'])+1)*6:02}:00",
                           percent=f"{float(row['trip_prob']):.1%}") for row in report['missed_trips']]
            _error_table(missed, {'date':'Target day','grid_station':'Station','feeder_id':'Feeder','time':'Block (PKT)','percent':'Trip probability'})
        else:
            st.caption('All recorded trips received an alert.')
    with st.expander('Dispatch replay by station and day'):
        replay = sorted(report['station_days'], key=lambda row: row['cost'], reverse=True)
        if replay:
            _error_table(replay, {'date':'Target day','grid_station':'Station','cost':'Replay cost',
                                 'overload_hours':'Overloaded hours','shed_feeder_hours':'Feeder-hours off',
                                 'penalties':'Penalties'})


def _station_view(result):
    run_id = result['run_id']
    station_key = f'agy_station_{run_id}'
    window_key = f'agy_window_{run_id}'
    station_col, day_col = st.columns(2)
    station = station_col.selectbox('Grid station', result['stations'], key=station_key)
    dates = {w['window_id']: str(w['date']) for w in result['windows']
             if f"{w['window_id']}:{station}" in result['views']}
    if not dates:
        st.info('This station has no forecast windows in this run.')
        return
    if st.session_state.get(window_key) not in dates:
        st.session_state[window_key] = next(iter(dates))
    selected = day_col.selectbox('Target day', list(dates), format_func=lambda w: f'{dates[w]} · window {w}', key=window_key)
    view = result['views'][f'{selected}:{station}']
    feeders = view['feeders']
    minimum = min(view['headroom_mw'])
    low_hour = view['hours'][view['headroom_mw'].index(minimum)]
    alerts = sum(int(block['trip_flag']) for feeder in feeders for block in feeder['blocks'])
    headroom, flags, off = st.columns(3)
    headroom.metric('Minimum headroom', f'{minimum:.2f} MW', help=f'At {low_hour:02}:00 PKT. Headroom is available supply minus pickup-adjusted online draw.')
    flags.metric('Flagged feeder-blocks', f'{alerts:,}')
    off.metric('Feeder-hours scheduled off', f"{sum(sum(f['shed_h']) for f in feeders):,}")
    excess = [value < -1e-8 for value in view['headroom_mw']]
    if any(excess):
        st.warning(f'Forecast online draw exceeds supply during {_ranges(excess)} PKT. The largest forecast deficit is {-minimum:.2f} MW at {low_hour:02}:00.')
    hourly = pd.DataFrame({'Hour':view['hours'], 'Full-service demand':view['uncontrolled_mw'],
                           'Available supply':view['available_mw'], 'Scheduled online draw':view['net_load_mw']})
    series = list(hourly.columns[1:])
    chart = alt.Chart(hourly.melt('Hour', var_name='Series', value_name='MW')).mark_line(point=True).encode(
        x=alt.X('Hour:Q', title='Hour (PKT)', axis=alt.Axis(tickMinStep=1)),
        y=alt.Y('MW:Q', title='Power (MW)'),
        color=alt.Color('Series:N', scale=alt.Scale(domain=series, range=['#2467a7','#a55416','#007866']), legend=alt.Legend(orient='bottom', title=None)),
        strokeDash=alt.StrokeDash('Series:N', legend=None),
        tooltip=['Hour:Q','Series:N',alt.Tooltip('MW:Q', format='.2f')],
    ).interactive(bind_y=False)
    st.markdown('#### Hourly power')
    st.altair_chart(chart, width='stretch')
    hourly['Headroom (MW)'] = view['headroom_mw']
    hourly['Supply status'] = ['Over supply' if gap else 'Within supply' for gap in excess]
    hourly['Feeders scheduled off'] = [', '.join(f['feeder_id'] for f in feeders if f['shed_h'][h]) or 'None' for h in view['hours']]
    with st.expander('Hourly dispatch table (MW)'):
        st.dataframe(hourly, hide_index=True, width='stretch')
    st.markdown('#### Feeder trip risk and planned outages')
    only_flags = st.checkbox('Show only feeders with a flagged block', key=f'agy_filter_{run_id}')
    rows = []
    for f in feeders:
        blocks = f['blocks']
        if only_flags and not any(b['trip_flag'] for b in blocks):
            continue
        row = {'Feeder':f['feeder_id'], 'Critical':'Yes' if f['critical'] else 'No'}
        for b in blocks:
            start=6*int(b['block'])
            row[f'{start:02}–{start+6:02}'] = f"{b['trip_prob']:.1%}" + (' · flagged' if b['trip_flag'] else '')
        row['Scheduled off (PKT)'] = _ranges(f['shed_h'])
        rows.append(row)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    else:
        st.caption('No feeders at this station have a flagged block for the selected day.')


def _downloads(result):
    files = result['files']
    run_id = result['run_id']
    st.markdown('#### Download this AGY run')
    st.caption('The ZIP contains the three CSVs from this run, in organizer submission format.')
    bundle = st.session_state.get('agy_result_zip')
    if bundle is None or bundle[0] != run_id:
        output = BytesIO()
        with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
            for name in TASK_FILES:
                archive.writestr(name, files[name])
        bundle = (run_id, output.getvalue())
        st.session_state['agy_result_zip'] = bundle
    st.download_button('Download all three CSVs (.zip)', bundle[1], file_name='agy_predictions.zip',
                       mime='application/zip', type='primary', key=f'agy_zip_{run_id}', on_click='ignore')
    for column, name in zip(st.columns(3), TASK_FILES):
        column.download_button(name, files[name], file_name=name, mime='text/csv',
                               key=f'agy_file_{run_id}_{name}', on_click='ignore')


def render_results(result):
    """Render the latest completed run and score its immutable prediction bytes when answers exist."""
    scores, station, downloads = st.tabs(['Test scores','Station explorer','Downloads'])
    with scores:
        _test_scores(result)
    with station:
        _station_view(result)
    with downloads:
        _downloads(result)
