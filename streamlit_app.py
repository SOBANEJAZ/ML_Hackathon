"""Local station-day tester for the fitted AGY FEEDER-24 model."""
from pathlib import Path, PurePosixPath
import os
import shutil
import tempfile
from zipfile import BadZipFile, ZipFile

import altair as alt
import pandas as pd
import streamlit as st

from mvp.station_view import MODEL_DIR, load_station_views
from src.predict import run_inference


ROOT = Path(__file__).resolve().parent
EXAMPLE = ROOT / 'examples/tight_supply_window.zip'
REQUIRED = ('meter_readings.csv', 'trip_log.csv', 'shedding_log.csv', 'weather.csv',
            'station_supply.csv', 'task_a_rows.csv', 'task_b_rows.csv')
STATIC = ('feeders.csv', 'calendar.csv')
SAMPLES = tuple(f'sample_submission_{task}.csv' for task in 'abc')
OUTPUTS = tuple(f'submission_{task}.csv' for task in 'abc')


def default_folder():
    configured = os.environ.get('FEEDER24_TEST_DIR')
    if configured:
        return configured
    candidates = [ROOT / 'data/test', ROOT / 'Start/data/test']
    if ROOT.parent.name == '.worktrees':
        candidates.append(ROOT.parent.parent / 'Start/data/test')
    return next((str(p) for p in candidates if (p / REQUIRED[0]).is_file()), '')


def local_input(text):
    folder = Path(text).expanduser()
    if (folder / 'test/task_a_rows.csv').is_file():
        folder = folder / 'test'
    if not folder.is_dir():
        raise ValueError(f'Folder does not exist: {folder}')
    missing = [name for name in REQUIRED if not (folder / name).is_file()]
    if missing:
        raise ValueError('Missing organizer files: ' + ', '.join(missing))
    return folder


def archive_input(source, destination):
    """Copy only the selected query folder and its matching static tables."""
    if hasattr(source, 'seek'):
        source.seek(0)
    with ZipFile(source) as archive:
        files = {}
        for entry in archive.infolist():
            name = PurePosixPath(entry.filename)
            if entry.is_dir() or name.is_absolute() or '..' in name.parts or '__MACOSX' in name.parts:
                continue
            if name.name in (*REQUIRED, *SAMPLES, *STATIC):
                if name in files:
                    raise ValueError(f'Duplicate archived file: {name}')
                files[name] = entry
        folders = [name.parent for name in files if name.name == 'task_a_rows.csv']
        if len(folders) != 1:
            raise ValueError('Select a ZIP containing one organizer test folder.')
        folder = folders[0]
        test = destination / 'test'
        test.mkdir()
        for name in (*REQUIRED, *SAMPLES):
            key = folder / name
            if key in files:
                with archive.open(files[key]) as source_file, (test / name).open('wb') as target_file:
                    shutil.copyfileobj(source_file, target_file)
        catalog = next((base for base in (folder, folder.parent) if all(base / f in files for f in STATIC)), None)
        if catalog is not None:
            for name in STATIC:
                with archive.open(files[catalog / name]) as source_file, (destination / name).open('wb') as target_file:
                    shutil.copyfileobj(source_file, target_file)
    return local_input(test)


def live_run(mode, source, label):
    with tempfile.TemporaryDirectory(prefix='feeder24-station-') as scratch:
        working = Path(scratch)
        test = local_input(source) if mode == 'Local folder' else archive_input(source, working)
        out = working / 'results'
        summary = run_inference(test, MODEL_DIR, out)
        payload = load_station_views(test, out)
        return dict(source=label, windows=payload['windows'], stations=payload['stations'],
                    views=payload['station_views'], summary=summary,
                    files={name: (out / name).read_bytes() for name in OUTPUTS})


def hour_ranges(hours):
    intervals = []
    begin = None
    for h, off in enumerate([*hours, 0]):
        if off and begin is None:
            begin = h
        if not off and begin is not None:
            intervals.append(f'{begin:02}:00–{h:02}:00')
            begin = None
    return ', '.join(intervals) or 'None'


def station_view(result):
    first, second = st.columns(2)
    if st.session_state.get('station') not in result['stations']:
        st.session_state['station'] = result['stations'][0]
    station = first.selectbox('Grid station', result['stations'], key='station')
    dates = {w['window_id']: str(w['date']) for w in result['windows']
             if f"{w['window_id']}:{station}" in result['views']}
    if not dates:
        st.info('This station has no forecast windows in the current run.')
        return
    if st.session_state.get('window') not in dates:
        st.session_state['window'] = next(iter(dates))
    selected = second.selectbox('Target day', list(dates), format_func=lambda w: f'{dates[w]} · window {w}', key='window')
    view = result['views'][f'{selected}:{station}']
    st.subheader('Hourly power')
    hourly = pd.DataFrame({'Hour': view['hours'], 'Full-service demand': view['uncontrolled_mw'],
                           'Available supply': view['available_mw'], 'Scheduled online draw': view['net_load_mw']})
    curves = hourly.melt('Hour', var_name='Series', value_name='MW')
    chart = alt.Chart(curves).mark_line(point=True).encode(
        x=alt.X('Hour:Q', title='Hour (PKT)', axis=alt.Axis(tickMinStep=1)), y=alt.Y('MW:Q', title='Power (MW)'),
        color=alt.Color('Series:N', scale=alt.Scale(domain=list(hourly.columns[1:]), range=['#22658a', '#b85c20', '#087c66']),
                        legend=alt.Legend(orient='bottom', title=None)),
        strokeDash=alt.StrokeDash('Series:N', legend=None), tooltip=['Hour:Q', 'Series:N', alt.Tooltip('MW:Q', format='.2f')],
    ).interactive(bind_y=False)
    st.altair_chart(chart, width='stretch')
    hourly['Headroom'] = view['headroom_mw']
    hourly['Feeders scheduled off'] = [', '.join(f['feeder_id'] for f in view['feeders'] if f['shed_h'][hour]) or 'None'
                                       for hour in view['hours']]
    with st.expander('Hourly dispatch table (MW)'):
        st.dataframe(hourly, hide_index=True, width='stretch')
    st.subheader('Feeder trip risk and planned outages')
    st.caption('Times use PKT. Flagged blocks are the model’s six-hour trip alerts. Planned outages are separate hourly commands.')
    rows = []
    for feeder in view['feeders']:
        row = {'Feeder': feeder['feeder_id'], 'Critical': 'Yes' if feeder['critical'] else 'No'}
        for block in feeder['blocks']:
            start = 6 * block['block']
            flag = ' · flagged' if block['trip_flag'] else ''
            row[f'{start:02}–{start + 6:02}'] = f"{block['trip_prob']:.1%}{flag}"
        row['Scheduled off (PKT)'] = hour_ranges(feeder['shed_h'])
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')


def main():
    st.set_page_config(page_title='FEEDER-24 · AGY station tester', layout='wide')
    st.title('AGY station tester')
    st.write('Run the fitted FEEDER-24 model on organizer-format data, then inspect the forecast and shedding plan for one station and day.')
    modes = ['Example', 'Upload ZIP', 'Local folder'] if EXAMPLE.is_file() else ['Local folder', 'Upload ZIP']
    mode = st.radio('Input source', modes, horizontal=True, key='source_mode')
    if mode == 'Example':
        source, label = EXAMPLE, 'Tight-supply example'
        st.caption('One synthetic target day with constrained station supply.')
    elif mode == 'Local folder':
        source = st.text_input('Organizer folder', value=default_folder(), placeholder='Path to data/ or test/', key='input_folder').strip()
        label = source
    else:
        source = st.file_uploader('Organizer ZIP', type=['zip'], help='Include one test folder. Static feeder and calendar files may sit beside it.', key='input_zip')
        label = source.name if source is not None else ''
    if st.button('Run forecast', type='primary', disabled=not source, key='run'):
        try:
            with st.spinner('Running AGY forecasts and planning station dispatch…'):
                result = live_run(mode, source, label)
        except BadZipFile:
            st.error('The uploaded file is not a readable ZIP archive.')
        except Exception as exc:
            st.error(f'Forecast failed: {exc}')
        else:
            st.session_state.last_result = result
    result = st.session_state.get('last_result')
    if result:
        summary = result['summary']
        st.caption(f"Current results: {result['source']} · {summary['n_windows']} target window(s) · {summary['elapsed_sec']:.1f} seconds")
        station_view(result)
        st.subheader('Download this AGY run')
        for col, name in zip(st.columns(3), OUTPUTS):
            col.download_button(name, result['files'][name], file_name=name, mime='text/csv', on_click='ignore')


if __name__ == '__main__':
    main()
