# FEEDER-24 hybrid release

**Start with the [evaluator guide](EVALUATOR_GUIDE.html)** for a worked station decision, reproducible inference commands, the implementation and tech stack, and validation results. To see the rendered guide, [download the hybrid branch ZIP](https://github.com/SOBANEJAZ/ML_Hackathon/archive/refs/heads/hybrid.zip), extract it, and open `EVALUATOR_GUIDE.html` in a browser. Keep it beside the extracted folders so its dashboard, CSV and source links work offline. The guide describes [submitted model revision `dfd2704`](https://github.com/SOBANEJAZ/ML_Hackathon/tree/dfd27048a325d89ed186b0dc8c849e1058f2be77).

Run the three fitted component models and produce one trip-risk forecast, one demand forecast, and one shedding schedule for the selected organizer input folder. The hybrid control room runs locally. Open `submissions/dashboard.html` for the organizer’s published test inputs or generate a new view with the command below.

## Install

Check out the `hybrid` branch or extract the code ZIP. Run these commands from the project root with Python 3.12 and a POSIX shell. Each model has its own tested dependency set. The AGY environment also runs the hybrid coordinator. The setup downloads the Python packages once. All subsequent inference and dashboard use works offline.

```bash
for model in agy codex retro; do
  python3.12 -m venv ".venvs/$model"
  ".venvs/$model/bin/python" -m pip install -r "components/$model/requirements.txt"
done
```

Windows environments use `.venvs/<model>/Scripts/python.exe`. The controller discovers both arrangements. To use existing environments, pass `--python-agy`, `--python-codex`, and `--python-retro`, or set `FEEDER24_AGY_PYTHON`, `FEEDER24_CODEX_PYTHON`, and `FEEDER24_RETRO_PYTHON` to their absolute interpreter paths.

## Forecast and browse

Set `DATA` to the directory that holds `feeders.csv`, `calendar.csv` and the organizer’s `test/` folder. The `--test` option also accepts a separate folder of new target queries and histories. Pass their matching catalog and calendar using `--static`.

```bash
DATA=/absolute/path/to/data
.venvs/agy/bin/python predict.py --test "$DATA/test" --static "$DATA" --out results
```

Open `results/dashboard.html`. Use the station and day selectors to inspect demand, supply, pickup-adjusted online draw, trip probabilities and flags for each six-hour block, and planned shedding intervals. Each download link opens the matching CSV beside the dashboard. The three CSVs in `results/` are the organizer uploads. Keep all four files together when sharing the view.

`results/run.json` records elapsed time and the native component timings. Pass `--keep-components /path/to/output` to retain each component’s separate forecasts and logs. The default discards those intermediates after producing the hybrid forecasts.

## Reuse component forecasts

For benchmarking against previously verified component runs on the same input rows, import the combiner from the extracted release and supply one output folder per model.

```python
from pathlib import Path
from combine import combine_from_folders

data = Path("/path/to/data")
runs = Path("/path/to/verified/component/runs")
folders = {name: runs / name for name in ("agy", "codex", "retro")}
combine_from_folders(data / "test", data, folders, Path("combined"), dashboard=True)
```

The combiner matches opaque row IDs to the organizer queries, verifies binary flags, probabilities and nonnegative demand, and writes in query order. The component source archives are identified by SHA-256 in `components/SOURCE_SHA256SUMS`. Their individual model cards are under `components/`.

The `validation/` directory contains the weight-sensitivity results, demand and dispatch development checks, and the method-selection notes.
