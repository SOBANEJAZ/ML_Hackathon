# FEEDER-24 · AGY

AGY forecasts unplanned feeder trips and hourly demand, then schedules station load shedding. One Python process loads its fitted tree and neural estimators and writes predictions for all three tasks.

## Test AGY in Streamlit

From the repository root with Python 3.12 and a POSIX shell:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-streamlit.txt
.venv/bin/python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. Select **Example** and click **Run forecast** to test a synthetic day with constrained supply. Choose a grid station and target day to inspect hourly demand, available supply, pickup-adjusted draw, six-hour trip flags and the planned switching schedule. Download the three CSVs for that run.

Choose **Upload ZIP** or **Local folder** to run your own organizer-format data. The ZIP may contain a parent directory. Place `feeders.csv` and `calendar.csv` beside `test/`. The [example ZIP](examples/tight_supply_window.zip) shows the layout.

## Run from the command line

For CLI use, install `requirements.txt` in a Python 3.12 environment. Set `DATA` to a folder containing the feeder catalog, calendar and test inputs.

```bash
DATA=/absolute/path/to/data
python predict.py --test "$DATA/test" --static "$DATA" --out results
```

Open `results/summary.json` for runtime, output counts and critical-feeder checks. The same command is available as `python -m src.predict` with `--input-dir`, `--static-dir` and `--output-dir`.

| File | Contents |
| --- | --- |
| `submission_a.csv` | Trip probability and flag per feeder and six-hour block |
| `submission_b.csv` | Full-service demand in MW per feeder-hour |
| `submission_c.csv` | Planned shedding decision per feeder-hour |

[Evaluator guide](EVALUATOR_GUIDE.html) · [Model card](MODEL_CARD.md) · [Submission CSVs](submissions/) · [Optional refit instructions](training/TRAINING.md)

To read the evaluator guide offline, open `EVALUATOR_GUIDE.html` in a browser from the downloaded repository.
