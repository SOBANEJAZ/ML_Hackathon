# FEEDER-24 · AGY

AGY forecasts unplanned feeder trips and hourly demand, then schedules station load shedding. One Python process loads its fitted tree and neural estimators and writes predictions for all three tasks.

## Test AGY in Streamlit

From the repository root with Python 3.12 and a POSIX shell:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-streamlit.txt
.venv/bin/python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. Under **Example**, choose **Tight supply**, **Meter disruptions**, or **Seasonal demand**. The preview shows the actual test windows, stations, feeders and hourly supply. Click **Run test** to generate predictions and score the example against its synthetic answer key.

- **Test scores** shows trip ROC-AUC and F1, demand RMSE in MW, and the cost of replaying AGY’s dispatch against known demand. Inspect missed trips and the largest demand errors.
- **Station explorer** shows demand, supply, forecast headroom, trip alerts and scheduled outages for a station and day.
- **Downloads** provides the three prediction CSVs individually or together as a ZIP.

For your own data, select **Upload ZIP** or **Local folder**. Put `feeders.csv` and `calendar.csv` beside `test/`. The [example input ZIP](examples/tight_supply_window.zip) shows the layout. After a run, you can score your own labels by uploading a separate ZIP with `task_a_truth.csv` (`row_id,trip`) and `task_b_truth.csv` (`row_id,demand_mw`). Each file must cover exactly its task’s query IDs. [Example answer key](examples/tight_supply_answers.zip)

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
