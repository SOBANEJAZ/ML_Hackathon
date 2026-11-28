# FEEDER-24

Forecast hourly feeder demand, estimate six-hour trip risk and schedule load shedding for the five grid stations in the Technoverse 5.0 challenge. The command-line report shows each feeder’s forecast, the station supply, planned draw with pickup, and the feeders to switch off.

## Run a forecast

Use Python 3.10 or later. The checkout includes the trained model and its feeder catalog. NumPy is the only package dependency.

```sh
python -m pip install -r requirements.txt
python feeder24.py predict --test /path/to/data/test --out run --station GS1 --date 2026-07-08
```

Point `--test` at the folder containing `task_a_rows.csv`, `task_b_rows.csv`, `station_supply.csv` and the four history files. The station and date select the printed report. The CSVs cover every window in that folder. With the report options omitted, the CLI shows the first window and its first station. Use `--window ID` to distinguish windows on the same day.

| File in `run/` | Contents |
| --- | --- |
| `submission_a.csv` | Trip probability and flag for each feeder and six-hour block |
| `submission_b.csv` | Estimated demand in MW for each feeder-hour |
| `submission_c.csv` | Hourly shed instructions, where `1` means switch off |
| `predictions.zip` | The three submission CSVs, ready to extract or download |
| `station_report.txt` | The selected station’s hourly plan and feeder risk table |

On Colab, download `run/predictions.zip` from the Files pane after running the command. For judging, choose the three individual CSVs from the output directory or archive.

## Reproduce training and validation

Use the organizers’ data root containing `feeders.csv`, `calendar.csv` and `train/`.

```sh
python feeder24.py train --data /path/to/data
python -m unittest discover -s tests -v
```

Training writes the deployment model and chronological validation results to `artifacts/`. Prediction loads the saved model and reads a fresh test folder. Its packaged calendar covers dates through 30 November 2026. Later dates default to ordinary days for the holiday and Ramadan features.

Model choices, the classification cutoff and the scheduling replay are documented in the [model card](MODEL_CARD.md).
