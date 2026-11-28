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

## Run the GPU comparison

The completed NVIDIA L4 run kept the published model. The frozen candidate improved feeder demand RMSE by 0.13% in June and increased simulated shedding cost by 8.96%. The faster CPU planner ships on this branch. [Scores and decision](MODEL_CARD.md#colab-gpu-result)

From this branch, build the input bundle and launch the experiment with your signed-in Google Colab CLI.

```sh
python tools/package_colab.py --data /path/to/data
python tools/run_colab.py
```

The launcher uses one new session. It tries L4, A100 and T4 when Colab reports a capacity limit. Use `--gpu T4` to request a specific accelerator. The launcher downloads `codex-feeder24-gpu-result.zip` beside the checkout and stops the session. A failed training run includes its log in the downloaded ZIP. The [Colab notebook](notebooks/feeder24_gpu.ipynb) accepts the same input ZIP.

The search compares the published trip classifier and demand curves with CatBoost trees of depths 4, 6 and 8. It scores August and October 2025 and March 2026. Each fold fits on earlier dates and uses the preceding 28 days to select tree counts and trip thresholds. The two best demand blends and the baseline go through the station replay. Every candidate sees the same baseline-derived budget and the same observed feeder roster.

Each historical forecast uses the same seven-day view as a fresh test window. At the start of that view, meter cleaning uses the first visible hour’s voltage, load and outage record. This keeps an outage on the preceding day from changing a feature.

The optimizer freezes the configuration with the largest mean relative gain across the three tasks that also wins at least two development months. May calibrates the frozen configuration. One June comparison determines which model ships in the results. The optimizer records the selected artifact, all three prediction CSVs, GPU model, model sizes, and five paired CPU inference timings.

To test the downloaded artifact on another window, extract the result and use its model path.

```sh
unzip ../codex-feeder24-gpu-result.zip -d gpu-result
python feeder24.py predict --test /path/to/fresh/test --model gpu-result/feeder24.npz --out fresh-run
```

On an existing GPU machine with NumPy and CatBoost installed, the same experiment runs through `python feeder24.py optimize --data /path/to/data --out gpu-result --device GPU`. A retry with matching inputs reuses the frozen recipe and any completed June confirmation.
