# 01 · Codex (FEEDER-24 Pure-NumPy Release)

> Part of the unified FEEDER-24 repository. See the [root README](../README.md) or [Model Usage Guide](../docs/MODEL_GUIDE.md) to compare all four models in the Streamlit control room (`streamlit run app.py`).

Forecast hourly feeder demand, estimate six-hour trip risk and schedule load shedding for the five grid stations in the Technoverse 5.0 challenge. The command-line report shows each feeder’s forecast, the station supply, planned draw with pickup, and the feeders to switch off.

The current release processes all 15 public windows in a median of **1.86 seconds** on the Colab CPU. The latest L4 experiment trained 28 challenger models. January and April checks retained the published weights. Faster meter parsing and schedule ranking cut inference time by 20.2% with identical CSVs. [Model card](MODEL_CARD.md) · [Submission ZIP](submissions/predictions.zip)

## Run a forecast

Use Python 3.10 or later. From this directory (`01_codex/`), the checkout includes the trained model (`artifacts/feeder24.npz`) and its feeder catalog. NumPy is the only package dependency.

```sh
cd 01_codex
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

## Test the saved model

```sh
python -m unittest discover -s tests -v
python feeder24.py predict --test /path/to/data/test --out run
```

The tests cover midnight cutoffs, outage cleaning, new windows, row order, critical feeders and the scoring rules. Installing CatBoost also enables the test that compares the exported trees with native CatBoost predictions. The packaged holiday calendar runs through 30 November 2026. Later dates use ordinary-day holiday and Ramadan flags.

## Reproduce the Colab experiment

From this branch, run these commands with the signed-in Google Colab CLI. Set `--data` to the organizers’ folder containing `feeders.csv`, `calendar.csv`, `train/` and `test/`.

```sh
python tools/package_colab.py --experiment components --data /path/to/data
python tools/run_colab.py --bundle ../codex-feeder24-components-input.zip --result ../feeder24-replay.zip
```

The packager includes the reference model and inference code from commit `6d722a7`. The launcher allocates a GPU, verifies inputs, runs the tests, trains CatBoost and times full CPU inference. It downloads the model, submissions, scores and log to the requested ZIP, then releases the GPU. Choose a fresh result filename for another run. GPU training can produce slightly different fits between runs.

To check a downloaded run locally, keep its original input ZIP and repeat the launcher command with `--verify-only`. It verifies the recorded scores, timing decision, model and prediction hashes. This check runs entirely on the downloaded files.

July, September and November 2025 selected one candidate per task. January and April 2026 tested those frozen choices. For each month, the preceding 28 days calibrated the models and earlier dates supplied training examples. Every forecast used the preceding seven days of meter and outage history. Each station planner saw the same three supply scenarios. The deployed selection also had to match or beat the reference CLI’s median time over five paired runs. [Scores, planning assumptions and deployment decision](MODEL_CARD.md)

The earlier joint experiment used August, October and March for development and June for confirmation. To reproduce it, use `--experiment joint` when packing and pass the resulting `../codex-feeder24-gpu-input.zip` to the launcher. [June evaluation](artifacts/optimization/confirmation.json)

These commands rebuild the original CPU baseline in a separate folder.

```sh
mkdir -p baseline-run
python feeder24.py train --data /path/to/data --model baseline-run/feeder24.npz --validation baseline-run/validation.json
```
