# FEEDER-24 Model Usage Guide

This guide explains how to set up the environment, prepare inputs, run each of the four numbered models from the command line or Streamlit, and interpret their outputs.

## 1. Environment Setup

Install Python 3.12 and create one virtual environment at the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

`requirements.txt` pins `pandas>=2.2,<3.0`. Testing confirmed that `02_agy` produces byte-identical outputs under `pandas 2.3.3` and `pandas 3.1.1`, while `03_retro` requires `pandas < 3.0`. Keeping `pandas 2.3.x` allows all four models and Streamlit to share one interpreter.

If you run `01_codex` alone on a lightweight host, install only `01_codex/requirements.txt` (`numpy`).

## 2. Input Layout and Bundled Test Scenarios

Every model reads the organizer test format:

```text
<DATA>/
├── feeders.csv              # Feeder catalog (station, category, critical flag, capacity, priority)
├── calendar.csv             # Date table (date, is_holiday, ramadan)
└── test/
    ├── meter_readings.csv   # 7-day history of load and voltage (UTC timestamps)
    ├── trip_log.csv         # 7-day unplanned trip history
    ├── shedding_log.csv     # 7-day scheduled shedding history
    ├── weather.csv          # Observed 7-day history + target-day forecast weather
    ├── station_supply.csv   # Hourly available MW per grid station on target day
    ├── task_a_rows.csv      # 6-hour trip risk queries (row_id, window_id, feeder_id, date, block, complaints_24h)
    └── task_b_rows.csv      # Hourly demand/shed queries (row_id, window_id, feeder_id, date, hour)
```

Three self-contained synthetic test scenarios ship in [`examples/`](../examples/), each paired with its ground-truth answer key ZIP (`task_a_truth.csv` and `task_b_truth.csv`):

| Scenario | Input Archive | Answer Key | Focus |
| --- | --- | --- | --- |
| Tight supply | `examples/tight_supply_window.zip` | `examples/tight_supply_answers.zip` | Constrained station supply and load-shedding replay cost |
| Meter disruptions | `examples/meter_disruptions_window.zip` | `examples/meter_disruptions_answers.zip` | Gaps, duplicate readings, and mid-week kW/MW unit switches |
| Seasonal demand | `examples/seasonal_window.zip` | `examples/seasonal_answers.zip` | Shifted seasonal load curves and trip calibration |

## 3. Output Format

Every model writes three CSV files matching the organizer schema:

- `submission_a.csv`: `row_id,trip_prob,trip_flag` (probability in `[0, 1]` and binary flag per six-hour block).
- `submission_b.csv`: `row_id,demand_mw` (predicted full-service hourly demand in MW).
- `submission_c.csv`: `row_id,shed` (binary hourly shedding instruction; `1` switches the feeder off).

## 4. Per-Model Instructions

### 01 · Codex (`01_codex/`)

Codex is the fastest and smallest model in the repository. It exports 85 shallow boosted trees (Task A, cutoff `0.165`), category-pooled robust ridge regression (Task B), and a 36-state deterministic beam search (Task C) into a single 189 KB NumPy archive (`01_codex/artifacts/feeder24.npz`).

**Run inference:**

```bash
python 01_codex/feeder24.py predict \
  --test /path/to/data/test \
  --out outputs/codex \
  --station GS1 \
  --date 2026-07-08
```

- Omit `--station` and `--date` to print the first window and station report automatically.
- Outputs written to `outputs/codex/`: `submission_a.csv`, `submission_b.csv`, `submission_c.csv`, `predictions.zip`, and `station_report.txt`.
- **Archived official solutions:** `01_codex/submissions/`.
- **Run unit tests:** `(cd 01_codex && python -m unittest discover -s tests -v)`.
- **Retrain locally on CPU:** `python 01_codex/feeder24.py train --data /path/to/data --model outputs/codex_model.npz --validation outputs/codex_val.json`.

---

### 02 · AGY (`02_agy/`)

AGY blends four model families—LightGBM, XGBoost, CatBoost, and residual neural networks—across five folds (`02_agy/models/`). Task A blends log-odds at cutoff `0.1325`. Task B weights model families by feeder category and day type. Task C runs a 32-candidate beam search polished across 400 correlated demand scenarios.

**Run inference:**

```bash
cd 02_agy
python -m src.predict \
  --input-dir /path/to/data/test \
  --static-dir /path/to/data \
  --model-dir models \
  --output-dir ../outputs/agy
```

- Outputs written to `outputs/agy/`: `submission_a.csv`, `submission_b.csv`, `submission_c.csv`, and `summary.json`.
- **Validate output schemas:** `(cd 02_agy && python -m src.validate_submission ../outputs/agy --data-dir /path/to/data)`.
- **Standalone FastAPI dashboard (optional):** `(cd 02_agy && uvicorn mvp.app:app --host 127.0.0.1 --port 8000)` after installing `fastapi` and `uvicorn` from `02_agy/requirements.txt`.
- **Archived official solutions:** `02_agy/submissions/sub3_final/` (earlier baselines remain in `sub1_baseline/` and `sub2_v2_super/`).

---

### 03 · Retro (`03_retro/`)

Retro (`mlthingy` v4) packs a pruned five-classifier Task A ensemble (cutoff `0.214`) and three-regressor Task B ensemble into one 6.54 MiB joblib bundle (`03_retro/models/v4_bundle.joblib`). Task C solves a convex piecewise-linear expected-overload MILP per station-day using HiGHS.

**Run inference:**

```bash
cd 03_retro
python src/predict_folder.py \
  --input_dir /path/to/data/test \
  --root_data_dir /path/to/data \
  --output_dir ../outputs/retro
```

- Outputs written to `outputs/retro/`: `submission_a.csv`, `submission_b.csv`, and `submission_c.csv`.
- **Note on Task C determinism:** Retro's HiGHS MILP caps each station-day solve at 1.0 second. On heavily loaded hosts, CPU contention can change shedding decisions between runs. Run with idle CPU cores for the tightest optimality gaps.
- **Standalone Streamlit app (optional):** `(cd 03_retro && streamlit run app/app.py --server.port 8501)`.
- **Archived official solutions:** `03_retro/submissions/sub4/`.
- **Retrain bundle:** `(cd 03_retro && python src/train_v4.py)` with organizer training data under `03_retro/data/`.

---

### 04 · Hybrid (`04_hybrid/`)

Hybrid combines predictions from sibling `01_codex`, `02_agy`, and `03_retro` without duplicating their 168 MiB of model weights. It applies frozen per-model risk and demand calibration (`risk_upgrade.py`, `demand_upgrade.py`), blends trip probabilities on the log-odds scale (`0.25 AGY + 0.10 Codex + 0.65 Retro`, cutoff `0.132`), adapts demand weights to cross-model agreement and weather-matched history, and plans shedding with a two-pass 24-state beam search plus feeder dynamic program.

**Run end-to-end (invokes Codex, AGY, and Retro automatically):**

```bash
python 04_hybrid/predict.py \
  --test /path/to/data/test \
  --static /path/to/data \
  --out outputs/hybrid
```

**Reuse precomputed component outputs (~1.3 s):**

```bash
python 04_hybrid/predict.py \
  --test /path/to/data/test \
  --static /path/to/data \
  --out outputs/hybrid \
  --from-codex outputs/codex \
  --from-agy outputs/agy \
  --from-retro outputs/retro
```

Useful flags:

- `--keep-components DIR`: Save each component's native outputs and `run.log` files.
- `--no-dashboard`: Skip generating the standalone offline `dashboard.html` file.
- `--no-upgrades`: Combine raw component CSVs directly without applying the frozen calibration layer.
- `--python-codex`, `--python-agy`, `--python-retro`: Override the Python interpreter for any component (also configurable via `FEEDER24_{CODEX,AGY,RETRO}_PYTHON` and `FEEDER24_RETRO_PYTHONPATH`).

- Outputs written to `outputs/hybrid/`: `submission_a.csv`, `submission_b.csv`, `submission_c.csv`, `dashboard.html`, and `run.json`.
- **Archived official solutions:** `04_hybrid/submissions/`.

## 5. Using the Unified Streamlit Control Room

Start the app from the repository root:

```bash
streamlit run app.py --server.address 127.0.0.1
```

1. **Run one model**: In **Run & Compare**, choose **Single model**, pick `01 · Codex`, `02 · AGY`, `03 · Retro`, or `04 · Hybrid`, select a bundled scenario or your own dataset, and click **Run Inference**.
2. **Compare all four models**: Switch to **Compare models**, keep all four checked, and click **Run & Compare (4 Models)**. The runner executes Codex, AGY, and Retro in sequence, then passes their outputs directly into Hybrid so nothing runs twice.
3. **Score custom data**: Expand **Score against custom answer key ZIP** after any run and upload a ZIP containing `task_a_truth.csv` and `task_b_truth.csv`.
4. **Inspect hourly dispatch**: Open **Station Explorer** to examine 24-hour supply versus online draw, toggle multi-model overlays, inspect the feeder shedding grid, and check six-hour trip flags.
5. **Browse official submissions**: Open **Official Solutions** to inspect pairwise differences and download any archived model submission immediately.
