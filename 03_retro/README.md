# 03 · Retro (`mlthingy` v4 — FEEDER-24)

> Part of the unified FEEDER-24 repository. See the [root README](../README.md) or [Model Usage Guide](../docs/MODEL_GUIDE.md) to run Retro alongside Codex, AGY, and Hybrid in the Streamlit control room (`streamlit run app.py`).

End-to-end ML and convex stochastic MILP solution for **Technoverse 5.0 (FEEDER-24)**:
- **Task A (Trip Risk):** 6-hour block trip probability and flag (`ROC-AUC 0.8002`, `PR-AUC 0.3351`, `LogLoss 0.1975`, cutoff `0.214`)
- **Task B (Demand Forecast):** 24-hour unconstrained feeder demand (`RMSE 0.3693 MW`, `5-fold CV 0.3707`, `MAE 0.2222 MW`, `R² 0.9564`)
- **Task C (Optimal Shedding):** Parallel HiGHS convex piecewise-linear expected-overload MILP with CLPU (`+12% × k`) protection (`16,013` 15-window replay cost vs `77,982` shed-nothing — `-79.5%`, `0` critical feeders shed)
- **Footprint and Speed:** `6.54 MB` compressed bundle (`models/v4_bundle.joblib`, `0.14 s` load) · `~21 s` full 15-window inference on CPU. Archived official solutions live in [`submissions/sub4/`](submissions/sub4/).

## Quick Start

### 1. Install Dependencies

Use Python 3.12 with `pandas < 3.0` (either the root `.venv` or this folder's `requirements.txt`):

```bash
cd 03_retro
pip install -r requirements.txt
```

### 2. Run End-to-End Inference on Any Folder

```bash
cd 03_retro
python src/predict_folder.py --input_dir /path/to/data/test --root_data_dir /path/to/data --output_dir ../outputs/retro
```
*(Automatically locates nested folders and resolves `feeders.csv` / `calendar.csv` from `--input_dir`, `--root_data_dir`, parent dir, `data/`, or bundled `models/ref_*.csv`.)*

### 3. Launch Interactive LDC Control Room (Streamlit)
On Windows, double-click `run_app.bat`, or run from this project directory:
```bash
streamlit run app/app.py --server.port 8501
```

### 4. Reproduce Training (`v4_bundle.joblib`)
```bash
python src/train_v4.py
```
