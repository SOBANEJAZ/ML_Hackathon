# FEEDER-24 — Lahore 11 kV Load Dispatch & Outage Prevention System

End-to-end, leak-free ML + Convex Stochastic MILP system for **Technoverse 5.0 (FEEDER-24)**:
- **Task A (Trip Risk):** 6-hour block trip probability & flag (`ROC-AUC 0.8002`, `PR-AUC 0.3351`, `LogLoss 0.1975`, cut-off `0.214`)
- **Task B (Demand Forecast):** 24-hour unconstrained feeder demand (`RMSE 0.3693 MW`, `5-fold CV 0.3707`, `MAE 0.2222 MW`, `R² 0.9564`)
- **Task C (Optimal Shedding):** Parallel HiGHS Convex Piecewise-Linear Expected-Overload MILP with CLPU (`+12% × k`) protection (**`16,013`** 15-window replay cost vs `77,982` shed-nothing — **`-79.5%`**, `3-fold OOF 16,186`, `0` critical feeders shed)
- **Footprint & Speed:** **`6.54 MB`** single compressed bundle (`models/v4_bundle.joblib`, `0.14s` load) · **`20.66 s`** full 15-window end-to-end inference with zero retraining.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run End-to-End Inference on Any Folder (Zero Retraining, ~21s)
```bash
python src/predict_folder.py --input_dir data/test --output_dir submissions/sub4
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
