# Technoverse 5 — 6-Hour Hackathon ML Playbook

A repeatable, judge-ready 3-stage workflow for shipping a leakage-free tabular ML MVP inside a 6-hour competition window.

---

## Pre-Flight (First 5 Minutes)
1. Double-click `open_ml_shell.bat` in the workspace root (`D:\ML_Workspace`).
2. Drop the competition CSV into `projects/technoverse_5/data/`.
3. Navigate to this project folder:
   ```powershell
   cd projects\technoverse_5
   ```

---

## Stage 1 — Rapid EDA & Problem Framing (0:05 – 0:45)
1. Inspect the dataset with the CLI quick-check:
   ```powershell
   python src/eda.py --data data/<competition_file>.csv --target <target_col>
   ```
2. Confirm three things before writing any custom code:
   - **Exact target column** and **task type** (`classification` vs. `regression`)
   - **ID / leakage / high-cardinality columns** to list in `DROP_COLS`
   - **Class imbalance or skew** (justifies Macro F1 / ROC-AUC vs. RMSE / R²)

---

## Stage 2 — Baseline, Model Shootout & Judge Cheat Sheet (0:45 – 2:30)
1. Open `src/train.py` and update the top-level **CONFIG** block:
   - `DATA_PATH` (e.g. `"data/<competition_file>.csv"`)
   - `TARGET_COL`
   - `DROP_COLS`
   - `TASK_TYPE` (`"classification"` or `"regression"`)
   - Optional: set `XGB_DEVICE = "cuda"` for large datasets on the RTX 4070 GPU.
2. Run the full leakage-free 4-model comparison (Baseline vs. RandomForest vs. XGBoost vs. LightGBM):
   ```powershell
   python src/train.py
   ```
   This saves `models/model.joblib`, `models/metadata.json`, `models/eval_plot.png`, and `models/feature_importance.png`.
3. Generate your presentation notes automatically from the real recorded metrics:
   ```powershell
   python src/generate_cheatsheet.py
   ```
   Review `JUDGE_CHEATSHEET.md` and note the top 5 driving features and baseline-vs-final gain.
4. *(Optional Iteration Window — 2:30 – 4:00)* Add 2–3 high-signal domain features inside the pipeline, re-run `src/train.py`, and keep only changes that beat your previous 5-fold CV score.

---

## Stage 3 — App Polish, Edge-Case Testing & Code Freeze (4:00 – 5:15)
1. Launch the interactive Streamlit app:
   ```powershell
   .\run_app.bat
   ```
2. Customize `app/app.py` to match the hackathon theme:
   - Update the page title, icon, and domain-specific header/caption
   - Add domain context around predictions (e.g., risk bands or recommended action)
3. Test all three tabs against edge cases:
   - **Live Prediction:** extreme numeric values, boundary categories
   - **Batch CSV Upload:** sample CSV with missing values and extra columns, then verify CSV download
   - **Model Insights & Metrics:** confirm KPI cards, comparison table, and both PNG charts render cleanly
4. **CODE FREEZE at T-45 minutes (5:15):**
   - Stop modifying `src/` and `app/`.
   - Re-run `python src/generate_cheatsheet.py` one final time so `JUDGE_CHEATSHEET.md` matches the exact frozen model.
   - Rehearse your 30-second elevator pitch and the 5 standard judge Q&A answers while keeping `run_app.bat` open and ready for live demo.
