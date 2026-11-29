# 02 · AGY (FEEDER-24 V2 Super-Ensemble)

> Part of the unified FEEDER-24 repository. See the [root README](../README.md) or [Model Usage Guide](../docs/MODEL_GUIDE.md) to run AGY alongside Codex, Retro, and Hybrid in the Streamlit control room (`streamlit run app.py`).

Forecast hourly demand, estimate trip risk for each six-hour block, and plan feeder outages across a station's target day. This folder contains the trained LightGBM, XGBoost, CatBoost, and neural-network weights, static lookup tables, FastAPI demo, and archived prediction CSVs (`submissions/sub3_final/`).

## Run the demo

Use Python 3.12. From this directory (`02_agy/`), install the dependencies (or use the root `.venv`) and run either the FastAPI dashboard or the CLI.

```bash
cd 02_agy
python -m pip install -r requirements.txt
python -m uvicorn mvp.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` and select a folder in the organizer's `data/test` format. Run inference, choose a target day and station, and download the three CSVs. Inference runs locally on CPU. The same pipeline also runs from the command line:

```bash
cd 02_agy
python -m src.predict --input-dir /path/to/data/test --static-dir /path/to/data --output-dir ../outputs/agy
python -m src.validate_submission ../outputs/agy --data-dir /path/to/data
```

The validator uses the organizer's sample files to check schemas and row order. Its scheduling replay uses predicted demand. The organizer scores the plan against hidden demand.

## Results

The final prediction set contains one CSV per task. Earlier submissions remain available for comparison. [Final CSVs](submissions/sub3_final) · [Model card](MODEL_CARD.md) · [Experiment log](logs/experiments.csv)
