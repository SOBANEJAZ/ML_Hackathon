# FEEDER-24 control room

Forecast hourly demand, estimate trip risk for each six-hour block, and plan feeder outages across a station's target day. This branch includes the trained models, static lookup tables, and prediction CSVs.

## Run the demo

Use Python 3.12. From the repository root, install the dependencies and start the local server.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn mvp.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` and select a folder in the organizer's `data/test` format. Run inference, choose a target day and station, and download the three CSVs. Inference runs locally on CPU. The same pipeline also runs from the command line.

```bash
python -m src.predict --input-dir /path/to/data/test --output-dir outputs/demo
python -m src.validate_submission outputs/demo --data-dir /path/to/data
```

The validator uses the organizer's sample files to check schemas and row order. Its scheduling replay uses predicted demand. The organizer scores the plan against hidden demand.

## Results

The final prediction set contains one CSV per task. Earlier submissions remain available for comparison. [Final CSVs](submissions/sub3_final) · [Model card](MODEL_CARD.md) · [Experiment log](logs/experiments.csv)
