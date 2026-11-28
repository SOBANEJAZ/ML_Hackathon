# Refit the AGY forecast corrections

Use Python 3.12 with the packages in `requirements.txt`. Both optional fitters read organizer training data and write fresh files under `fitted/`. The released inference weights are in `src/upgrades/`.

## Demand

Set `DATA` to the directory containing `train/`, `calendar.csv` and `feeders.csv`. Run the commands from the project root.

```bash
export DATA=/path/to/Start/data
mkdir -p fitted
OPENBLAS_NUM_THREADS=1 python training/train_demand_upgrade.py \
  --data "$DATA" --output fitted/demand_coefficients.npz
```

## Trip risk

Set `DEV` to the original 45-day synthetic development directory containing `model_inputs/` and `answer_keys.zip`. Set `AGY_MODELS` to the original AGY training artifacts from revision `737378492544`. This fitter reads `task_a_oof.pkl`, `task_a_metrics.json` and `gpu/gpu_task_a_oof.npz` there to reconstruct native out-of-fold probabilities on organizer training history.

The supplied `trip_development_inputs.zip` contains AGY’s original trip forecasts for the three development suites. The script aligns these forecasts to the labels by row ID, fits the correction and writes diagnostics for held-out periods and suites.

```bash
export DEV=/path/to/SyntheticTests
export AGY_MODELS=/path/to/original-agy/models
mkdir -p fitted/development
python -m zipfile -e training/trip_development_inputs.zip fitted/development
OPENBLAS_NUM_THREADS=1 python training/train_risk.py \
  --data "$DATA" --synthetic "$DEV" --predictions fitted/development \
  --agy-models "$AGY_MODELS" --weights fitted/risk_weights.json \
  --diagnostics fitted/risk_validation.json
```

The demand coefficient arrays and AGY risk parameters can be compared directly with the shipped weights. The deterministic scheduling policy is in `src/upgrades/dispatch_upgrade.py`.
