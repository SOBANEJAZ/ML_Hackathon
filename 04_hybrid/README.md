# 04 · Hybrid (FEEDER-24 Three-Model Ensemble)

Hybrid combines forecasts from sibling [`01_codex`](../01_codex/), [`02_agy`](../02_agy/), and [`03_retro`](../03_retro/) into one trip-risk forecast, one hourly demand forecast, and one load-shedding schedule. It shares weights directly with those three sibling folders instead of duplicating ~168 MiB of model files.

## How Hybrid Works

- **Calibration layer (`risk_upgrade.py`, `demand_upgrade.py`):** Applies frozen causal feeder priors, recent outage/voltage features, and weather-matched demand curves to each component's native predictions.
- **Task A (Trip Risk):** Combines calibrated probabilities on the log-odds scale with weights `0.25 AGY + 0.10 Codex + 0.65 Retro` and flags blocks at `>= 0.132`.
- **Task B (Demand):** Blends the three hourly forecasts dynamically based on cross-model agreement and weather-matched historical load.
- **Task C (Dispatch):** Sizes station uncertainty from both recent meter disagreement and cross-model spread, then selects the lower-cost plan from a two-pass 24-state beam search refined by feeder-level dynamic programming. Critical feeders stay energized.

## Run from the Command Line

Activate the root Python 3.12 environment (`pip install -r requirements.txt` from the repository root), then run:

```bash
DATA=/path/to/data
python 04_hybrid/predict.py --test "$DATA/test" --static "$DATA" --out outputs/hybrid
```

The command invokes `01_codex`, `02_agy`, and `03_retro` in isolated subprocesses, translates non-integer query IDs automatically, and writes:

| File in `outputs/hybrid/` | Contents |
| --- | --- |
| `submission_a.csv` | Hybrid trip probability and flag per feeder and six-hour block |
| `submission_b.csv` | Hybrid full-service demand in MW per feeder-hour |
| `submission_c.csv` | Hourly load-shedding schedule (`1` = switch off) |
| `dashboard.html` | Offline interactive station view (disable with `--no-dashboard`) |
| `run.json` | Total elapsed time, combiner time, and per-component timings |

### Reuse Precomputed Component Outputs

If you already ran Codex, AGY, and Retro on the same dataset, pass their output folders to run only calibration, blending, and dispatch (~1.3 seconds):

```bash
python 04_hybrid/predict.py \
  --test "$DATA/test" --static "$DATA" --out outputs/hybrid \
  --from-codex outputs/codex \
  --from-agy outputs/agy \
  --from-retro outputs/retro
```

### Python API

```python
from pathlib import Path
import sys
sys.path.insert(0, "04_hybrid")
from combine import combine_from_folders

data = Path("/path/to/data")
folders = {
    "codex": Path("outputs/codex"),
    "agy": Path("outputs/agy"),
    "retro": Path("outputs/retro"),
}
combine_from_folders(data / "test", data, folders, Path("outputs/hybrid"), dashboard=True)
```

## Archived Solutions and Validation

- Official 15-window Hybrid predictions: [`submissions/`](submissions/) (`submission_a.csv`, `submission_b.csv`, `submission_c.csv`).
- Model details and 90-day evaluation summary: [`MODEL_CARD.md`](MODEL_CARD.md).
- Worked station walkthrough: [`DEMO.md`](DEMO.md).
- Full validation tables and sensitivity studies: [`validation/`](validation/).
