# FEEDER-24 Multi-Model Repository

Forecast six-hour unplanned feeder trips (Task A), predict 24-hour full-service demand in MW (Task B), and schedule hourly load shedding (Task C) across five grid stations and 40 feeders for the Technoverse 5.0 FEEDER-24 challenge.

This repository combines all four models, their archived official submissions, per-model documentation, and a unified Streamlit control room on the `main` branch.

## Model Directory Map

| Order | Folder | Model | Core Method | Weights | Official Solutions | Docs |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | [`01_codex/`](01_codex/) | **Codex** | 85 shallow boosted trees (NumPy), category-pooled ridge demand, 36-state beam search | 0.18 MiB | [`01_codex/submissions/`](01_codex/submissions/) | [README](01_codex/README.md) · [Model Card](01_codex/MODEL_CARD.md) |
| 2 | [`02_agy/`](02_agy/) | **AGY** | LightGBM, XGBoost, CatBoost, and residual NN ensemble; 400-scenario Monte Carlo beam search | 161.6 MiB | [`02_agy/submissions/sub3_final/`](02_agy/submissions/sub3_final/) | [README](02_agy/README.md) · [Model Card](02_agy/MODEL_CARD.md) |
| 3 | [`03_retro/`](03_retro/) | **Retro** | Five-classifier Task A blend, three-regressor Task B blend, HiGHS piecewise-linear MILP | 6.5 MiB | [`03_retro/submissions/sub4/`](03_retro/submissions/sub4/) | [README](03_retro/README.md) · [Model Card](03_retro/MODEL_CARD.md) |
| 4 | [`04_hybrid/`](04_hybrid/) | **Hybrid** | Log-odds risk combiner (0.25 AGY, 0.10 Codex, 0.65 Retro), adaptive demand blend, two-pass beam and DP scheduler | 0.22 MiB + siblings | [`04_hybrid/submissions/`](04_hybrid/submissions/) | [README](04_hybrid/README.md) · [Model Card](04_hybrid/MODEL_CARD.md) |

## Quick Start

Use Python 3.12. One virtual environment runs all four models and the Streamlit control room.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Launch the Unified Streamlit Control Room

```bash
streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed in the terminal. The app provides four tabs:

- **Run & Compare**: Run any single model or compare multiple models side by side on bundled synthetic scenarios (`examples/`), an uploaded ZIP archive, or a local organizer folder. When all four models run together, Hybrid reuses the outputs from Codex, AGY, and Retro automatically.
- **Station Explorer**: Inspect hourly station demand, available supply, cold-load-pickup online draw, headroom alerts, feeder shedding grids, and six-hour trip risk tables. Overlay multiple models on the same station-day.
- **Official Solutions**: Browse, diff, and download the archived official submissions stored inside all four numbered folders without waiting for inference.
- **Models & Docs**: Compare architectures, inspect verified benchmarks, copy CLI commands, and read every model's `README.md` and `MODEL_CARD.md`.

## Run Models from the Command Line

Set `DATA` to an organizer directory containing `feeders.csv`, `calendar.csv`, and `test/`.

```bash
DATA=/path/to/data

# 1. Codex (~1.8 s on 15 windows, pure NumPy)
python 01_codex/feeder24.py predict --test "$DATA/test" --out outputs/codex

# 2. AGY (~25 s on 15 windows)
(cd 02_agy && python -m src.predict --input-dir "$DATA/test" --static-dir "$DATA" --output-dir ../outputs/agy)

# 3. Retro (~21 s on 15 windows)
(cd 03_retro && python src/predict_folder.py --input_dir "$DATA/test" --root_data_dir "$DATA" --output_dir ../outputs/retro)

# 4. Hybrid (~45 s cold, or ~1.3 s reusing outputs from 1–3)
python 04_hybrid/predict.py --test "$DATA/test" --static "$DATA" --out outputs/hybrid
```

To skip recomputing the three base models after running them individually, pass their output directories to Hybrid:

```bash
python 04_hybrid/predict.py \
  --test "$DATA/test" --static "$DATA" --out outputs/hybrid \
  --from-codex outputs/codex --from-agy outputs/agy --from-retro outputs/retro
```

See [`docs/MODEL_GUIDE.md`](docs/MODEL_GUIDE.md) for input schemas, bundled test scenarios, per-model CLI flags, and retraining instructions.

## Verified Benchmarks

### Standalone Models (45 Unseen Synthetic Days)

Evaluated across three 15-day unseen suites (seasonal load, meter disruptions, and tight supply): 7,200 trip blocks and 43,200 feeder-hours. The all-on baseline costs **159,326** with **2,043** overloaded station-hours.

| Model | ROC-AUC ↑ | F1 ↑ | RMSE, MW ↓ | R² ↑ | Replay Cost ↓ | Breaker Hours ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_codex` | 0.7180 | 0.2618 | 0.5426 | 0.8913 | 54,987 | 369 |
| `02_agy` | 0.7289 | 0.2885 | 0.5456 | 0.8901 | 56,430 | 529 |
| `03_retro` | 0.7261 | 0.1987 | 0.5351 | 0.8943 | 61,035 | 574 |

### Hybrid Meta-Ensemble vs Calibrated Components (90 Fresh Synthetic Days)

Evaluated on 90 held-out synthetic days (14,400 trip blocks and 86,400 feeder-hours) from [`04_hybrid/validation/fresh_synthetic.csv`](04_hybrid/validation/fresh_synthetic.csv). All four produced zero critical feeder violations.

| Model | ROC-AUC ↑ | F1 ↑ | RMSE, MW ↓ | R² ↑ | Replay Cost ↓ | Breaker Hours ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_codex` (calibrated) | 0.7164 | 0.2887 | 0.3802 | 0.9466 | 69,555 | 231 |
| `02_agy` (calibrated) | 0.7108 | 0.2740 | 0.3442 | 0.9562 | 68,188 | 234 |
| `03_retro` (calibrated) | 0.7229 | 0.2905 | 0.3464 | 0.9556 | 68,340 | 236 |
| `04_hybrid` | 0.7213 | 0.2891 | **0.3348** | **0.9586** | **66,985** | 265 |

## Repository Structure

```text
.
├── README.md                  # Repository overview, quickstart, and benchmarks
├── requirements.txt           # Unified Python 3.12 dependency specification
├── app.py                     # Unified Streamlit Control Room
├── app_core/                  # Model registry, runners, input loader, scorer, charts
├── docs/
│   ├── MODEL_GUIDE.md         # Detailed usage manual for every model
│   └── plans/                 # Architecture and consolidation design record
├── examples/                  # Three scored synthetic test windows + answer keys
├── 01_codex/                  # Model 1: Codex2 + official submissions
├── 02_agy/                    # Model 2: AGY super-ensemble + official submissions
├── 03_retro/                  # Model 3: Retro (mlthingy v4) + official submissions
└── 04_hybrid/                 # Model 4: Three-model Hybrid ensemble + official submissions
```
