# FEEDER-24 Unified Repository Design

## Goal

Consolidate all four FEEDER-24 forecasting and load-shedding models into the `main` branch with numbered, self-contained directories, unified documentation, and one Streamlit control room that runs or compares any model.

## Model Inventory and Numbering

| Order | Directory | Source | Architecture | Weight Size |
| --- | --- | --- | --- | ---: |
| 1 | `01_codex/` | Branch `codex/feeder24-opt` (`785bd9f`) | 85 shallow boosted trees (Task A), category-pooled ridge regression (Task B), 36-state beam search (Task C). Pure NumPy inference. | 0.18 MiB |
| 2 | `02_agy/` | Branch `agy` (`7373784`) | LightGBM, XGBoost, CatBoost, and residual neural network ensemble (Tasks A and B), 32-candidate Monte Carlo beam search (Task C). | 161.6 MiB |
| 3 | `03_retro/` | `ModelLab/originals/retro-model.zip` (`aff66a2`) | Five-classifier Task A blend, three-regressor Task B blend, HiGHS mixed-integer station planner (Task C). | 6.5 MiB |
| 4 | `04_hybrid/` | Branch `hybrid` (`dfd2704`) + `ModelLab/hybrid/` | Log-odds risk combiner (0.25 AGY, 0.10 Codex, 0.65 Retro), adaptive demand blend, uncertainty-aware two-pass beam and DP scheduler. | 0.22 MiB (shared weights) |

The early `codex/feeder24` branch (`c26ca02`) is superseded by `codex/feeder24-opt`, which descends directly from it. We remove the `codex/feeder24` branch locally and on `origin` while preserving its commit inside `codex/feeder24-opt` history.

## Directory Layout

```text
.
├── README.md
├── requirements.txt
├── app.py
├── app_core/
├── docs/
│   ├── MODEL_GUIDE.md
│   └── plans/2026-11-29-unified-feeder24-design.md
├── examples/
│   ├── tight_supply_window.zip
│   ├── tight_supply_answers.zip
│   ├── meter_disruptions_window.zip
│   ├── meter_disruptions_answers.zip
│   ├── seasonal_window.zip
│   └── seasonal_answers.zip
├── 01_codex/
├── 02_agy/
├── 03_retro/
└── 04_hybrid/
```

## Hybrid Weight Deduplication

In commit `dfd2704`, `04_hybrid` bundled duplicate copies of the three component models (~158 MiB). Inspection confirmed that all model weights match the standalone directories byte for byte (with AGY's `task_b_bundle.joblib` differing only in joblib compression).

To halve repository size without breaking ensemble accuracy, `04_hybrid/predict.py` invokes sibling `../01_codex`, `../02_agy`, and `../03_retro` in isolated subprocesses, applies the frozen 220 KB `04_hybrid/upgrades/` calibration layer (`refine_risk` and `refine_demand`) to each native output, and runs `combine_from_folders` (`risk.py`, `power.py`, `dispatch_upgrade.py`). Official frozen Hybrid predictions reside in `04_hybrid/submissions/`.

## Git Merge Strategy

We preserve full commit ancestry for `codex/feeder24-opt`, `agy`, and `hybrid` using subtree merges (`git merge -s ours --no-commit` followed by prefix placement). Local working directories (`Start/`, `ModelLab/`, `BenchmarkResults/`, `SyntheticTests/`, `.worktrees/`) remain untouched and excluded by `.gitignore`.

## Streamlit Control Room

The root `app.py` application provides a single interface across all four models:

1. **Run & Compare**: Pick one model or select multiple models to run on the same input window (bundled synthetic scenarios, uploaded ZIP, or local folder). Score predictions against bundled or uploaded answer keys for Task A (ROC-AUC, F1), Task B (RMSE, R²), and Task C (replay cost, breaker hours, critical violations).
2. **Station Explorer**: Inspect hourly station demand, available supply, cold-load-pickup-adjusted online draw, headroom margin, feeder shedding schedule, and 6-hour trip risk blocks. Switch between models on the same station-day to compare dispatch decisions.
3. **Official Submissions**: Browse and compare the four models' archived official predictions instantly without running inference, and download any model's `submission_a.csv`, `submission_b.csv`, `submission_c.csv`, or ZIP bundle.
4. **Model Cards & CLI Guide**: Read each model's architecture, benchmarks, and exact CLI commands inside the app.

## Runtime Compatibility

Codex runs with NumPy alone. AGY and Retro share Python 3.12 with SciPy, scikit-learn, LightGBM, XGBoost, CatBoost, and joblib, differing only in tested pandas versions (AGY ran on pandas 3.1.1; Retro requires pandas 2.x). The unified runner probes the active Python environment and supports optional per-model interpreter or `PYTHONPATH` overrides (`FEEDER24_RETRO_PYTHON` / `FEEDER24_RETRO_PYTHONPATH`) while also verifying whether a single pandas 2.3.x environment runs all four models cleanly.
