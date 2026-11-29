# FEEDER-24 Model Card — Technoverse 5.0

**Production Bundle:** `models/v4_bundle.joblib` (**`6.54 MB`**, `zlib(6)`, **`0.14 s`** load time, zero retraining at inference)  
**End-to-End Inference Runtime (15 windows):** **`20.66 s`** CLI (`predict_folder.py`) / **`~21 s`** Streamlit Control Room (`app/app.py`) on RTX 4070 Laptop GPU + 8 isolated HiGHS CPU workers.

---

## 1. Data Preparation & Forensics

Deterministic shared modules (`src/cleaning.py`, `src/features.py`) run identically on training dates and any unseen test folder (auto-resolving nested folders and bundled `models/ref_feeders.csv` / `models/ref_calendar.csv`, with safe `0` defaults for dates beyond `calendar.csv`):

- **Timezone Alignment:** Shifted `meter_readings.csv` `ts` from UTC to PKT (`+5h`), verified against Lahore load peaks and zero-load alignment with `shedding_log.csv` / `trip_log.csv`.
- **Unit Flips & Corrupt Readings:** Fixed 7 confirmed historical kW→MW meter cutovers (`F04, F05, F13, F15, F24, F26, F33`) plus an automatic unseen-data guard (`load > 10 × capacity_mw → /1000.0`). Masked negative loads and out-of-range voltages (`<0` or `>20 kV`) to `NaN`.
- **`complaints_24h` Leakage Fix (Task A):** Forensics proved `train/task_a_labels.csv` updated `complaints_24h` after same-day block trips, whereas `test/task_a_rows.csv` freezes a single 00:00 snapshot per `(feeder, window)`. Replaced train `complaints_24h` with `prev_day_c_b3` broadcast across blocks `0–3`.
- **Flatlines, Shedding Overlap & Unlogged Outages:** Flagged and masked consecutive identical non-zero load runs (`>= 3h`, ~1.2% of rows), parsed `%d/%m/%Y` & `00:00→24:00` intervals including `:30` fractional overlap, and flagged ~13% unlogged zero-load outages.
- **Unconstrained Demand & CLPU De-Spiking (Task B):** Excluded shed, tripped, unlogged-outage, and stuck/missing hours from Task B training targets, and divided first-hour post-shed cold-load pick-up readings by `(1 + 0.12 × min(k, 3))` (empirically verified at `1.120x` for `k=1`, `1.236x` for `k=2`).
- **Structural Breaks & Lookback Parity:** Excluded pre-`2026-02-01` `F12` targets (permanent `-42.1%` load transfer) and enforced a strict `<= 7-day` lookback (never touching `station_supply.csv` in Tasks A/B) for `F40` (`2026-02-01`) and unseen test parity.

---

## 2. Validation Approach & Progression (`sub1 → sub2 → sub3 → sub4`)

- **Mirrored 15-Window Validation:** 15 non-overlapping 7-day history + 1 target-day windows across March–June 2026 (`train < 2026-03-01` strictly isolated), matching `data/test`. Isolated-window vs. continuous-train parity asserted before training (**`max_abs_diff = 0.00e+00`** on `166` Task B features; **`3.55e-15`** on `207` Task A features).
- **Strict OOF Cross-Validation & Replay:** Inner chronological HPO (`>= 2025-12-01` inside `strict_train`), 5-fold chronological-block OOF Task B stacking & OOF empirical-Bayes historical priors for Task A, 5-fold window-CV for weights/cut-off, 3-fold window-CV for Task C risk parameters, and a unit-tested exact 6-rule Task C replay simulator (`2.27e-13` exact vectorized parity). Each task promoted only on strict OOF + validation gains.

| Task & Metric (15-Window Mirrored Val) | `sub1` (Baseline) | `sub2` (`v2`) | `sub3` (`v3`) | `sub4` (`v4` Prod) |
|---|---:|---:|---:|---:|
| **Task B — Val RMSE (MW)** | `0.39878` | `0.37698` | `0.37404` | **`0.36930`** *(CV `0.37067`)* |
| **Task B — Val MAE (MW) / $R^2$** | `0.24797` / `0.94920` | `0.22864` / `0.95460` | `0.22495` / `0.95531` | **`0.22216` / `0.95643`** |
| **Task A — Val ROC-AUC** | `0.78565` | `0.79375` | `0.79373` | **`0.80016`** *(CV `0.79898`)* |
| **Task A — Val PR-AUC / LogLoss** | `0.29815` / — | `0.33171` / `0.19954` | `0.33466` / `0.19884` | **`0.33505` / `0.19745`** |
| **Task A — Val F1 (@ OOF cut-off)** | `0.3505` (`@0.180`) | `0.3600` (`@0.197`) | `0.3601` (`@0.196`) | `0.3455` (`@0.214`) |
| **Task C — 15-Win Real Replay Cost** | `22,908.53` *(124 ovld)* | `20,022.17` *(128 ovld)* | `17,805.17` *(81 ovld)* | **`16,012.94`** *(44 ovld, 0 crit)* |
| **Task C — Honest 3-Fold OOF Replay** | — | — | `18,103.24` | **`16,185.64`** (`-79.5%` vs `77,982`) |
| **Bundle Size / Full CLI Runtime** | — | `20.77 MB` / `~21 s` | `20.82 MB` / `19.82 s` | **`6.54 MB` / `20.66 s`** |

---

## 3. Model Choices, Cut-Off & Safety Margin

- **Task B (Compact 3-Model Pruned Ensemble):** Non-negative convex blend pruned at `< 0.05` weight: GPU CatBoost residual capacity-normalized (`cb_resid_capnorm: 0.5204`, `1.13 MB`), CPU LightGBM log-ratio (`lgb_logratio: 0.3383`, `2.90 MB`), and GPU CatBoost capacity-normalized (`cb_capnorm: 0.1412`, `1.91 MB`, `border_count=254`). Driven by clean-day (non-CLPU) weather alignment, leave-one-out peer station/category shift, `lag_168h` weekday anchors, and cumulative daily thermal soak (`cum_cdh24_today`).
- **Task A (Compact 5-Model Pruned Ensemble & Cut-Off):** Pruned blend (`logreg_a: 0.3897`, `hgb_a: 0.3194`, GPU `cb_a: 0.1235`, `lgb_a_d4: 0.1074`, GPU `xgb_a_d3: 0.0601`, total `< 0.6 MB`) combining leak-free OOF empirical-Bayes historical priors (`feeder_base/block/equip/weather_trip_rate`, `complaints_ratio_to_feeder_avg`), electrical impedance (`voltage_drop_per_mw`), CLPU restoration switching cycles, and OOF Task B block peak-load ratio + previous-block thermal soak (`prev_blk_pred_max_ratio`). Cut-off **`0.214`** selected strictly via 5-fold OOF-CV F1 before viewing test (`5.62%` test positive rate = `135 / 2,400` blocks vs `6.58%` train base rate).
- **Task C (Convex Piecewise-Linear Expected-Overload MILP):** Solved per `(window_id, grid_station)` via 8 isolated HiGHS workers (`OMP_NUM_THREADS=1`, `mip_rel_gap=5e-3`, `time_limit=1.0s`). Exploits convexity of `P(overload | headroom r) = norm.sf(r / sigma)` across `4` continuous safety bands (`z_knots = [0.0, 0.45, 0.90, 1.35, 1.85]`) + `1` exact breaker-cliff binary per hour, scaled by dynamic station-hour uncertainty (`alpha_risk=1.25`, `sigma_scale=0.75`, `+25%` peak `18–21h`, `+20%` heat `>=38°C`, `+0.60 × ens_spread`). Hard-locks critical feeders (`shed == 0`), linearizes exact CLPU `+12% × k`, and achieves **`16,012.94`** 15-window replay cost (`16,185.64` honest 3-fold OOF; `0` critical shed; test `max_consec = 2h`, `max_daily = 8h`).
