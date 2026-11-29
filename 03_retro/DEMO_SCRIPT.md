# FEEDER-24 — 90-Second Live Demo Script & Judge Q&A

**Pre-Demo Check (30 seconds before judges arrive):**
1. Double-click `run_app.bat` (opens `http://localhost:8501`).
2. Confirm the landing banner displays **`v4_bundle.joblib (6.54 MB)`** and the 4 validated `sub4` KPIs (`0.3693 MW` RMSE, `0.8002` ROC-AUC, `-79.5%` Task C cost reduction vs shed-nothing).

---

## 90-Second Live Walkthrough (Exact Click Order)

1. **[0:00–0:20] Sidebar — Live Unseen-Folder Run (Zero Retraining)**
   - Show the **Local folder** input (or toggle **Upload .zip** — supports nested zips and standalone folders without `feeders.csv`/`calendar.csv`).
   - Click **Run Forecast & Optimization**.
   - While the 4-stage pipeline completes in **~21 seconds**, highlight the **Hardware & Speed** card (`v4_bundle.joblib`, **`6.54 MB`**, `0.14s` load, 8 parallel HiGHS MILP workers, zero retraining).

2. **[0:20–0:38] Tab 1 — Grid Station Demand Forecast (Task B)**
   - Pick a hot peak window (e.g., **Window 00** or **Window 10**) and click **GS3** in the **Grid station** segmented control (`<200ms` instant slice).
   - Contrast **Unconstrained Demand (blue)** exceeding **Station Supply (red dashed)** vs **Post-Shed Effective Load incl. CLPU (green)** staying safely below the breaker limit even during `+12% × k` cold-load pick-up surges.

3. **[0:38–0:55] Tab 2 — Trip Risk Monitor (Task A)**
   - Show the alert banner displaying flagged 6-hour blocks using our OOF-selected cut-off **`0.214`** (`ROC-AUC 0.8002` on mirrored validation).
   - Hover over a highlighted `!` cell in the **4-block trip risk matrix** to inspect stacked Task B peak load/capacity ratio, 24h pre-midnight complaints, and 7-day trip context. Toggle **Show all 40 feeders** briefly for fleet-wide triage.

4. **[0:55–1:15] Tab 3 — Shedding Schedule (Task C)**
   - Point to the green compliance banner: **`0` critical feeders shed**, **`max_consec = 2h`** fleet-wide (zero consecutive penalties on test!), and active **`convex_stoch_milp`** expected-overload optimizer (`alpha=1.25, sigma=0.75, peak=+25%, heat=+20%, ens=0.60`).
   - Walk through the **24-hour dispatch matrix**: blue **`C`** critical feeders (hard-locked ON), red **`S`** rotational shedding, and amber **`+12%`/`+24%`** cold-load pick-up surge protection.

5. **[1:15–1:30] Tab 4 — Export Submissions & `sub1 → sub4` Progression**
   - Point to the automated validation banner (`0` NaNs, `0` critical shed, exact dynamic row counts & `int64` flags), the three one-click CSV download buttons, and the **`sub1 → sub2 → sub3 → sub4`** scorecard (`RMSE 0.3988 → 0.3693 MW`, `ROC-AUC 0.7857 → 0.8002`, `Task C replay 22,909 → 16,013`).

---

## Tough Judge Questions (1-Sentence Answers)

1. **Q: How did you catch and fix the UTC vs. PKT timezone trap?**  
   **A:** Forensics proved `meter_readings.csv` peaked 5 hours early and lagged `shedding_log.csv` zero-load drops by 5 hours, so shifting `ts + 5h → PKT` aligned Lahore daily peaks and snapped outages directly onto shedding and trip logs.

2. **Q: How did you prevent `complaints_24h` target leakage in Task A?**  
   **A:** Train `complaints_24h` incremented after same-day block trips whereas test froze a single 00:00 snapshot, so we replaced train `complaints_24h` with `prev_day_c_b3` broadcast across blocks `0–3` for 100% train-test parity.

3. **Q: How did Task B learn true unconstrained demand despite shedding and cold-load pick-up?**  
   **A:** We dropped all shed, tripped, flatlined (`>=3h`), and unlogged-outage hours from training targets and divided confirmed first-hour pick-up readings by `(1 + 0.12 × min(k, 3))` (verified empirically at `1.120x` / `1.236x`).

4. **Q: Why did Task B → Task A stacking and electrical physics features push ROC-AUC past `0.80`?**  
   **A:** Combining leak-free OOF Task B block peak-load ratio and previous-block thermal soak with voltage-drop-per-MW impedance, CLPU switching cycles, and OOF empirical-Bayes feeder risk priors lifted ROC-AUC from `0.7857` (`sub1`) to **`0.8002`** (`sub4`).

5. **Q: Why does your Convex Piecewise-Linear Expected-Overload MILP crush rigid buffers in Task C?**  
   **A:** Because `P(overload | headroom)` is convex, 4 continuous safety bands price marginal breaker-trip risk per MW against exact feeder shedding cost with zero extra binaries, slashing 15-window replay cost from `22,909` (`sub1`) and `17,805` (`sub3`) down to **`16,013`** (`-79.5%` vs shed-nothing) in just `13.8s`.

6. **Q: Did you tune cut-offs or MILP risk weights to the 5-window public scoreboard?**  
   **A:** Never — every hyperparameter, model weight, `0.214` cut-off, and MILP risk parameter was selected strictly via mirrored 15-window pre-test validation (5-fold OOF CV for Tasks A/B, 3-fold OOF CV = `16,186` for Task C) and promoted only on strict OOF + validation gains.
