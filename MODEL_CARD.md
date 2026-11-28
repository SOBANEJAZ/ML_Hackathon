# FEEDER-24 model card

The deployed model uses the published trip classifier and demand curves with the faster NumPy planner. It produces the published predictions for all 15 public windows.

## Colab GPU result

On 28 November 2026, the signed-in Colab CLI allocated an NVIDIA L4. CatBoost 1.2.10 fitted 18 trip and demand models across three development months and one demand model for June confirmation. The frozen configuration kept the original trip classifier, averaged the baseline and depth-8 CatBoost demand forecasts, and searched 72 schedules per station with a 0.5% margin. [Training log](artifacts/optimization/run.log) · [Frozen configuration](artifacts/optimization/frozen.json)

| June confirmation | Baseline | Frozen candidate |
| --- | ---: | ---: |
| Trip ROC-AUC / F1 | 0.8087 / 0.4143 | 0.8087 / 0.4143 |
| Feeder demand RMSE | 0.45754 MW | 0.45696 MW |
| Station demand RMSE | 1.23054 MW | 1.26148 MW |
| Simulated shedding cost | 4,142.48 | 4,513.63 |
| Simulated breaker hours | 13 | 15 |

The candidate gained 3.18% on average across the three development months. In June it reduced feeder demand RMSE by 0.13%, while simulated shedding cost rose by 8.96%. The equal-weight score fell by 2.94%, so the deployment kept the baseline weights and scheduling settings. The replay used identical synthetic supply budgets and scored the 600 of 3,600 station-hours with complete observations. The original June baseline aggregates were already known. [Development scores](artifacts/optimization/development.json) · [June confirmation](artifacts/optimization/confirmation.json)

Five paired CPU inference runs on the Colab host reduced median elapsed time from 2.76 s to 2.33 s with the faster planner. The model was 189,235 bytes in both runs. All three CSVs and the predictions ZIP matched byte for byte. [Benchmark and hashes](artifacts/optimization/benchmark.json)

## Original baseline validation

These figures come from the first published evaluation. The Colab comparison above refitted the baseline with the same seven-day input boundary as deployment.

| June 2026 validation | Result |
| --- | ---: |
| Trip ROC-AUC / F1 on 4,800 blocks | 0.8087 / 0.4175 |
| Demand RMSE / R² on 21,298 uninterrupted feeder-hours | 0.4575 MW / 0.9419 |
| Seven-day same-hour median RMSE on those hours | 1.027 MW |
| Simulated plan cost / cost with no shedding | 4,139.79 / 27,972.07 |

**Preparation.** Meter timestamps move from UTC to PKT. We take the median of duplicate readings and convert loads above three times feeder capacity from kW to MW. Scheduled and unplanned outage intervals are merged across midnight. Demand training uses positive, energized readings and excludes interrupted hours and the first recovery hour.

**Demand and trips.** Robust ridge regression fits a weather and calendar curve for each feeder and hour. Feeder fits shrink toward their category curve. Seven days of clean readings adjust the level and hourly shape for recent feeder changes. For trips, 85 shallow boosted trees use feeder attributes, block weather, expected loading, and seven days of trips, outages and voltage deviations. Archived complaints vary across target-day blocks, while the test snapshot repeats at midnight. The classifier excludes complaints.

**Validation.** Models fitted through 30 April 2026 predicted May and June with rolling seven-day histories. May selected the demand adjustment, the trip cutoff of **0.165**, and planner error estimates. June supplied the evaluation above. Historical validation uses observed weather. Deployment uses target-day forecasts and models refitted through 30 June.

**Planning.** Each station searches eligible feeder subsets and retains 36 partial schedules. Expected cost includes restoration pickup, daily and consecutive outage penalties, and a station-wide breaker loss. Critical feeders stay on. A **1% load margin** supplements feeder and shared station error estimates. Training has no supply history, so replay used hourly budgets of 80–99% of forecast demand. All feeders had measured demand in 600 of 3,600 station-hours. On those hours the plan triggered 13 simulated breaker openings versus 468 with no shedding.

**Runtime.** The saved model occupies 189,235 bytes. Local CPU training, calibration, replay and refit took about 23 seconds. Forecasting all 15 test windows and writing the report, CSVs and ZIP took 2–5 seconds across local runs. The [validation record](artifacts/validation.json) gives the per-task scores and station error estimates.

## Optimization method

The updated planner deduplicates candidate schedules with NumPy. Five alternating end-to-end CPU runs per version on the 15 public windows reduced median elapsed time from 5.66 s to 4.77 s. Each version used the same 189,235-byte artifact and produced the same predictions ZIP in every run. The timings include startup, CSV loading, forecasting, scheduling and writing the outputs. [Paired timings and file hashes](artifacts/planner_cpu.json)

The GPU experiment compares CatBoost trip classifiers and pooled demand regressors. Each regressor predicts a fraction of capacity and weights training errors by capacity squared, which measures squared error in MW. The features use forecast weather, feeder metadata and the preceding seven days of clean readings. Trip features also include changes in recent voltage, weather departures from the past week and trips on neighboring feeders.

Historical supply is simulated from the baseline station forecast at 99%, 89%, 85% and 80% during successive parts of the day. The replay scores only hours with clean demand for every commissioned feeder at that station. The optimizer writes an experiment-specific model card with GPU, scores, observed coverage, promotion decision and timing inside the results ZIP. [Run the experiment](README.md#run-the-gpu-comparison)
