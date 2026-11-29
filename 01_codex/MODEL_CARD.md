# FEEDER-24 model card

The deployed model forecasts six-hour trip risk and hourly demand for 40 feeders, then schedules shedding for five stations. The faster CLI produced the same three CSVs on all 15 public windows. It took **1.86 seconds** on the Colab CPU, down from **2.34 seconds** across five paired runs. This includes Python startup, reading inputs, forecasting, planning and writing the files. The model occupies 189,235 bytes. [Colab timings and hashes](artifacts/components/benchmark.json) · [Local timings](artifacts/components/local-inference.json)

## What runs at midnight

- **Trips.** An ensemble of 85 shallow boosted trees estimates risk from feeder attributes, forecast weather and the previous seven days of loading, voltage and outages. A probability of at least **0.165** raises a flag. The model omits complaints because the training records change during the target day and deployment receives a midnight snapshot.
- **Demand.** A robust ridge regression fits each feeder and hour, borrowing information from feeders in the same category. Weather and calendar explain the expected load. Seven days of clean readings adjust its level and hourly shape. Meter timestamps convert from UTC to PKT. Duplicate readings use their median. The demand target excludes outages and the first recovery hour.
- **Shedding.** The planner retains 36 candidate schedules per station and hour. It accounts for restored demand, breaker risk, priority weights and penalties beyond six daily or two consecutive shed hours. Critical feeders stay on. Partial sorting speeds up the search while preserving the original treatment of ties.

## What the GPU experiment found

CatBoost 1.2.10 fitted **28 models on an NVIDIA L4**. July, September and November 2025 selected a trip model that blended cause-specific predictions with the deployed classifier, and a demand model that corrected a seven-day forecast using boosted trees. The same comparisons retained the original planner. Choices were frozen before scoring January and April 2026. Each month had its own earlier training period and 28-day calibration period. [Training log](artifacts/components/run.log) · [Frozen choices](artifacts/components/frozen.json)

| Metric | January baseline | January candidate | April baseline | April candidate |
| --- | ---: | ---: | ---: | ---: |
| Trip ROC-AUC ↑ | 0.7209 | 0.7191 | 0.7348 | 0.7367 |
| Trip F1 ↑ | 0.2144 | 0.2145 | 0.2481 | 0.2561 |
| Feeder demand RMSE, MW ↓ | 0.24520 | 0.23749 | 0.35543 | 0.36123 |
| Standard simulated shedding cost ↓ | 12,347.37 | 12,347.37 | 10,880.87 | 10,880.87 |

The demand candidate lowered January RMSE by 3.14% and raised April RMSE by 1.63%. The trip candidate's combined ROC-AUC and F1 score fell 0.09% in January and rose 1.72% in April. Promotion required improvement in both months. The released model retains the published weights, fitted through 30 June 2026. [Confirmation scores](artifacts/components/confirmation.json)

Historical weather is observed. The competition supplies forecast weather at inference. Historical supply budgets are synthetic, so each planner faced the same three supply levels. The standard replay covered 1,536 of 3,720 station-hours in January and 1,202 of 3,600 in April with complete feeder observations. These retrospective scores estimate performance on organizer data. The organizers hold the hidden labels.

An earlier 19-fit L4 experiment lowered June feeder RMSE by 0.13% and raised simulated shedding cost by 8.96%. The original evaluation and its calibration details remain available. [June GPU comparison](artifacts/optimization/confirmation.json) · [Original baseline measurements](artifacts/validation.json)
