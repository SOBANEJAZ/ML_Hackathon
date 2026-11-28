# FEEDER-24 model card

The control room forecasts demand and trip risk for the day after each seven-day history. It uses the organizer's meter, weather, outage, feeder, and calendar files. The final predictions cover 15 windows and 75 station-days.

| Task | Local validation | Model and decision rule |
| --- | --- | --- |
| Trip risk | Nested ROC-AUC 0.77719, F1 0.29872 | LightGBM, XGBoost, CatBoost, and a residual neural network blend log odds. The median cross-fold probability cutoff is 0.1325. |
| Demand | RMSE 0.23894 MW, R² 0.97929 on 355,296 clean feeder-hours | Seven tree and neural-network components predict demand directly or relative to recent demand. Squared-error blending uses feeder category and workday status. A single weight vector scored 0.23960 MW on the same folds. |
| Shedding | Replay cost 27,010 versus 28,054 for the prior pipeline on the same 75 cases | A beam search keeps 32 partial schedules per hour and models cold-load pickup. A seeded search refines the plan over 400 demand scenarios. Critical feeders stay on. |

**Preparation and validation.** We converted meter timestamps to Pakistan time, corrected kW periods, removed duplicates, and excluded frozen readings, outages, partial service, and unreliable recovery hours from demand targets. Historical load features account for pickup. We reconstructed the midnight complaint count from the previous day's final block. We evaluated forecasts across five date blocks with a seven-day gap around the held-out block. The scheduling replay used measured demand on clean hours, simulated demand on censored hours, and station-specific supply profiles.

**Dispatch uncertainty.** Each feeder-hour uses the demand model's residual standard deviation with a scale of 1.0. The planner assumes within-station error correlation of 0.15 and widens errors by 50% in one tenth of scenarios. The final plan shed zero critical feeders on the competition input. Hidden test scores are available only to the organizer.

**Size and speed.** Trained weights occupy 161.61 MiB. Full CPU inference took 26–32 seconds on this laptop in two repeat runs with matching CSVs. The web app loads those weights locally and exports all three files. [Final predictions](submissions/sub3_final) · [Paired scheduling results](logs/planner_validation.json)
