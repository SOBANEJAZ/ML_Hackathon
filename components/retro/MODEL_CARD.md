# FEEDER-24 model card · mlthingy

The native bundle blends five classifiers and three demand regressors using CatBoost, LightGBM and other tree and linear estimators. It now converts individual kW-scale meter readings across mixed-unit windows. The original revision is aff66a24bc13.

**Data and forecast.** Training uses the organizer’s data. Meter timestamps convert to Pakistan time. The demand correction pools feeder-hour curves by category, resolves units and duplicates, and filters outage and recovery hours. Recent measurements, weather and calendar adjust the forecast. The native demand share spans 20–72% according to the observed weekday pattern. Trip risk uses the native probability, historical feeder and block rates, recent trips, load-adjusted voltage, forecast weather and the midnight complaint snapshot. The fixed flag cutoff is **0.146**.

**Shedding.** A deterministic 24-state beam search followed by a feeder-wise dynamic program keeps critical feeders on. The planner combines 64% demand forecast with a 36% recent-load reference. Its mean safety margin is 0.4%. It models 8% independent feeder uncertainty and 4% shared station uncertainty, widening the latter when forecasts disagree with recent load. It prices cold-load pickup, breaker trips, daily excess and long outages.

**Validation.** Development used organizer training history and 45 synthetic target days. The two evaluation rows below cover 45 later organizer history dates and 90 newly simulated days. Historical trip starts are observed. Historical demand uses eligible energized meters, and historical weather forecasts and midnight complaints were reconstructed. Only the synthetic tests supply complete target-day demand for all stations.

| Evaluation | ROC-AUC ↑ | F1 ↑ | RMSE, MW ↓ | R² ↑ | Replay cost ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original · recorded history | 0.8101 | 0.3627 | 0.4562 | 0.9350 | — |
| Original · synthetic | 0.7337 | 0.2039 | 0.5098 | 0.9032 | 112,401 |
| Release · recorded history | 0.8045 | 0.3470 | 0.4545 | 0.9355 | — |
| Release · synthetic | 0.7484 | 0.3041 | 0.3290 | 0.9597 | 62,432 |

**Deployment.** Serialized weights and fitted coefficients occupy 7,051,630 bytes (6.72 MiB). A fresh CPU process ran all 15 official windows in 14.91 seconds on the benchmark host, including loading weights and writing the CSVs. Run the Streamlit dashboard to select a station and day and download all three predictions.

```bash
python src/predict_folder.py --input_dir /path/to/data/test --root_data_dir /path/to/data --output_dir results
```
