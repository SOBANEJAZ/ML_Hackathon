# FEEDER-24 model card · agy ensemble

The native ensemble blends LightGBM, XGBoost, CatBoost and residual neural networks. Demand weights vary by feeder category and workday. A small trip correction preserves most of the native log odds. The original revision is 737378492544.

**Data and forecast.** Training uses the organizer’s data. Meter timestamps convert to Pakistan time. The demand correction pools feeder-hour curves by category, resolves units and duplicates, and filters outage and recovery hours. Recent measurements, weather and calendar adjust the forecast. The native demand share spans 18–75% according to the observed weekday pattern. Trip risk uses the native probability, historical feeder and block rates, recent trips, load-adjusted voltage, forecast weather and the midnight complaint snapshot. The fixed flag cutoff is **0.140**.

**Shedding.** A deterministic 24-state beam search followed by a feeder-wise dynamic program keeps critical feeders on. The planner combines 64% demand forecast with a 36% recent-load reference. Its mean safety margin is 0.4%. It models 8% independent feeder uncertainty and 4% shared station uncertainty, widening the latter when forecasts disagree with recent load. It prices cold-load pickup, breaker trips, daily excess and long outages.

**Validation.** Development used organizer training history and 45 synthetic target days. The two evaluation rows below cover 45 later organizer history dates and 90 newly simulated days. Historical trip starts are observed. Historical demand uses eligible energized meters, and historical weather forecasts and midnight complaints were reconstructed. Only the synthetic tests supply complete target-day demand for all stations.

| Evaluation | ROC-AUC ↑ | F1 ↑ | RMSE, MW ↓ | R² ↑ | Replay cost ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original · recorded history | 0.8150 | 0.3533 | 0.4577 | 0.9346 | — |
| Original · synthetic | 0.7362 | 0.2897 | 0.5204 | 0.8991 | 98,396 |
| Release · recorded history | 0.8149 | 0.3553 | 0.4532 | 0.9359 | — |
| Release · synthetic | 0.7388 | 0.2893 | 0.3298 | 0.9595 | 63,360 |

**Deployment.** Serialized weights and fitted coefficients occupy approximately 169.66 MB (161.81 MiB). A fresh CPU process ran all 15 official windows in 17.63 seconds on the benchmark host, including loading weights and writing the CSVs. Run the Streamlit tester to select a station and day and download all three predictions.

```bash
python -m src.predict --input-dir /path/to/data/test --static-dir /path/to/data --model-dir models --output-dir results
```
