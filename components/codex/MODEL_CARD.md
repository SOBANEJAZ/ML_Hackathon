# FEEDER-24 model card · codex/feeder24-opt

The native NumPy predictor uses 85 shallow boosted trees for risk and category-pooled feeder-hour ridge models for demand. The upgraded predictor reads the supplied calendar, including holiday and Ramadan flags. The original revision is 785bd9f3818e.

**Data and forecast.** Training uses the organizer’s data. Meter timestamps convert to Pakistan time. The demand correction pools feeder-hour curves by category, resolves units and duplicates, and filters outage and recovery hours. Recent measurements, weather and calendar adjust the forecast. The native demand share spans 14–76% according to the observed weekday pattern. Trip risk uses the native probability, historical feeder and block rates, recent trips, load-adjusted voltage, forecast weather and the midnight complaint snapshot. The fixed flag cutoff is **0.146**.

**Shedding.** A deterministic 24-state beam search followed by a feeder-wise dynamic program keeps critical feeders on. The planner combines 64% demand forecast with a 36% recent-load reference. Its mean safety margin is 0.4%. It models 8% independent feeder uncertainty and 4% shared station uncertainty, widening the latter when forecasts disagree with recent load. It prices cold-load pickup, breaker trips, daily excess and long outages.

**Validation.** Development used organizer training history and 45 synthetic target days. The two evaluation rows below cover 45 later organizer history dates and 90 newly simulated days. Historical trip starts are observed. Historical demand uses eligible energized meters, and historical weather forecasts and midnight complaints were reconstructed. Only the synthetic tests supply complete target-day demand for all stations.

| Evaluation | ROC-AUC ↑ | F1 ↑ | RMSE, MW ↓ | R² ↑ | Replay cost ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original · recorded history | 0.7961 | 0.3638 | 0.4571 | 0.9347 | — |
| Original · synthetic | 0.7184 | 0.2507 | 0.5228 | 0.8982 | 100,573 |
| Release · recorded history | 0.7979 | 0.3540 | 0.4568 | 0.9348 | — |
| Release · synthetic | 0.7408 | 0.3091 | 0.3362 | 0.9579 | 63,597 |

**Deployment.** Serialized weights and fitted coefficients occupy 384,563 bytes (0.37 MiB). A fresh CPU process ran all 15 official windows in 3.48 seconds on the benchmark host, including loading weights and writing the CSVs. The CLI writes a station report and a predictions ZIP. The optional offline browser dashboard displays station and day selections and offers all three CSV downloads.

```bash
python feeder24.py predict --test /path/to/data/test --out results --station GS1
```
