# FEEDER-24 hybrid model card

**Inputs and training.** The three native models use the organizer’s meter, outage, weather, feeder and calendar data. They clean meter units, align local timestamps, and estimate full-service demand outside outages. The hybrid adds a layer fitted or selected using original synthetic development data derived from the organizer’s data and time-separated organizer training diagnostics. All blend and scheduling settings were frozen before reading fresh benchmark scores.

**Trip prediction.** Combine agy’s tree and neural network ensemble, codex’s boosted trees and mlthingy’s five-classifier ensemble on the log-odds scale. Weights are 0.25, 0.10 and 0.65. Flag a block when the combined probability reaches **0.132**.

**Demand and shedding.** Blend three hourly forecasts and adjust toward clean weather-matched and same-hour history when the usual weekday pattern weakens. The scheduler uses 75% hybrid forecast and 25% same-hour reference. It applies a **0.4% mean safety margin**, 8% independent feeder uncertainty and at least 4% shared station uncertainty. Disagreement with the other models and recent meters widens the latter. Two 24-state beam searches start from normal and 80% uncertainty. Feeder-level optimization and the expected competition replay cost select the final schedule. Critical feeders stay on.

**Fresh evaluation.** On 90 new synthetic days the hybrid scored ROC-AUC 0.7213, F1 0.2891, demand RMSE 0.3348 MW, R² 0.9586, and replay cost 66,985. The single-model incumbent scored 0.7229, 0.2905, 0.3464 MW, 0.9556, and 68,340. On 15 later held-out recorded target dates, hybrid AUC/F1/RMSE were 0.7805/0.3229/0.5266 MW. That last RMSE uses eligible energized meter readings. Historical weather forecasts and midnight complaints were reconstructed.

**Deployment.** Serialized model and coefficient files occupy 158.4 MiB. One complete CPU run produced the three official CSVs and station dashboard in 50.5 seconds in a separate process with the other evaluations idle. Each component runs its own inference entry point. See [README.md](README.md) for fresh-folder inference and CSV downloads.
