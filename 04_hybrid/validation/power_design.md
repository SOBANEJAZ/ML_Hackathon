# Hybrid demand and dispatch

The hybrid blends the three upgraded forecasts with two estimates from the seven days before each target. The first estimate applies organizer-trained weather and calendar effects to recent clean meter readings. The second adjusts observations from the same hour for temperature, weekend and holiday differences. When recent weekday behavior matches the organizer-trained curve, the blend gives the deployed forecasts more weight. On a feeder with insufficient clean history, it uses only deployed forecasts.

The scheduler estimates independent feeder error and common station error. The common error increases when the three models disagree about station demand or when recent meters disagree with the forecast. It constructs two schedules with different initial uncertainty settings, then optimizes eligible feeders against the same expected loss. It selects the schedule with lower expected loss under that shared assumption. The objective includes cold-load pickup, whole-station overload, priority-weighted interrupted demand and the organizer’s duration penalties. Critical feeders stay energized.

## Development selection

All model choices used the original three 15-day synthetic development suites and an organizer-training diagnostic. The scheduling comparison used alternating dates in each suite for the configuration search. Increasing local uncertainty from the dispersion of recent weekday-adjusted measurements added cost on this subset. A third schedule initialization also added cost. The release retains two initializations. The complete 45-day results below include selection data.

| Upgrade | Demand RMSE (MW) | Replay cost | Overloaded station-hours |
| --- | ---: | ---: | ---: |
| agy | 0.340482 | 31,342.05 | 94 |
| codex | 0.340495 | 30,845.27 | 83 |
| mlthingy | 0.339665 | 31,303.57 | 91 |
| Hybrid | 0.321052 | 28,266.20 | 78 |

## Organizer training check

The archived agy predictions from its final timed fold and an independently refitted codex demand model supply a two-model diagnostic. The codex model and the physical forecast coefficients train on records dated before March 1, 2026. The evaluation takes every third day from March onward, restricted to clean meter labels with an agy prediction from that fold. It compares the two upgraded models’ mean against that same mean with the hybrid’s additional weather-adjusted analog term. This isolates the term on organizer records. A temporally valid third-model forecast was unavailable, which limits inference about the deployed three-model blend.

Run `validate.py` for the development table and `validate_source_adjustment.py` for the chronological diagnostic. Both scripts write companion CSVs in this directory. The production module and its three local dependencies are recorded in the [frozen manifest](../../hybrid_benchmark/frozen.json).
