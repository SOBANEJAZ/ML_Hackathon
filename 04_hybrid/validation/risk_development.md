# Hybrid trip-risk selection

The frozen hybrid combines the refined models on the log-odds scale with **25% agy, 10% codex and 65% mlthingy**. It flags probabilities **at or above 0.132**. The three development folds independently chose that threshold for the selected weights. The deployment function uses the Python standard library and matches each forecast to its requested row ID. [Runtime implementation](../../hybrid/risk.py) · [Frozen parameters](../../hybrid/risk_config.json)

| Trip-risk model | Blocked synthetic AUC | Blocked synthetic F1 | June organizer AUC | June organizer F1 |
| --- | ---: | ---: | ---: | ---: |
| Selected hybrid | .74080 | .30061 | .81263* | .41698* |
| Earlier 35% agy hybrid | .74000 | .29689 | .81252* | .41703* |
| Equal-weight pool | .73964 | .29512 | .81228* | .41815* |
| agy | .73155 | .29226 | .81169 | .40885 |
| codex | .73746 | .30025 | .80635 | .41631 |
| mlthingy | .74201 | .30846 | — | — |

*The organizer comparison covers the **two-model projection**. It drops mlthingy and renormalizes the agy and codex weights because the mlthingy archive supplies no paired out-of-fold probabilities. The individual organizer entries use the corresponding source-only risk corrections. Synthetic scores use all three genuine native prediction series and refit each risk correction with the scored synthetic suite excluded. mlthingy alone reached .30964 F1 when calibrated with the hybrid threshold procedure instead of its existing procedure. [Fold scores and controls](risk_validation.json) · [Weight sensitivity](risk_weight_sensitivity.json) · [mlthingy source limitation](../source_risk/retro_validation/archive_audit.md)

The three suites contain 7,200 labeled feeder-blocks across 45 days. The selected hybrid scored .71950/.28169 AUC/F1 on seasonal, .73676/.29106 on meter disruptions, and .77910/.32209 on tight supply. Reducing the agy share from 35% improved pooled AUC and F1. A 15% agy, 10% codex alternative gave .74136 AUC and .29865 F1. mlthingy alone remained the strongest development trip classifier. The weight search and context experiment used these suites repeatedly, so these figures are development evidence. [Selection protocol](risk_design.md) · [Weight sensitivity](risk_weight_sensitivity.json)

For the source check, the mutually available forward agy and codex probabilities cover April, May, and June 2026. April fit each component’s source-only correction, May calibrated weights and thresholds, and June supplied 4,800 source validation blocks with 468 events. agy’s previously published blend was selected using archived cross-validation. The native June metrics were .81145/.40876 for agy and .80869/.41429 for codex. A residual weather and trip-recency model improved the three-model development pool but failed the prespecified June F1 tolerance. June was reused as a selection guard for the final sensitivity analysis. Neither organizer public-test histories, the earlier confirmation and reserve results, nor the newest holdout entered the experiment’s fits or selection calculations. [Source experiment](../source_risk/design.md) · [Residual comparison](risk_context_validation.json)

Reproduce from the repository root using the cached organizer features and native out-of-fold predictions created by the previous source experiment. Run the following commands in order with the one-thread project Python environment. [Source-cache preparation](../source_risk/RESULTS.md)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.worktrees/agy/.venv/bin/python ModelLab/experiments/hybrid_risk/train_risk_hybrid.py --source-cache /tmp/feeder24-source-risk-v2
.worktrees/agy/.venv/bin/python ModelLab/experiments/hybrid_risk/validate_risk_context.py --source-cache /tmp/feeder24-source-risk-v2
.worktrees/agy/.venv/bin/python ModelLab/experiments/hybrid_risk/weight_sensitivity.py --source-cache /tmp/feeder24-source-risk-v2
```
