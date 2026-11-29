# Judge demonstration

1. Run the prediction command from README.md on the judge’s new data folder. Open `dashboard.html` in its output directory. The three components load their weights and make live forecasts.
2. For the organizer example, select **GS1**, **2026-07-08**. At 18:00 the hybrid forecasts **43.79 MW** of full-service demand against **35.59 MW** of supply. The plan sheds **F11, F21**. Predicted online draw, including pickup, is **33.08 MW**.
3. In the 18:00–24:00 block, show critical feeder **F16**. Its predicted trip probability is **47.5%** and its trip flag is **1**. A critical feeder remains energized under the shedding plan. The trip flag identifies a risk for the operator to monitor.
4. Switch station and date. Download the three CSVs and show that their row IDs match the supplied query files. The model card reports validation on new simulated dates and on actual recorded trips and energized meters.

The example values are model forecasts. The organizer keeps official target outcomes private.
