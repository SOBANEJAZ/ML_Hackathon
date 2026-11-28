"""Regression checks for synthetic cases that reuse the same organizer row IDs."""
import csv
import io
import unittest
from pathlib import Path
from zipfile import ZipFile

from mvp.inputs import prepare_input, scoring_inputs
from mvp.scoring import score_predictions


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def make_output(columns, rows):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(columns)
    writer.writerows(rows)
    return buf.getvalue().encode()


class ScoredExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with prepare_input("Example", EXAMPLES / "tight_supply_window.zip") as inputs:
            cls.context = scoring_inputs(inputs)
        with ZipFile(EXAMPLES / "tight_supply_answers.zip") as answers:
            def records(name):
                return list(csv.DictReader(answers.read(name).decode().splitlines()))
            trips = records("task_a_truth.csv")
            loads = records("task_b_truth.csv")

        # Reverse the predictions to exercise the scorer's joins on row ID.
        cls.predictions = {
            "submission_a.csv": make_output(
                ("row_id", "trip_prob", "trip_flag"),
                ((r["row_id"], r["trip"], r["trip"]) for r in reversed(trips))),
            "submission_b.csv": make_output(
                ("row_id", "demand_mw"),
                ((r["row_id"], r["demand_mw"]) for r in reversed(loads))),
            "submission_c.csv": make_output(
                ("row_id", "shed"),
                ((r["row_id"], 0) for r in reversed(loads))),
        }

    def test_perfect_predictions_match_labels_in_any_order(self):
        report = score_predictions(EXAMPLES / "tight_supply_answers.zip", self.predictions, **self.context)
        self.assertEqual(report["task_a"]["roc_auc"], 1.0)
        self.assertEqual(report["task_a"]["f1"], 1.0)
        self.assertEqual(report["task_b"]["rmse_mw"], 0.0)
        self.assertEqual(report["task_c"]["shed_feeder_hours"], 0)

    def test_reject_other_day_with_same_query_ids(self):
        with self.assertRaisesRegex(ValueError, "different input queries"):
            score_predictions(EXAMPLES / "seasonal_answers.zip", self.predictions, **self.context)
