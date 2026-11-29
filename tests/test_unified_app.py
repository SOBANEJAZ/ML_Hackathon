"""End-to-end smoke tests for the unified FEEDER-24 repository and Streamlit Control Room."""
from __future__ import annotations

import unittest
from pathlib import Path

from app_core.inputs import inspect_input, prepare_input
from app_core.registry import MODEL_BY_KEY, MODEL_KEYS, REPO_ROOT, SCENARIOS
from app_core.runner import load_official_submissions, run_models
from app_core.scoring import score_predictions
from app_core.ui import pairwise_official_diff


class UnifiedRepoTests(unittest.TestCase):
    def test_numbered_folders_and_docs_exist(self):
        for key in MODEL_KEYS:
            spec = MODEL_BY_KEY[key]
            self.assertTrue(spec.folder.is_dir(), f"Missing {spec.folder}")
            self.assertTrue(spec.readme_path.is_file(), f"Missing {spec.readme_path}")
            self.assertTrue(spec.model_card_path.is_file(), f"Missing {spec.model_card_path}")
            for fname in ("submission_a.csv", "submission_b.csv", "submission_c.csv"):
                self.assertTrue((spec.submission_dir / fname).is_file(), f"Missing {spec.submission_dir / fname}")

    def test_official_submissions_load_and_diff(self):
        official = load_official_submissions()
        self.assertEqual(set(official.keys()), {"codex", "agy", "retro", "hybrid"})
        for key, item in official.items():
            self.assertEqual(item["summary"]["task_a"]["rows"], 2400, f"{key} task_a rows")
            self.assertEqual(item["summary"]["task_b"]["rows"], 14400, f"{key} task_b rows")
            self.assertEqual(item["summary"]["task_c"]["rows"], 14400, f"{key} task_c rows")
        diff = pairwise_official_diff(official["codex"]["files"], official["hybrid"]["files"])
        self.assertEqual(diff["trip_rows"], 2400)
        self.assertEqual(diff["demand_rows"], 14400)
        self.assertEqual(diff["shed_rows"], 14400)

    def test_bundled_scenarios_inspect_cleanly(self):
        examples = REPO_ROOT / "examples"
        for key in SCENARIOS:
            win_zip = examples / f"{key}_window.zip"
            ans_zip = examples / f"{key}_answers.zip"
            self.assertTrue(win_zip.is_file())
            self.assertTrue(ans_zip.is_file())
            preview = inspect_input(archive_bytes=win_zip.read_bytes())
            self.assertGreaterEqual(preview["n_windows"], 1)
            self.assertEqual(preview["n_stations"], 5)
            self.assertEqual(preview["n_feeders"], 40)

    def test_all_four_models_run_and_score_on_tight_supply(self):
        win_zip = REPO_ROOT / "examples" / "tight_supply_window.zip"
        ans_zip = REPO_ROOT / "examples" / "tight_supply_answers.zip"
        with prepare_input(archive_bytes=win_zip.read_bytes()) as prepared:
            out = run_models(["codex", "agy", "retro", "hybrid"], prepared)
        self.assertEqual(out["models"], ["codex", "agy", "retro", "hybrid"])
        for key in out["models"]:
            res = out["results"][key]
            self.assertEqual(res["summary"]["task_c"]["critical_shed_violations"], 0, key)
            score = score_predictions(ans_zip, res["files"], **out["scoring_inputs"])
            self.assertGreater(score["task_b"]["r2"], 0.80, key)
            self.assertLess(score["task_c"]["total_cost"], score["task_c"]["all_on_cost"], key)
            self.assertEqual(score["task_c"]["critical_violations"], 0, key)

    def test_streamlit_app_renders_and_runs_inference_without_error(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=45)
        at.run()
        self.assertFalse(at.exception, f"Initial render failed: {at.exception}")
        # Select Codex (index 0) and click Run Inference to exercise Results + Station Explorer tabs
        at.selectbox[0].select("codex").run()
        at.button[0].click().run()
        self.assertFalse(at.exception, f"Inference run inside Streamlit failed: {at.exception}")
        self.assertIn("f24_active_run", at.session_state)
        self.assertEqual(at.session_state["f24_active_run"]["models"], ["codex"])
        self.assertIsNotNone(at.session_state["f24_active_run"]["scores"])


if __name__ == "__main__":
    unittest.main()
