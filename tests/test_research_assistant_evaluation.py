"""Evaluation protocol checks; scripted fixtures are explicitly not live data."""

import unittest
from dataclasses import asdict

from applications.research_assistant.engine import _perception_snapshot
from applications.research_assistant.evaluate_self_model import (
    TRAIN_TURNS, decode_perception, error_summary, evaluate_session,
)
from tests.test_research_assistant_self_model import perception


class ResearchAssistantEvaluationTests(unittest.TestCase):
    def test_perception_round_trip_preserves_all_inputs(self):
        original = perception(0.8)
        self.assertEqual(asdict(decode_perception(_perception_snapshot(original))), asdict(original))

    def test_frozen_holdout_parity_missing_target_and_pair_counts(self):
        turns = [{"prompt": "A scripted test", "response": {
            "raw_perception": _perception_snapshot(perception(risk)), "text": "offline fixture"
        }} for risk in [0.2] * TRAIN_TURNS + [0.8, 0.2, 0.8, 0.2]]
        result = evaluate_session(turns, freeze_after=TRAIN_TURNS)
        self.assertTrue(result["behavior_parity"])
        self.assertTrue(result["frozen_parameters_unchanged"])
        self.assertEqual(result["all"]["observations"], 11)
        self.assertEqual(result["later_turns"]["observations"], 4)
        self.assertEqual(sum(result["learner_counts"].values()), TRAIN_TURNS - 1)
        self.assertEqual(result["missing_last_target"], 1)

    def test_zero_baseline_error_is_not_reported_as_percentage_improvement(self):
        result = error_summary([{
            "modulator_mae": 0.1, "reference_modulator_mae": 0.0,
            "corrected": True, "names": ["valence"],
            "coordinate_errors": [0.1], "reference_coordinate_errors": [0.0],
        }])
        self.assertIsNone(result["improvement_percent"])
        self.assertEqual(result["learned_minus_reference"], 0.1)


if __name__ == "__main__":
    unittest.main()
