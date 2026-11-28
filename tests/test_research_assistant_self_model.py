"""Offline tests: perception/response boundaries are mocked, MetaMo is real."""

import unittest
from unittest.mock import patch

import numpy as np

from applications.research_assistant.calibration import calibrate_perception
from applications.research_assistant.engine import MetaMoEngine
from applications.research_assistant.self_model_adapter import AssistantForecastContext
from applications.research_assistant.stimulus import (
    ResearchAssistantPerception, ResearchAssistantSignals, ResearchAssistantStimulus,
)
from self_model import MotivationalSnapshot


def perception(risk=0.2):
    return ResearchAssistantPerception(
        ResearchAssistantStimulus(0.4, 0.7, risk, 0.3),
        ResearchAssistantSignals("answer", 0.1, 0.2, 0.1, 0.1, 0.3,
                                 risk, 0.0, 0.1, 0.0),
    )


class ResearchAssistantSelfModelTests(unittest.TestCase):
    def process(self, engine, stimulus):
        with patch("applications.research_assistant.engine.get_perception_from_text",
                   return_value=stimulus), patch.object(
                       engine.assistant, "generate_final_response", return_value="offline response"):
            return engine.process("example request")

    def test_delayed_target_uses_previous_committed_state_and_new_perception(self):
        engine = MetaMoEngine()
        first = self.process(engine, perception())
        self.assertIsNone(first.prediction_error)
        self.assertEqual(engine.self_model.observation_count, 0)
        previous = engine.self_model.pending(0)
        merged = engine.bimonad.parallel_merge(engine.state_curiosity, engine.state_ethics)
        self.assertEqual(MotivationalSnapshot.from_state(merged),
                         MotivationalSnapshot.from_state(previous.prediction.payload.committed_state))
        next_perception = perception(0.8)
        actual = engine.self_model.adapter.observation(
            previous, calibrate_perception(next_perception).perception
        )
        expected = np.mean(np.abs(np.array(previous.prediction.state.modulators) - actual.modulators))
        second = self.process(engine, next_perception)
        self.assertAlmostEqual(second.prediction_error.modulator_mae, expected)
        self.assertEqual(second.prediction_error.transition_id, 0)
        self.assertEqual(engine.self_model.adapter.learners[first.action_id].count, 1)
        self.assertEqual(engine.self_model.pending_count, 1)
        engine.finish_self_model_session()
        engine.finish_self_model_session()
        self.assertEqual(engine.self_model.missing_count, 1)
        self.assertEqual(engine.self_model.pending_count, 0)
        self.assertEqual(engine.self_model.adapter.learners[first.action_id].count, 1)

    def test_predictions_do_not_change_actions_responses_or_live_states(self):
        enabled, disabled = MetaMoEngine(), MetaMoEngine(predictive_self_model_enabled=False)
        for risk in (0.1, 0.7, 0.3):
            first = self.process(enabled, perception(risk))
            second = self.process(disabled, perception(risk))
            self.assertEqual(first.action_id, second.action_id)
            self.assertEqual(first.text, second.text)
            self.assertEqual(first.self_model_drift, second.self_model_drift)
            for name in ("state_curiosity", "state_ethics"):
                np.testing.assert_array_equal(getattr(enabled, name).G, getattr(disabled, name).G)
                np.testing.assert_array_equal(getattr(enabled, name).M, getattr(disabled, name).M)
        self.assertEqual(disabled.self_model.pending_count, 0)
        self.assertEqual(disabled.self_model.history, ())
        self.assertEqual(disabled.self_model.adapter.learners, {})

    def test_reference_and_learned_forecasts_scored_before_update(self):
        engine = MetaMoEngine()
        model = engine.self_model
        adapter = model.adapter
        context = AssistantForecastContext(engine.state_curiosity, perception(0.1))
        for index in range(8):
            forecast = model.forecast(transition_id=index, action_id="answer", context=context)
            actual = adapter.observation(forecast, perception(0.8))
            error = model.observe(index, actual)
        self.assertLess(error.modulator_mae, error.reference_modulator_mae)
        self.assertEqual(adapter.learners["answer"].count, 8)
        self.assertEqual(error.goal_mae, 0.0)
        model.learning_enabled = False
        frozen = model.forecast(transition_id=8, action_id="answer", context=context)
        model.observe(8, adapter.observation(frozen, perception(0.8)))
        self.assertEqual(adapter.learners["answer"].count, 8)
        separate = MetaMoEngine()
        self.assertEqual(separate.self_model.adapter.learners, {})

    def test_response_failure_does_not_create_or_train_a_new_forecast(self):
        engine = MetaMoEngine()
        before = MotivationalSnapshot.from_state(engine.state_curiosity)
        with patch("applications.research_assistant.engine.get_perception_from_text",
                   return_value=perception()), patch.object(
                       engine.assistant, "generate_final_response", side_effect=RuntimeError("offline")):
            with self.assertRaises(RuntimeError):
                engine.process("example request")
        self.assertEqual(engine.self_model.pending_count, 0)
        self.assertEqual(engine.self_model.adapter.learners, {})
        self.assertEqual(MotivationalSnapshot.from_state(engine.state_curiosity), before)

    def test_failed_response_after_feedback_can_resume_without_double_learning(self):
        engine = MetaMoEngine()
        self.process(engine, perception())
        before = MotivationalSnapshot.from_state(engine.state_curiosity)
        with patch("applications.research_assistant.engine.get_perception_from_text",
                   return_value=perception(0.7)), patch.object(
                       engine.assistant, "generate_final_response", side_effect=RuntimeError("offline")):
            with self.assertRaises(RuntimeError):
                engine.process("second request")
        # The new perception was observed, even though generating its response failed.
        self.assertEqual(engine.self_model.observation_count, 1)
        self.assertEqual(engine.self_model.pending_count, 0)
        self.assertEqual(MotivationalSnapshot.from_state(engine.state_curiosity), before)
        self.process(engine, perception(0.7))
        self.assertEqual(engine.self_model.observation_count, 1)
        self.assertEqual(sum(v.count for v in engine.self_model.adapter.learners.values()), 1)
        self.assertEqual(engine.self_model.pending_count, 1)
        self.process(engine, perception(0.3))
        self.assertEqual(engine.self_model.observation_count, 2)


if __name__ == "__main__":
    unittest.main()
