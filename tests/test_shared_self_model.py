"""Shared lifecycle contracts, independent of any application's feature layout."""

import copy
import unittest
from dataclasses import replace

from applications.gridworld.agents.metamo import MetaMoAgent
from applications.gridworld.environment import GridWorld
from applications.gridworld.predictive_self_model import GridWorldPredictiveSelfModel
from applications.gridworld.state import create_initial_motivational_state
from applications.research_assistant.state import make_state
from self_model import MotivationalSnapshot, OnlineResidual, Prediction, PredictiveSelfModel


class PersistenceAdapter:
    def __init__(self):
        self.observations = []

    def predict(self, transition_id, action_id, context):
        snapshot = MotivationalSnapshot.from_state(context)
        return Prediction(snapshot, snapshot, {"state": context})

    def learn(self, forecast, actual, feedback):
        if actual is not None:
            self.observations.append(actual)


class SharedSelfModelTests(unittest.TestCase):
    def service(self, state=None, **kwargs):
        state = create_initial_motivational_state() if state is None else state
        return PredictiveSelfModel(PersistenceAdapter(), schema=state.schema,
                                   model_key="test/persistence-v1", target="next_state", **kwargs)

    def test_same_service_supports_two_distinct_schemas(self):
        for state in (create_initial_motivational_state(), make_state()):
            model = self.service(state)
            model.forecast(transition_id=0, action_id="advance", context=state)
            actual = state.copy()
            actual.M += 0.1
            error = model.observe(0, MotivationalSnapshot.from_state(actual))
            self.assertAlmostEqual(error.modulator_mae, 0.1)
            self.assertEqual(error.goal_mae, 0.0)
            self.assertEqual(len(model.adapter.observations), 1)

    def test_input_and_returned_payload_cannot_rewrite_frozen_prediction(self):
        state = create_initial_motivational_state()
        model = self.service(state)
        original = MotivationalSnapshot.from_state(state)
        forecast = model.forecast(transition_id=0, action_id="advance", context=state)
        state.M[:] = 0.0
        forecast.prediction.payload["state"].M[:] = 1.0
        stored = model.pending(0)
        self.assertEqual(MotivationalSnapshot.from_state(stored.prediction.payload["state"]), original)
        self.assertEqual(model.observe(0, original).modulator_mae, 0.0)

    def test_schema_mismatch_and_nonfinite_values_do_not_train_or_consume(self):
        state = create_initial_motivational_state()
        model = self.service(state)
        model.forecast(transition_id=0, action_id="advance", context=state)
        snapshot = MotivationalSnapshot.from_state(state)
        wrong_names = replace(snapshot, goal_names=tuple(reversed(snapshot.goal_names)))
        for wrong in (wrong_names, MotivationalSnapshot.from_state(make_state())):
            with self.assertRaises(ValueError):
                model.observe(0, wrong)
        with self.assertRaises(ValueError):
            replace(snapshot, modulators=(float("nan"),) * len(snapshot.modulators))
        self.assertEqual(model.pending_count, 1)
        self.assertEqual(model.adapter.observations, [])

    def test_duplicate_unknown_and_reused_ids_rejected_even_after_history_eviction(self):
        state = create_initial_motivational_state()
        model = self.service(history_limit=1)
        for index in range(2):
            model.forecast(transition_id=index, action_id="advance", context=state)
            model.observe(index, MotivationalSnapshot.from_state(state))
        with self.assertRaises(ValueError):
            model.observe(0, MotivationalSnapshot.from_state(state))
        with self.assertRaises(ValueError):
            model.observe(99, None)
        with self.assertRaises(ValueError):
            model.forecast(transition_id=0, action_id="advance", context=state)
        self.assertEqual(len(model.history), 1)
        self.assertEqual(model.observation_count, 2)

    def test_missing_freeze_cancel_and_pending_limit(self):
        state = create_initial_motivational_state()
        model = self.service(max_pending=1)
        model.forecast(transition_id=0, action_id="advance", context=state)
        with self.assertRaises(RuntimeError):
            model.forecast(transition_id=1, action_id="advance", context=state)
        self.assertFalse(model.observe(0, None).observed)
        model.forecast(transition_id=1, action_id="advance", context=state)
        model.learning_enabled = False
        model.observe(1, MotivationalSnapshot.from_state(state))
        model.forecast(transition_id=2, action_id="advance", context=state)
        model.cancel_pending()
        self.assertEqual((model.missing_count, model.cancelled_count, model.pending_count), (1, 1, 0))
        self.assertEqual(model.adapter.observations, [])

    def test_residual_learns_reference_error_with_shrinkage_and_bound(self):
        learner = OnlineResidual(1, min_samples=2, prior_count=2, max_correction=0.15)
        learner.observe((0.4,), (0.6,))
        self.assertEqual(learner.predict((0.4,)), (0.4,))
        learner.observe((0.4,), (0.6,))
        self.assertAlmostEqual(learner.predict((0.4,))[0], 0.5)
        # Training target is actual - reference, not actual - corrected forecast.
        for _ in range(20):
            learner.observe((0.4,), (0.6,))
        self.assertAlmostEqual(learner.mean[0], 0.2)
        self.assertAlmostEqual(learner.predict((0.4,))[0], 0.55)
        self.assertGreater(learner.predict((0.4,))[0], 0.4)

    def test_gridworld_adapter_matches_legacy_forecasts_learning_and_errors(self):
        env = GridWorld(seed=17, max_steps=8)
        agent = MetaMoAgent(seed=17, record_transitions=True)
        legacy = GridWorldPredictiveSelfModel(agent.runtime.appraisal_profile)
        agent.reset_episode()
        state = env.reset()
        while True:
            action, _ = agent.select_action(state)
            pending = agent._pending_transition
            expected = legacy.forecast(
                transition_id=pending.transition_id, action_id=pending.action_id,
                staged_state=agent._pending_state, current_stimulus=pending.current_stimulus,
                move_inputs=pending.move_inputs,
            )
            self.assertEqual(pending.forecast, expected)
            state, _, done, _ = env.step(action)
            agent.commit_motivational_transition(next_env_state=state, done=done, executed_action=action)
            record = agent.transition_records[-1]
            legacy.observe(record)
            self.assertEqual(legacy.mean_change(pending.action_id),
                             agent.predictive_self_model.mean_change(pending.action_id))
            error = agent.self_model.history[-1]
            self.assertEqual(error.modulator_mae, legacy.evaluate(record).next_appraisal_modulator_mae)
            if done:
                break
        self.assertFalse(agent.self_model.history[-1].observed)
        clone = copy.deepcopy(agent)
        self.assertIs(clone.self_model.adapter.predictor, clone.predictive_self_model)
        self.assertIsNot(clone.predictive_self_model, agent.predictive_self_model)

    def test_gridworld_episode_reset_cancels_pending_without_learning(self):
        env = GridWorld(seed=17, max_steps=8)
        agent = MetaMoAgent(seed=17, record_transitions=True)
        agent.select_action(env.reset())
        agent.reset_episode()
        self.assertEqual(agent.self_model.pending_count, 0)
        self.assertEqual(agent.self_model.cancelled_count, 1)
        self.assertEqual(agent.self_model.observation_count, 0)
        other = MetaMoAgent(seed=17, record_transitions=True)
        self.assertIsNot(agent.self_model.adapter.predictor, other.self_model.adapter.predictor)


if __name__ == "__main__":
    unittest.main()
