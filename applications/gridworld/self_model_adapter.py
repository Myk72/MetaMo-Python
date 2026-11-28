"""Connect the existing GridWorld learner to MetaMo's shared lifecycle."""

from dataclasses import dataclass

from applications.gridworld.predictive_self_model import GridWorldPredictiveSelfModel
from applications.gridworld.stimulus import GridWorldStimulus
from applications.gridworld.transition_record import GridWorldTransitionRecord, MoveForecastInputs
from core.state import MotivationalState
from self_model import Forecast, MotivationalSnapshot, Prediction


@dataclass(frozen=True)
class GridWorldForecastContext:
    staged_state: MotivationalState
    current_stimulus: GridWorldStimulus
    move_inputs: MoveForecastInputs | None = None


class GridWorldSelfModelAdapter:
    def __init__(self, predictor: GridWorldPredictiveSelfModel):
        self.predictor = predictor

    def predict(self, transition_id: int, action_id: str,
                context: GridWorldForecastContext) -> Prediction:
        forecast = self.predictor.forecast(
            transition_id=transition_id, action_id=action_id,
            staged_state=context.staged_state,
            current_stimulus=context.current_stimulus,
            move_inputs=context.move_inputs,
        )
        return Prediction(state=forecast.predicted_next_appraisal, payload=forecast)

    def learn(self, forecast: Forecast, actual: MotivationalSnapshot | None,
              feedback: GridWorldTransitionRecord | None) -> None:
        if feedback is None or feedback.forecast != forecast.prediction.payload:
            raise ValueError("GridWorld observation requires its original transition record")
        if feedback.transition_id != forecast.transition_id or feedback.action_id != forecast.action_id:
            raise ValueError("GridWorld observation ID/action differs from the frozen forecast")
        if actual != feedback.observed_next_appraisal or (feedback.done and actual is not None):
            raise ValueError("GridWorld appraisal target differs from the recorded outcome")
        self.predictor.observe(feedback)
