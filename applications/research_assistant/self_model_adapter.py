"""Forecast the next request's appraisal; never model or generate LLM wording."""

from dataclasses import dataclass

from applications.research_assistant.appraisal_profile import RESEARCH_ASSISTANT_APPRAISAL_PROFILE
from applications.research_assistant.stimulus import ResearchAssistantPerception
from core.state import MotivationalState
from self_model import Forecast, MotivationalSnapshot, OnlineResidual, Prediction


@dataclass(frozen=True)
class AssistantForecastContext:
    committed_state: MotivationalState
    perception: ResearchAssistantPerception


class ResearchAssistantSelfModelAdapter:
    """Persistence appraisal + shared online mean residual for each action category.

    The target is appraisal of the merged committed state at the next request,
    before any new decision. Goals are unchanged by this appraisal profile;
    only modulator residuals are learned. Each engine owns its own learners.
    """

    def __init__(self):
        self.profile = RESEARCH_ASSISTANT_APPRAISAL_PROFILE
        self.learners: dict[str, OnlineResidual] = {}

    def predict(self, transition_id: int, action_id: str,
                context: AssistantForecastContext) -> Prediction:
        reference = MotivationalSnapshot.from_state(
            self.profile.appraise(context.committed_state, context.perception)
        )
        learner = self.learners.get(action_id)
        values = reference.modulators if learner is None else learner.predict(reference.modulators)
        predicted = MotivationalSnapshot(
            reference.goal_names, reference.goals, reference.modulator_names,
            tuple(max(0.0, min(1.0, value)) for value in values),
        )
        return Prediction(predicted, reference, context)

    def observation(self, forecast: Forecast,
                    perception: ResearchAssistantPerception) -> MotivationalSnapshot:
        """Use the original committed state with the newly arrived perception."""
        return MotivationalSnapshot.from_state(
            self.profile.appraise(forecast.prediction.payload.committed_state, perception)
        )

    def learn(self, forecast: Forecast, actual: MotivationalSnapshot | None,
              feedback: None) -> None:
        if actual is None:
            return
        reference = forecast.prediction.reference
        if reference is None:
            raise ValueError("research assistant residual learning requires a frozen reference")
        learner = self.learners.setdefault(
            forecast.action_id, OnlineResidual(len(reference.modulators))
        )
        learner.observe(reference.modulators, actual.modulators)
