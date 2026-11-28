"""Forecast -> frozen observation pairing -> evaluation -> adapter learning.

One service belongs to one agent/session and one target/schema/version. It does
not select actions, commit motivational states, or import any application.
"""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from math import fsum
from typing import Any, Generic, Protocol, TypeVar

from core.schema import MotivationSchema
from self_model.snapshot import MotivationalSnapshot

Context = TypeVar("Context")
Feedback = TypeVar("Feedback")


@dataclass(frozen=True)
class Prediction:
    state: MotivationalSnapshot
    reference: MotivationalSnapshot | None = None
    payload: Any = None  # Application-owned forecast details; never interpreted here.


@dataclass(frozen=True)
class Forecast:
    transition_id: int
    action_id: str
    model_key: str  # Application + feature/target version, not interchangeable weights.
    target: str
    prediction: Prediction


@dataclass(frozen=True)
class ForecastError:
    transition_id: int
    goal_mae: float | None
    modulator_mae: float | None
    reference_goal_mae: float | None
    reference_modulator_mae: float | None
    observed: bool


class SelfModelAdapter(Protocol[Context, Feedback]):
    def predict(self, transition_id: int, action_id: str, context: Context) -> Prediction:
        """Use only information available before the target observation."""
        ...

    def learn(self, forecast: Forecast, actual: MotivationalSnapshot | None,
              feedback: Feedback | None) -> None:
        """Update after scoring; missing targets must not become training labels."""
        ...


def _mae(predicted: tuple[float, ...], actual: tuple[float, ...]) -> float:
    return fsum(abs(p - a) for p, a in zip(predicted, actual)) / len(actual) if actual else 0.0


class PredictiveSelfModel(Generic[Context, Feedback]):
    def __init__(self, adapter: SelfModelAdapter[Context, Feedback], *,
                 schema: MotivationSchema, model_key: str, target: str,
                 history_limit: int = 256, max_pending: int = 32):
        if not model_key.strip() or not target.strip():
            raise ValueError("model_key and target must identify the prediction semantics")
        if history_limit < 1 or max_pending < 1:
            raise ValueError("history_limit and max_pending must be positive")
        self.adapter = adapter
        self.schema = schema
        self.model_key = model_key
        self.target = target
        self.learning_enabled = True
        self.max_pending = max_pending
        self._pending: dict[int, Forecast] = {}
        self._history: deque[ForecastError] = deque(maxlen=history_limit)
        self._last_id = -1
        self.observation_count = 0
        self.missing_count = 0
        self.cancelled_count = 0

    @property
    def history(self) -> tuple[ForecastError, ...]:
        return tuple(self._history)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def pending(self, transition_id: int) -> Forecast:
        """Return an isolated copy so callers cannot rewrite the scoring target."""
        if transition_id not in self._pending:
            raise ValueError("no pending forecast for this transition (unknown or already observed)")
        return deepcopy(self._pending[transition_id])

    def forecast(self, *, transition_id: int, action_id: str, context: Context) -> Forecast:
        if not isinstance(transition_id, int) or transition_id <= self._last_id:
            raise ValueError("transition IDs must be non-negative and strictly increasing")
        if not action_id.strip():
            raise ValueError("action_id must be non-empty")
        if len(self._pending) >= self.max_pending:
            raise RuntimeError("pending forecast limit reached; observe or cancel first")
        prediction = self.adapter.predict(transition_id, action_id, deepcopy(context))
        prediction.state.validate_schema(self.schema)
        if prediction.reference is not None:
            prediction.reference.validate_schema(self.schema)
        forecast = Forecast(transition_id, action_id, self.model_key, self.target, prediction)
        self._pending[transition_id] = deepcopy(forecast)
        self._last_id = transition_id
        return deepcopy(forecast)

    def observe(self, transition_id: int, actual: MotivationalSnapshot | None, *,
                feedback: Feedback | None = None) -> ForecastError:
        forecast = self.pending(transition_id)
        if actual is None:
            error = ForecastError(transition_id, None, None, None, None, False)
        else:
            actual.validate_schema(self.schema)
            prediction = forecast.prediction
            reference = prediction.reference
            error = ForecastError(
                transition_id,
                _mae(prediction.state.goals, actual.goals),
                _mae(prediction.state.modulators, actual.modulators),
                None if reference is None else _mae(reference.goals, actual.goals),
                None if reference is None else _mae(reference.modulators, actual.modulators),
                True,
            )
        # Scores use the stored pre-observation prediction, never a newly trained one.
        if self.learning_enabled:
            self.adapter.learn(forecast, actual, deepcopy(feedback))
        del self._pending[transition_id]
        self._history.append(error)
        self.observation_count += int(error.observed)
        self.missing_count += int(not error.observed)
        return error

    def cancel_pending(self) -> None:
        """Abandon unmatched forecasts at a reset; keep learned parameters/history."""
        self.cancelled_count += len(self._pending)
        self._pending.clear()
