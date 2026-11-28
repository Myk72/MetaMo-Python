"""Immutable, named state coordinates shared by all application adapters."""

from dataclasses import dataclass
from math import isfinite

from core.schema import MotivationSchema
from core.state import MotivationalState


@dataclass(frozen=True)
class MotivationalSnapshot:
    goal_names: tuple[str, ...]
    goals: tuple[float, ...]
    modulator_names: tuple[str, ...]
    modulators: tuple[float, ...]

    def __post_init__(self):
        for names_field, values_field in (
            ("goal_names", "goals"), ("modulator_names", "modulators")
        ):
            names = tuple(getattr(self, names_field))
            values = tuple(float(value) for value in getattr(self, values_field))
            if len(names) != len(values) or len(set(names)) != len(names):
                raise ValueError("snapshot coordinates must have unique names and matching lengths")
            if not all(isinstance(name, str) and name.strip() for name in names):
                raise ValueError("snapshot coordinate names must be non-empty strings")
            if not all(isfinite(value) for value in values):
                raise ValueError("snapshot coordinates must be finite")
            object.__setattr__(self, names_field, names)
            object.__setattr__(self, values_field, values)

    @classmethod
    def from_state(cls, state: MotivationalState) -> "MotivationalSnapshot":
        return cls(state.schema.goal_names, tuple(state.G),
                   state.schema.modulator_names, tuple(state.M))

    def validate_schema(self, schema: MotivationSchema) -> None:
        if (self.goal_names != schema.goal_names
                or self.modulator_names != schema.modulator_names):
            raise ValueError("snapshot coordinate schema differs from the self-model schema")
