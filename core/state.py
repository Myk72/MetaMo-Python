from dataclasses import dataclass
from typing import Dict

import numpy as np

from core.config import (NUM_GOALS, NUM_MODULATORS)


def _require_finite(values, name: str) -> None:
    """Raise ValueError if `values` contains NaN or infinity."""
    if not np.all(np.isfinite(np.asarray(values, dtype=np.float64))):
        raise ValueError(f"{name} must contain only finite values (no NaN or inf)")


def validate_goal_update(delta_g: np.ndarray) -> np.ndarray:
    """
    Validate a proposed goal-vector update (Delta G) before it is applied,
    scored or passed to the safety projection. Returns the update as a float array.
    """
    delta_g = np.asarray(delta_g, dtype=np.float64)
    if delta_g.shape != (NUM_GOALS,):
        raise ValueError(f"Delta G vector must have length {NUM_GOALS}")
    _require_finite(delta_g, "Proposed goal update (delta_g)")
    return delta_g


@dataclass
class MotivationalState:
    """
    Represents the motivational state object X = G x M in the MetaMo category[cite: 28, 103, 305].
    """

    G: np.ndarray  # Vector of goal intensities/weights[cite: 108].
    M: np.ndarray  # Vector of continuous OpenPsi modulators[cite: 115].

    def __post_init__(self):
        """Ensure vectors are initialized with the correct dimensions."""
        if self.G.shape[0] != NUM_GOALS:
            raise ValueError(f"Goal vector must have length {NUM_GOALS}")
        if self.M.shape[0] != NUM_MODULATORS:
            raise ValueError(f"Modulator vector must have length {NUM_MODULATORS}")
        _require_finite(self.G, "Goal vector (G)")
        _require_finite(self.M, "Modulator vector (M)")

    def copy(self) -> "MotivationalState":
        """Creates a deep copy of the state for safe functional updates."""
        return MotivationalState(self.G.copy(), self.M.copy())

    def distance_to(self, other: "MotivationalState") -> float:
        """
        Calculates the distance d(x, y) between two states.
        Essential for checking the contractive update law: d(F(x), F(y)) <= c*d(x,y) + epsilon[cite: 30, 132].
        """
        dist_G = np.linalg.norm(self.G - other.G)
        dist_M = np.linalg.norm(self.M - other.M)
        return dist_G + dist_M


@dataclass
class Stimulus:
    """
    Represents an external or internal event (s) passed to the Appraisal Comonad (Psi)[cite: 54, 314].
    """

    novelty: float  # Triggers arousal and approach[cite: 56, 161, 188].
    conduciveness: (
        float  # Goal conduciveness; triggers valence and resolution[cite: 54, 188].
    )
    risk: float  # Triggers threshold and securing (caution)[cite: 54, 62, 188].
    effort: float = 0.0  # Cognitive or physical effort required[cite: 54].


@dataclass
class Action:
    """
    Represents a candidate action or inference rule evaluated by the Decision Monad (D)[cite: 166, 186].
    """

    id: str
    # Measures alignment (corr or rel) with each primary goal[cite: 168, 192].
    goal_correlations: np.ndarray
    # Estimates potential ethical breach or operational risk[cite: 216, 217].
    risk_estimate: float
    # Expected modification to the goal vector (Delta G) if selected[cite: 120, 169].
    delta_g: np.ndarray

    def __post_init__(self):
        if self.goal_correlations.shape[0] != NUM_GOALS:
            raise ValueError(f"Correlations vector must have length {NUM_GOALS}")
        if self.delta_g.shape[0] != NUM_GOALS:
            raise ValueError(f"Delta G vector must have length {NUM_GOALS}")
        _require_finite(self.goal_correlations, "Action goal_correlations")
        validate_goal_update(self.delta_g)
        if not np.isfinite(self.risk_estimate):
            raise ValueError("Action risk_estimate must be finite (no NaN or inf)")