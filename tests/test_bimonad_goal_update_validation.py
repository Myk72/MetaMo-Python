import numpy as np
import pytest

import category.bimonad as bimonad
from category.bimonad import MetaMoPseudoBimonad
from core.config import NUM_GOALS, NUM_MODULATORS
from core.state import Action, MotivationalState, Stimulus


class _IdentityAppraisal:
    """Appraisal stub that leaves the state unchanged."""

    def appraise(self, state, stimulus):
        return state


class _FixedDeltaDecision:
    """A custom decision monad whose proposed goal update is chosen by the test."""

    def __init__(self, delta_g):
        self.delta_g = delta_g

    def decide(self, state, candidates):
        return candidates[0], self.delta_g


def _state():
    return MotivationalState(G=np.full(NUM_GOALS, 0.5), M=np.full(NUM_MODULATORS, 0.5))


def _stimulus():
    return Stimulus(novelty=0.1, conduciveness=0.1, risk=0.1)


def _candidates():
    return [
        Action(
            id="a",
            goal_correlations=np.zeros(NUM_GOALS),
            risk_estimate=0.0,
            delta_g=np.zeros(NUM_GOALS),
        )
    ]


def _spy_on_safety_steps(monkeypatch):
    """Record any call to the damping or projection steps."""
    calls = []
    monkeypatch.setattr(
        bimonad, "apply_homeostatic_damping", lambda *a, **k: calls.append("damping")
    )
    monkeypatch.setattr(
        bimonad, "project_to_safe_region", lambda *a, **k: calls.append("projection")
    )
    return calls


def test_valid_goal_update_still_works():
    bm = MetaMoPseudoBimonad(_IdentityAppraisal(), _FixedDeltaDecision(np.zeros(NUM_GOALS)))

    action, next_state = bm._compute_transition(_state(), _stimulus(), _candidates())

    assert action.id == "a"
    assert np.all(np.isfinite(next_state.G))

    via_delta = bm._state_from_delta(_state(), np.zeros(NUM_GOALS))
    assert np.all(np.isfinite(via_delta.G))


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_transition_rejects_non_finite_decision_update_before_safety_steps(
    monkeypatch, bad_val
):
    calls = _spy_on_safety_steps(monkeypatch)
    delta = np.zeros(NUM_GOALS)
    delta[0] = bad_val
    bm = MetaMoPseudoBimonad(_IdentityAppraisal(), _FixedDeltaDecision(delta))

    with pytest.raises(ValueError, match="delta_g"):
        bm._compute_transition(_state(), _stimulus(), _candidates())

    assert calls == []  # rejected before damping or projection ran


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_state_from_delta_rejects_non_finite_update_before_safety_steps(
    monkeypatch, bad_val
):
    calls = _spy_on_safety_steps(monkeypatch)
    delta = np.zeros(NUM_GOALS)
    delta[0] = bad_val
    bm = MetaMoPseudoBimonad(_IdentityAppraisal(), _FixedDeltaDecision(np.zeros(NUM_GOALS)))

    with pytest.raises(ValueError, match="delta_g"):
        bm._state_from_delta(_state(), delta)

    assert calls == []


def test_wrong_length_decision_update_is_rejected(monkeypatch):
    calls = _spy_on_safety_steps(monkeypatch)
    bm = MetaMoPseudoBimonad(
        _IdentityAppraisal(), _FixedDeltaDecision(np.zeros(NUM_GOALS + 1))
    )

    with pytest.raises(ValueError, match="Delta G vector must have length"):
        bm._compute_transition(_state(), _stimulus(), _candidates())

    assert calls == []