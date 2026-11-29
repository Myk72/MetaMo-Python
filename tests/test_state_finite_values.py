import numpy as np
import pytest

from core.config import NUM_GOALS, NUM_MODULATORS
from core.state import Action, MotivationalState, validate_goal_update


def test_valid_state_and_action_succeed():
    g = np.linspace(0.1, 0.9, NUM_GOALS)
    m = np.zeros(NUM_MODULATORS)
    state = MotivationalState(G=g, M=m)

    copied = state.copy()
    assert np.allclose(copied.G, state.G)
    assert np.allclose(copied.M, state.M)

    updated = validate_goal_update(np.zeros(NUM_GOALS))
    assert np.allclose(updated, np.zeros(NUM_GOALS))

    action = Action(
        id="act_1",
        goal_correlations=np.zeros(NUM_GOALS),
        risk_estimate=0.1,
        delta_g=np.zeros(NUM_GOALS),
    )
    assert action.id == "act_1"


def test_length_errors_are_unchanged():
    with pytest.raises(ValueError, match="Goal vector must have length"):
        MotivationalState(G=np.zeros(NUM_GOALS + 1), M=np.zeros(NUM_MODULATORS))
    with pytest.raises(ValueError, match="Modulator vector must have length"):
        MotivationalState(G=np.zeros(NUM_GOALS), M=np.zeros(NUM_MODULATORS + 1))
    with pytest.raises(ValueError, match="Correlations vector must have length"):
        Action("a", np.zeros(NUM_GOALS + 1), 0.0, np.zeros(NUM_GOALS))
    with pytest.raises(ValueError, match="Delta G vector must have length"):
        Action("a", np.zeros(NUM_GOALS), 0.0, np.zeros(NUM_GOALS + 1))


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_goal_vector(bad_val):
    g = np.zeros(NUM_GOALS)
    g[0] = bad_val
    m = np.zeros(NUM_MODULATORS)

    with pytest.raises(ValueError, match="Goal vector"):
        MotivationalState(G=g, M=m)


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_modulator_vector(bad_val):
    g = np.zeros(NUM_GOALS)
    m = np.zeros(NUM_MODULATORS)
    m[-1] = bad_val

    with pytest.raises(ValueError, match="Modulator vector"):
        MotivationalState(G=g, M=m)


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_action_values(bad_val):
    corr = np.zeros(NUM_GOALS)
    corr[0] = bad_val
    with pytest.raises(ValueError, match="goal_correlations"):
        Action(
            id="bad_corr",
            goal_correlations=corr,
            risk_estimate=0.0,
            delta_g=np.zeros(NUM_GOALS),
        )

    delta = np.zeros(NUM_GOALS)
    delta[0] = bad_val
    with pytest.raises(ValueError, match="delta_g"):
        Action(
            id="bad_delta",
            goal_correlations=np.zeros(NUM_GOALS),
            risk_estimate=0.0,
            delta_g=delta,
        )

    with pytest.raises(ValueError, match="risk_estimate"):
        Action(
            id="bad_risk",
            goal_correlations=np.zeros(NUM_GOALS),
            risk_estimate=bad_val,
            delta_g=np.zeros(NUM_GOALS),
        )


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_validate_goal_update_rejects_non_finite(bad_val):
    delta = np.zeros(NUM_GOALS)
    delta[0] = bad_val
    with pytest.raises(ValueError, match="delta_g"):
        validate_goal_update(delta)


def test_validate_goal_update_rejects_wrong_length():
    with pytest.raises(ValueError, match="Delta G vector must have length"):
        validate_goal_update(np.zeros(NUM_GOALS + 1))