import numpy as np
import pytest

from risk_monitoring import cvar, value_at_risk


def shuffled(losses: np.ndarray) -> np.ndarray:
    return np.random.default_rng(1).permutation(losses)


def test_var_and_cvar_of_one_to_hundred() -> None:
    losses = shuffled(np.arange(1.0, 101.0))
    var, risk = cvar(losses, 0.1)

    assert value_at_risk(losses, 0.1) == 90.0
    assert var == 90.0
    assert risk == pytest.approx(np.mean([91, 92, 93, 94, 95, 96, 97, 98, 99, 100]))
    assert risk == pytest.approx(95.5)


def test_alpha_one_gives_the_mean() -> None:
    losses = shuffled(np.array([-2.0, 0.5, 1.0, 4.0, 7.5]))
    _, risk = cvar(losses, 1.0)
    assert risk == pytest.approx(11.0 / 5)


def test_constant_losses() -> None:
    var, risk = cvar(np.full(50, -0.3), 0.1)
    assert var == pytest.approx(-0.3)
    assert risk == pytest.approx(-0.3)


def test_leading_batch_axis() -> None:
    losses = np.stack([shuffled(np.arange(1.0, 101.0)), shuffled(np.arange(101.0, 201.0)), np.full(100, 2.0)])
    var, risk = cvar(losses, 0.1)

    assert var.shape == risk.shape == (3,)
    np.testing.assert_allclose(var, [90.0, 190.0, 2.0])
    np.testing.assert_allclose(risk, [95.5, 195.5, 2.0])
