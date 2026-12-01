import numpy as np
import pytest

from risk_monitoring import NoisyTruth


def future(c: int = 2, k: int = 5, j: int = 2) -> np.ndarray:
    """Recorded positions (C, K, J, 3), all different."""
    return np.arange(c * k * j * 3, dtype=float).reshape(c, k, j, 3) / 10


def test_sample_shape() -> None:
    samples = NoisyTruth(np.array([0.1, 0.2])).sample(future(), 7, np.random.default_rng(0))
    assert samples.shape == (2, 7, 5, 2, 3)


def test_zero_sigma_returns_the_future() -> None:
    samples = NoisyTruth(np.zeros(2)).sample(future(), 4, np.random.default_rng(0))
    for m in range(4):
        np.testing.assert_array_equal(samples[:, m], future())


def test_lead_zero_is_the_recorded_position() -> None:
    samples = NoisyTruth(np.array([0.1, 0.2])).sample(future(), 50, np.random.default_rng(0))
    for m in range(50):
        np.testing.assert_array_equal(samples[:, m, 0], future()[:, 0])


def test_spread_at_the_window_end_matches_sigma() -> None:
    sigma = np.array([0.05, 0.3])
    samples = NoisyTruth(sigma).sample(future(), 20000, np.random.default_rng(0))
    offset = samples[:, :, -1] - future()[:, None, -1]           # (C, M, J, 3)

    spread = offset.transpose(2, 0, 1, 3).reshape(2, -1).std(axis=1)
    np.testing.assert_allclose(spread, sigma, rtol=0.05)
    assert np.all(np.abs(offset.mean(axis=(0, 1, 3))) < 0.05 * sigma)


def test_from_config() -> None:
    predictor = NoisyTruth.from_config({"head": 0.1, "hand": 0.3}, ["hand", "head"])
    np.testing.assert_allclose(predictor.sigma, [0.3, 0.1])


def test_from_config_without_sigma_fails() -> None:
    with pytest.raises(ValueError, match="no value for .*hand"):
        NoisyTruth.from_config({"head": 0.1}, ["head", "hand"])
