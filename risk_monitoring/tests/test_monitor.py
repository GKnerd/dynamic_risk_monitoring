import numpy as np
import pytest

from risk_monitoring import Capsules, NoisyTruth, Recording, SSMParameters, run_monitor

PARAMS   = SSMParameters(T_r=0.2, T_s=0.3, B=0.15, C=0.05, v_h=1.6)
CAPSULES = Capsules(["a"], ["b"], np.array([0.1]))
WINDOW   = 0.2      # 3 steps at 15 Hz: K = 4 samples per window
ALPHA    = 0.1


def recording(human: np.ndarray, link_x: np.ndarray = None, gap: np.ndarray = None) -> Recording:
    """Body points (T, J, 3) and one vertical link from (link_x, 0, 0) to (link_x, 0, 1), at 15 Hz."""
    n      = len(human)
    t      = np.arange(n) / 15
    link_x = np.zeros(n) if link_x is None else link_x
    start  = np.stack([link_x, np.zeros(n), np.zeros(n)], axis=1)
    end    = start + [0.0, 0.0, 1.0]
    return Recording(time=t, human_names=[f"p{j}" for j in range(human.shape[1])], human=human,
                     robot_frames=["a", "b"], robot=np.stack([start, end], axis=1),
                     gap=np.zeros(n, bool) if gap is None else gap)


def standing(*x: float, n: int = 10) -> np.ndarray:
    """Body points standing at (x, 0, 0.5), beside the middle of the link, as (n, J, 3)."""
    return np.tile([[xj, 0.0, 0.5] for xj in x], (n, 1, 1))


def monitor(rec: Recording, sigma: float, n_samples: int = 200, **kwargs):
    predictor = NoisyTruth(np.full(len(rec.human_names), sigma))
    return run_monitor(rec, CAPSULES, PARAMS, predictor, WINDOW, n_samples, ALPHA, **kwargs)


def test_without_noise_every_sample_is_the_recorded_future() -> None:
    # Link moves at 0.05 m per step = 0.75 m/s towards the body point at x = 2
    rec = recording(standing(2.0), link_x=0.05 * np.arange(10))
    result = monitor(rec, sigma=0.0)

    # S_p = 1.6 * 0.5 + 0.75 * 0.2 + 0.15 + 0.05 = 1.15, d = 1.9 - 0.05 i, so Z = -0.75 + 0.05 i,
    # worst at the window end i = t + 3
    t = np.arange(7)
    np.testing.assert_allclose(result.true_loss, -0.6 + 0.05 * t, atol=1e-6)
    np.testing.assert_allclose(result.d_now, 1.9 - 0.05 * t, atol=1e-6)
    np.testing.assert_allclose(result.losses, np.repeat(result.true_loss[:, None], 200, axis=1))
    np.testing.assert_allclose(result.var, result.true_loss)
    np.testing.assert_allclose(result.cvar, result.true_loss)


def test_cycles() -> None:
    rec = recording(standing(1.0))
    result = monitor(rec, sigma=0.0)
    # T - K + 1 = 10 - 4 + 1
    np.testing.assert_array_equal(result.cycles, np.arange(7))
    np.testing.assert_allclose(result.time, np.arange(7) / 15)
    assert result.losses.shape == (7, 200)
    assert result.cvar.shape == result.var.shape == result.true_loss.shape == result.gap.shape == (7,)
    assert result.alpha == ALPHA and result.window_s == WINDOW

    some = monitor(rec, sigma=0.0, cycles=np.array([0, 5]))
    np.testing.assert_array_equal(some.cycles, [0, 5])
    np.testing.assert_allclose(some.time, [0.0, 5 / 15])
    assert some.losses.shape == (2, 200)
    np.testing.assert_allclose(some.true_loss, result.true_loss[[0, 5]])


@pytest.mark.parametrize("x, z", [
    (3.0, -1.9),    # d = 2.9, S_p = 1.0
    (0.5, 0.6),     # d = 0.4, S_p = 1.0
])
def test_far_body_point_passes_and_close_one_fails(x, z) -> None:
    result = monitor(recording(standing(x)), sigma=0.1)

    np.testing.assert_allclose(result.true_loss, z)
    np.testing.assert_allclose(result.d_now, x - 0.1)
    assert np.all(np.sign(result.cvar) == np.sign(z))


def test_noise_does_not_lower_the_risk_below_the_recorded_future() -> None:
    # Standing still, Z is the same at every lead; lead 0 is noise free, so no sample can lose less
    result = monitor(recording(standing(1.2)), sigma=0.2)

    np.testing.assert_allclose(result.true_loss, -0.1, atol=1e-6)
    assert np.all(result.losses >= result.true_loss[:, None] - 1e-12)
    assert np.all(result.cvar > result.true_loss)


def test_gap_marks_windows_that_contain_it() -> None:
    gap = np.zeros(10, bool)
    gap[5] = True
    result = monitor(recording(standing(1.0), gap=gap), sigma=0.0)
    # Windows [t, t + 3] contain sample 5 for t = 2 .. 5
    np.testing.assert_array_equal(result.gap, [False, False, True, True, True, True, False])


def test_same_seed_same_result() -> None:
    rec = recording(standing(0.8, 1.5))
    first, again, other = (monitor(rec, sigma=0.1, seed=seed) for seed in (3, 3, 4))

    np.testing.assert_array_equal(first.losses, again.losses)
    np.testing.assert_array_equal(first.cvar, again.cvar)
    assert not np.array_equal(first.losses, other.losses)
