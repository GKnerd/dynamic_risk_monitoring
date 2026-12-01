import numpy as np
import pytest

from risk_monitoring import Capsules, Recording, SSMParameters, cost, separation_distance

PARAMS = SSMParameters(T_r=0.2, T_s=0.3, B=0.15, C=0.05, v_h=1.6)


def test_separation_distance() -> None:
    # 1.6 * 0.5 + 0.5 * 0.2 + 0.15 + 0.05 = 1.1
    assert separation_distance(np.array(0.5), PARAMS) == pytest.approx(1.1)
    # Moving away lowers S_p
    assert separation_distance(np.array(-0.5), PARAMS) == pytest.approx(0.9)


def recording(human: np.ndarray, link_x: np.ndarray, dt: float = 0.1) -> Recording:
    """One body point and one vertical link from (link_x, 0, 0) to (link_x, 0, 1)."""
    t     = np.arange(len(human)) * dt
    start = np.stack([link_x, np.zeros_like(t), np.zeros_like(t)], axis=1)
    end   = start + [0.0, 0.0, 1.0]
    return Recording(time=t, human_names=["hand"], human=human[:, None, :], robot_frames=["a", "b"],
                     robot=np.stack([start, end], axis=1), gap=np.zeros(len(t), bool))


def test_cost_with_standing_robot() -> None:
    human = np.array([[2.0, 0.0, 0.5], [1.0, 0.0, 0.5], [0.5, 0.0, 0.5]])
    result = cost(recording(human, link_x=np.zeros(3)), Capsules(["a"], ["b"], np.array([0.1])), PARAMS)

    np.testing.assert_allclose(result.d[:, 0, 0], [1.9, 0.9, 0.4])
    np.testing.assert_allclose(result.v_r[:, 0, 0], 0.0)
    # S_p = 1.6 * 0.5 + 0.15 + 0.05 = 1.0 without robot motion
    np.testing.assert_allclose(result.z[:, 0, 0], [-0.9, 0.1, 0.6])


def test_robot_moving_towards_the_person_raises_the_cost() -> None:
    human = np.array([[2.0, 0.0, 0.5]] * 3)
    link_x = np.array([0.0, 0.1, 0.2])                   # 1 m/s towards the person
    result = cost(recording(human, link_x), Capsules(["a"], ["b"], np.array([0.1])), PARAMS)

    np.testing.assert_allclose(result.v_r[:, 0, 0], 1.0)
    np.testing.assert_allclose(result.z[:, 0, 0], 1.0 + 0.2 - result.d[:, 0, 0])


def test_unknown_robot_frame_fails() -> None:
    rec = recording(np.zeros((2, 3)), link_x=np.zeros(2))
    with pytest.raises(ValueError, match="Unknown robot frames"):
        cost(rec, Capsules(["a"], ["missing"], np.array([0.1])), PARAMS)
