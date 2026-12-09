import numpy as np
import pytest

from risk_monitoring import SSMParameters, pair_cost, separation_distance

PARAMS = SSMParameters(T_r=0.2, T_s=0.3, B=0.15, C=0.05, v_h=1.6)


def test_separation_distance() -> None:
    # 1.6 * 0.5 + 0.5 * 0.2 + 0.15 + 0.05 = 1.1
    assert separation_distance(np.array(0.5), PARAMS) == pytest.approx(1.1)
    # Moving away lowers S_p
    assert separation_distance(np.array(-0.5), PARAMS) == pytest.approx(0.9)


def cost(robot_velocity):
    """A vertical human segment at x = 2 beside a vertical robot segment at x = 0 with radius 0.1."""
    human_starts, human_ends = np.array([[2.0, 0, 0.2]]), np.array([[2.0, 0, 0.8]])
    robot_starts, robot_ends = np.array([[0.0, 0, 0]]), np.array([[0.0, 0, 1]])
    v = np.array([robot_velocity], float)
    return pair_cost(human_starts, human_ends, np.array([0.0]), robot_starts, robot_ends, v, v, np.array([0.1]),
                     PARAMS)


def test_standing_robot() -> None:
    z, d, v_r = cost([0.0, 0.0, 0.0])
    assert z.shape == (1, 1)
    assert d[0, 0] == pytest.approx(1.9)
    assert v_r[0, 0] == pytest.approx(0.0)
    # S_p = 1.6 * 0.5 + 0.15 + 0.05 = 1.0
    assert z[0, 0] == pytest.approx(-0.9)


def test_robot_moving_towards_the_person_raises_the_cost() -> None:
    z, d, v_r = cost([1.0, 0.0, 0.0])
    assert v_r[0, 0] == pytest.approx(1.0)
    assert z[0, 0] == pytest.approx(1.0 + 0.2 - 1.9)
    # Motion along the segment does not count
    assert cost([0.0, 0.0, 1.0])[2][0, 0] == pytest.approx(0.0)


def test_human_radius_counts() -> None:
    z, d, _ = pair_cost(np.array([[2.0, 0, 0.5]]), np.array([[2.0, 0, 0.5]]), np.array([0.3]),
                        np.array([[0.0, 0, 0]]), np.array([[0.0, 0, 1]]), np.zeros((1, 3)), np.zeros((1, 3)),
                        np.array([0.1]), PARAMS)
    assert d[0, 0] == pytest.approx(1.6)
