import numpy as np
import pytest

from risk_monitoring import SSMParameters, braking_start, braking_state, joint_stops, pair_cost, reaction_bound

PARAMS = SSMParameters(v_h=1.6, T_r=0.2, C=0.05, Z_d=0.02, Z_r=0.01, arm_joints=["a"], max_acceleration=[0.0],
                       max_velocity=[0.0], max_deceleration=[0.0], braking_steps=10)


def test_braking_start_accelerates_in_the_direction_of_motion() -> None:
    q, v = braking_start(np.array([0.0, 0.0]), np.array([-1.0, 0.0]), np.array([1.0, 2.0]), np.zeros(2), 0.2)
    # -1 - 1 * 0.2; at rest: positive. Positions: v T_r + a T_r^2 / 2
    np.testing.assert_allclose(v, [-1.2, 0.4])
    np.testing.assert_allclose(q, [-0.22, 0.04])


def test_braking_start_caps_the_speed() -> None:
    _, v = braking_start(np.zeros(2), np.array([2.0, -2.0]), np.array([10.0, 10.0]), np.array([2.175, 2.175]), 0.1)
    np.testing.assert_allclose(v, [2.175, -2.175])


def test_stops_at_maximum_deceleration() -> None:
    time, angle = joint_stops(np.array([1.5, -2.4, 1.0]), np.array([10.0, 6.0, 0.0]))
    np.testing.assert_allclose(time, [0.15, 0.4, 0.0])
    # v^2 / (2 d); a joint without a deceleration does not count
    np.testing.assert_allclose(angle, [0.1125, 0.48, 0.0])


def test_braking_path() -> None:
    v0          = np.array([1.5, -2.4])
    time, angle = joint_stops(v0, np.array([10.0, 6.0]))
    q, v = braking_state(np.zeros(2), v0, time, angle, np.array([0.0, 0.15, 1.0]))
    np.testing.assert_allclose(v[0], v0)
    np.testing.assert_allclose(q[1], [0.1125, -2.4 * 0.15 + 0.5 * 6.0 * 0.15 ** 2])
    np.testing.assert_allclose(v[1], [0.0, -2.4 + 6.0 * 0.15], atol=1e-12)
    np.testing.assert_allclose(q[2], [0.1125, -0.48])
    np.testing.assert_allclose(v[2], 0.0)


def test_reaction_bound() -> None:
    # One joint moves the point at 0.5 m per rad: |J q_dot| T_r + T_r^2 / 2 a |J|
    jacobian = np.array([[[0.5], [0.0], [0.0]]])
    np.testing.assert_allclose(reaction_bound(jacobian, np.array([[2.0]]), np.array([10.0]), 0.2),
                               [1.0 * 0.2 + 0.5 * 10.0 * 0.04 * 0.5])


def cost(q_dot, acceleration=0.0):
    """
    A vertical human segment at x = 2 beside a vertical robot segment at x = 0 with radius 0.1; one joint moves the
    whole robot segment along x at 1 m per rad. T_s = 0.3 s, S_s = 0.1 m.
    """
    jacobian = np.array([[[[1.0], [0.0], [0.0]]]])
    return pair_cost(np.array([[2.0, 0, 0.2]]), np.array([[2.0, 0, 0.8]]), np.array([0.0]),
                     np.array([[[0.0, 0, 0]]]), np.array([[[0.0, 0, 1]]]), jacobian, jacobian, np.array([0.1]),
                     np.array([[q_dot]]), np.array([acceleration]), np.array([0.3]), np.array([[0.1]]),
                     np.array([[9.9]]), PARAMS)


def test_standing_robot() -> None:
    z, d = cost(0.0)
    assert z.shape == (1, 1, 1)
    assert d[0, 0, 0] == pytest.approx(1.9)
    # S_p = 1.6 (0.2 + 0.3) + 0.1 + 0.05 + 0.02 + 0.01 = 0.98
    assert z[0, 0, 0] == pytest.approx(0.98 - 1.9)


def test_without_acceleration_the_integral_is_the_linear_form() -> None:
    # L.5: S_r = v_r T_r towards the person
    assert cost(1.0)[0][0, 0, 0] == pytest.approx(0.98 + 0.2 - 1.9)
    # Moving away does not shrink the zone
    assert cost(-1.0)[0][0, 0, 0] == pytest.approx(0.98 - 1.9)


def test_maximum_acceleration_towards_the_person() -> None:
    # S_r = v_r T_r + T_r^2 / 2 a |J^T u| = 0.2 + 0.2
    assert cost(1.0, acceleration=10.0)[0][0, 0, 0] == pytest.approx(0.98 + 0.4 - 1.9)
    # Moving away at 1 m/s, the acceleration term 0.2 does not make up for -0.2
    assert cost(-1.0, acceleration=10.0)[0][0, 0, 0] == pytest.approx(0.98 - 1.9)


def test_touching_segments_use_the_worst_direction() -> None:
    jacobian = np.zeros((1, 1, 3, 1))
    z, d = pair_cost(np.array([[0.0, 0, 0.5]]), np.array([[0.0, 0, 0.5]]), np.array([0.0]),
                     np.array([[[0.0, 0, 0]]]), np.array([[[0.0, 0, 1]]]), jacobian, jacobian, np.array([0.1]),
                     np.zeros((1, 1)), np.zeros(1), np.zeros(1), np.zeros((1, 1)), np.array([[0.7]]), PARAMS)
    assert d[0, 0, 0] == pytest.approx(-0.1)
    # S_p = 1.6 * 0.2 + 0.7 + 0.08, d = -0.1
    assert z[0, 0, 0] == pytest.approx(1.6 * 0.2 + 0.7 + 0.08 + 0.1)
