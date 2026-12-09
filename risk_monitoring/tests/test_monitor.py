import numpy as np
import pytest

from risk_monitoring import Capsules, CycleInput, JointState, Plan, RiskMonitor, SSMParameters, sample_plan
from test_kinematics import PLANAR_ARM

PARAMS = SSMParameters(T_r=0.2, T_s=0.3, B=0.15, C=0.05, v_h=1.6)
TIMES  = 100.0 + np.arange(4) / 15


def plan(shoulder: float, start: float = 100.0) -> Plan:
    """Holds the shoulder at one angle; the elbow comes from the joint state."""
    return Plan(joint_names=["shoulder"], start=start, time_from_start=np.zeros(1),
                positions=np.array([[shoulder]]), velocities=np.zeros((1, 1)))


def make_monitor(**kwargs) -> RiskMonitor:
    # Robot: one segment from the shoulder to the tool, 0.8 m long, radius 0.1. Person: one vertical segment.
    return RiskMonitor(PLANAR_ARM, np.eye(4), Capsules.from_config([["upper", "tool", 0.1]]),
                       Capsules.from_config([["foot", "head", 0.0]]), PARAMS, alpha=0.1, **kwargs)


def person(m: int, x: float = 0.4, y: float = 2.0) -> np.ndarray:
    """m identical futures of a person standing at (x, y): body points foot and head, (m, K, 2, 3)."""
    return np.tile([[x, y, -0.5], [x, y, 0.5]], (m, len(TIMES), 1, 1))


def test_sample_plan_interpolates_and_holds() -> None:
    p = Plan(joint_names=["a"], start=10.0, time_from_start=np.array([0.0, 1.0]),
             positions=np.array([[0.0], [1.0]]), velocities=np.array([[0.0], [0.0]]))
    q, q_dot = sample_plan(p, np.array([9.5, 10.0, 10.5, 11.0, 12.0]))
    np.testing.assert_allclose(q[:, 0], [0.0, 0.0, 0.5, 1.0, 1.0])
    # Hermite with zero end velocities: 1.5 rad/s in the middle, nothing outside the plan
    np.testing.assert_allclose(q_dot[:, 0], [0.0, 0.0, 1.5, 0.0, 0.0])

    q, q_dot = sample_plan(plan(0.7), TIMES)
    np.testing.assert_allclose(q, 0.7)
    np.testing.assert_allclose(q_dot, 0.0)


def test_step_with_identical_futures() -> None:
    monitor = make_monitor(batch=2)
    assert monitor.body_points == ["foot", "head"] and monitor.joint_names == ["shoulder", "elbow"]

    cycle = CycleInput(t=100.0, sample_times=TIMES, human_samples=person(5),
                       joint_state=JointState(["elbow", "fer_finger_joint1"], np.array([0.0, 0.04])),
                       plans=[plan(0.0), plan(np.pi / 2)])
    result = monitor.step(cycle)

    assert result.losses.shape == (2, 5) and result.cvar.shape == (2,)
    # S_p = 1.6 * 0.5 + 0.15 + 0.05 = 1.0 for a standing robot.
    # Arm along x: closest point (0.4, 0, 0), d = 2 - 0.1. Arm along y: closest point the tool (0, 0.8, 0).
    expected = [1.0 - 1.9, 1.0 - (np.hypot(0.4, 1.2) - 0.1)]
    np.testing.assert_allclose(result.losses, np.repeat(np.array(expected)[:, None], 5, axis=1), atol=1e-5)
    np.testing.assert_allclose(result.cvar, expected, atol=1e-5)
    np.testing.assert_array_equal(result.passed, [True, True])


def test_moving_plan_gives_robot_velocity() -> None:
    monitor = make_monitor()
    moving = Plan(joint_names=["shoulder", "elbow"], start=100.0, time_from_start=np.array([0.0, 1.0]),
                  positions=np.array([[0.0, 0.0], [1.0, 0.0]]), velocities=np.array([[1.0, 0.0], [1.0, 0.0]]))
    motion = monitor.motion(moving, JointState([], np.zeros(0)), TIMES[:1])
    # At q = 0 the shoulder turns at 1 rad/s: the tool, 0.8 m out, moves at 0.8 m/s in y
    np.testing.assert_allclose(motion.v_ends[0, 0], [0.0, 0.8, 0.0], atol=1e-9)
    np.testing.assert_allclose(motion.ends[0, 0], [0.8, 0.0, 0.0], atol=1e-12)


def test_joint_neither_planned_nor_measured_fails() -> None:
    cycle = CycleInput(t=100.0, sample_times=TIMES, human_samples=person(2), joint_state=JointState([], np.zeros(0)),
                       plans=[plan(0.0)])
    with pytest.raises(ValueError, match="elbow"):
        make_monitor().step(cycle)


def test_unknown_plan_joint_fails() -> None:
    bad = Plan(joint_names=["wrist"], start=100.0, time_from_start=np.zeros(1), positions=np.zeros((1, 1)),
               velocities=np.zeros((1, 1)))
    with pytest.raises(ValueError, match="wrist"):
        make_monitor().motion(bad, JointState(["elbow"], np.zeros(1)), TIMES)
