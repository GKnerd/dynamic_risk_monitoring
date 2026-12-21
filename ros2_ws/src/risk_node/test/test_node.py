import numpy as np
import pytest
from builtin_interfaces.msg import Duration
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from interact_feed.prediction import BODY_POINTS, STEPS, spread
from mock_feed.plans import START_TOLERANCE
from risk_monitoring import JointState, Plan
from risk_node.node import body_point_order, current_plan, sample_futures, starts_here, to_plan

ARM = [f"fer_joint{i}" for i in range(1, 8)]


def arm_state(q) -> JointState:
    return JointState(names=ARM, positions=np.asarray(q, dtype=float))


def plan_from(q0, duration: float = 2.0, start: float = 10.0) -> Plan:
    q0 = np.asarray(q0, dtype=float)
    return Plan(joint_names=ARM, start=start, time_from_start=np.array([0.0, duration]),
                positions=np.stack([q0, q0 + 0.5]), velocities=np.zeros((2, len(ARM))))


def test_body_point_order_maps_by_name() -> None:
    order = body_point_order(["pelvis", "head", "right_hand"])
    assert [BODY_POINTS[i] for i in order] == ["pelvis", "head", "right_hand"]


def test_body_point_order_fails_on_an_unknown_point() -> None:
    with pytest.raises(ValueError, match="left_foot"):
        body_point_order(["head", "left_foot"])


def test_sample_futures_shape_and_statistics() -> None:
    rng   = np.random.default_rng(0)
    mean  = rng.normal(size=(STEPS, len(BODY_POINTS), 3)).astype(np.float32)
    sigma = spread(np.linspace(0.1, 0.3, len(BODY_POINTS))).astype(np.float32)
    samples = sample_futures(mean, sigma, 20000, rng)

    assert samples.shape == (20000, STEPS, len(BODY_POINTS), 3)
    assert samples.dtype == np.float32
    np.testing.assert_allclose(samples.mean(axis=0), mean, atol=0.01)
    np.testing.assert_allclose(samples.std(axis=0), np.repeat(sigma[..., None], 3, axis=-1), rtol=0.03)
    # One offset per future and point, scaled by the spread of each step
    offsets = (samples - mean) / sigma[..., None]
    np.testing.assert_allclose(offsets, np.repeat(offsets[:, :1], STEPS, axis=1), atol=1e-4)


def test_to_plan_reads_the_trajectory() -> None:
    trajectory = JointTrajectory(joint_names=ARM, points=[
        JointTrajectoryPoint(positions=[0.0] * 7, velocities=[0.0] * 7, time_from_start=Duration(sec=0)),
        JointTrajectoryPoint(positions=[0.1] * 7, velocities=[0.2] * 7,
                             time_from_start=Duration(sec=1, nanosec=500_000_000))])
    plan = to_plan(trajectory, 12.0)

    assert plan.joint_names == ARM and plan.start == 12.0
    np.testing.assert_allclose(plan.time_from_start, [0.0, 1.5])
    np.testing.assert_allclose(plan.positions[1], [0.1] * 7)
    np.testing.assert_allclose(plan.velocities[1], [0.2] * 7)


def test_a_plan_runs_when_it_starts_at_the_measured_pose() -> None:
    q = np.linspace(-1.0, 1.0, 7)
    assert starts_here(plan_from(q + 0.5 * START_TOLERANCE), arm_state(q))
    assert not starts_here(plan_from(q + 2.0 * START_TOLERANCE), arm_state(q))


def test_a_plan_with_joints_outside_the_joint_state_does_not_run() -> None:
    q    = np.zeros(7)
    plan = Plan(joint_names=["fer_finger_joint1"], start=0.0, time_from_start=np.zeros(1),
                positions=np.zeros((1, 1)), velocities=np.zeros((1, 1)))
    assert not starts_here(plan, arm_state(q))


def test_current_plan_until_its_end_then_a_hold() -> None:
    q, plan = np.linspace(-1.0, 1.0, 7), plan_from(np.zeros(7), duration=2.0, start=10.0)
    assert current_plan(plan, arm_state(q), 11.0) is plan
    assert current_plan(plan, arm_state(q), 12.0) is plan

    hold = current_plan(plan, arm_state(q), 12.1)
    assert hold.joint_names == ARM and hold.start == 12.1
    np.testing.assert_array_equal(hold.time_from_start, [0.0])
    np.testing.assert_array_equal(hold.positions, q[None])
    np.testing.assert_array_equal(hold.velocities, np.zeros((1, 7)))
    assert current_plan(None, arm_state(q), 0.0).positions.shape == (1, 7)
