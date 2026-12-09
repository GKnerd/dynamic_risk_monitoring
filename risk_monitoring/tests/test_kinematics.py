import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from risk_monitoring import RobotModel

PLANAR_ARM = """
<robot name="planar_arm">
  <link name="base"/><link name="upper"/><link name="lower"/><link name="tool"/>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="upper"/><axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper"/><child link="lower"/><origin xyz="0.5 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
  <joint name="tool_fixed" type="fixed"><parent link="lower"/><child link="tool"/><origin xyz="0.3 0 0"/></joint>
</robot>
"""


def tool(q1: float, q2: float) -> np.ndarray:
    return np.array([0.5 * np.cos(q1) + 0.3 * np.cos(q1 + q2), 0.5 * np.sin(q1) + 0.3 * np.sin(q1 + q2), 0.0])


def test_positions_and_velocities_in_the_base_frame() -> None:
    robot = RobotModel(PLANAR_ARM, np.eye(4), ["lower", "tool"])
    assert robot.joint_names == ["shoulder", "elbow"]

    q, q_dot = np.array([[0.3, -0.8], [1.2, 0.4]]), np.array([[0.5, -1.0], [0.0, 2.0]])
    positions, velocities = robot.frame_motion(q, q_dot)
    assert positions.shape == velocities.shape == (2, 2, 3)
    for k, (q1, q2) in enumerate(q):
        np.testing.assert_allclose(positions[k, 1], tool(q1, q2), atol=1e-12)
        np.testing.assert_allclose(positions[k, 0], [0.5 * np.cos(q1), 0.5 * np.sin(q1), 0.0], atol=1e-12)
        # J(q) q_dot against a finite difference of the position
        h = 1e-6
        expected = (tool(*(q[k] + h * q_dot[k])) - tool(*(q[k] - h * q_dot[k]))) / (2 * h)
        np.testing.assert_allclose(velocities[k, 1], expected, atol=1e-6)


def test_base_pose_moves_positions_and_turns_velocities() -> None:
    base = np.eye(4)
    base[:3, :3] = Rotation.from_euler("z", 0.7).as_matrix()
    base[:3, 3] = [1.0, -2.0, 0.5]
    positions, velocities = RobotModel(PLANAR_ARM, base, ["tool"]).frame_motion(np.array([[0.3, -0.8]]),
                                                                                np.array([[0.5, -1.0]]))
    local_p, local_v = RobotModel(PLANAR_ARM, np.eye(4), ["tool"]).frame_motion(np.array([[0.3, -0.8]]),
                                                                               np.array([[0.5, -1.0]]))
    np.testing.assert_allclose(positions[0, 0], base[:3, :3] @ local_p[0, 0] + base[:3, 3], atol=1e-12)
    np.testing.assert_allclose(velocities[0, 0], base[:3, :3] @ local_v[0, 0], atol=1e-12)


def test_unknown_frame_fails() -> None:
    with pytest.raises(ValueError, match="'hand'"):
        RobotModel(PLANAR_ARM, np.eye(4), ["tool", "hand"])
