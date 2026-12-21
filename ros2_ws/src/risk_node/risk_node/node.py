import json
import time
from pathlib import Path
from typing import List

import numpy as np
import rclpy
from moveit_msgs.msg import DisplayTrajectory
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState as JointStateMessage
from std_msgs.msg import Float32, Float32MultiArray, String
from trajectory_msgs.msg import JointTrajectory

from interact_feed.prediction import BODY_POINTS, STEPS, from_message
from mock_feed.plans import START_TOLERANCE
from risk_monitoring import Capsules, CycleInput, JointState, Plan, RiskMonitor, RobotCapsules, SSMParameters

TIMING_REPORT_PERIOD = 5.0      # [s] of wall time between compute time reports

# Step k = 1 .. 15 of a prediction lies k / 15 s after its arrival
LEAD = np.arange(1, STEPS + 1) / STEPS


def body_point_order(body_points: List[str]) -> List[int]:
    """Indices into BODY_POINTS of `body_points`, so that the prediction comes in the order the monitor expects."""
    missing = sorted(set(body_points) - set(BODY_POINTS))
    if missing:
        raise ValueError(f"The prediction has no body points {missing}.")
    return [BODY_POINTS.index(name) for name in body_points]


def sample_futures(mean, sigma, n_samples: int, rng) -> np.ndarray:
    """
    M sampled futures (M, K, J, 3) of the Gaussian prediction with the mean (K, J, 3) and the spread (K, J) per axis.
    As in mock_feed's NoisyTruth, each future draws one offset per body point, scaled by the spread of each step.
    """
    offset = rng.standard_normal((n_samples, 1, mean.shape[1], 3), dtype=np.float32)
    return mean + offset * np.asarray(sigma, dtype=np.float32)[..., None]


def to_plan(trajectory: JointTrajectory, start: float) -> Plan:
    """The plan of a trajectory that starts at `start` [s]."""
    return Plan(joint_names     = list(trajectory.joint_names),
                start           = start,
                time_from_start = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9
                                            for p in trajectory.points]),
                positions       = np.array([p.positions for p in trajectory.points]),
                velocities      = np.array([p.velocities for p in trajectory.points]))


def starts_here(plan: Plan, joint_state: JointState) -> bool:
    """
    True when the first point of the plan lies within START_TOLERANCE of the measured pose, the rule of
    mock_feed.executed_plans. False when the joint state lacks a joint of the plan.
    """
    if not set(plan.joint_names) <= set(joint_state.names):
        return False
    measured = np.array([joint_state.positions[joint_state.names.index(name)] for name in plan.joint_names])
    return bool(np.abs(plan.positions[0] - measured).max() <= START_TOLERANCE)


def current_plan(plan: Plan, joint_state: JointState, t: float) -> Plan:
    """`plan` until its last point at `t`; without one, a plan that holds the measured pose."""
    if plan is not None and t <= plan.start + plan.time_from_start[-1]:
        return plan
    return Plan(joint_names=joint_state.names, start=t, time_from_start=np.zeros(1),
                positions=joint_state.positions[None], velocities=np.zeros((1, len(joint_state.positions))))


class RiskNode(Node):
    """
    Per prediction: the VaR and CVaR of the loss over sampled human futures for the plan the robot executes, from
    RiskMonitor with the settings of the `config` file.

    Topics:
        in:  /interact_feed/prediction      660 floats, (step 15, point 11, value 4), value = x, y, z, sigma in `base`
        in:  /fer/joint_states              the measured arm pose
        in:  /display_planned_path          MoveIt plans; one whose first point is the measured pose is executed
        in:  /robot_description             URDF; the monitor is built when it arrives
        out: /risk/cvar, /risk/var          CVaR and VaR of the loss [m]; > 0 means the risk is too high
    """

    def __init__(self) -> None:
        super().__init__("risk_node")
        self.config  = self.declare_parameter("config", Parameter.Type.STRING).value
        self.samples = self.declare_parameter("samples", 1000).value
        self.device  = self.declare_parameter("device", "gpu").value

        self.rng          = np.random.default_rng()
        self.monitor      = None
        self.order        = None
        self.joint_state  = None
        self.plan         = None
        self.cycle_times  = []
        self.timing_since = time.monotonic()

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "/robot_description", self._on_description, latched)
        # The executor serves subscriptions in this order. Plans before joint states: a plan that arrived during a
        # cycle is checked against the pose from before the cycle, not one that may already follow the plan.
        self.create_subscription(DisplayTrajectory, "/display_planned_path", self._on_plan, 10)
        self.create_subscription(JointStateMessage, "/fer/joint_states", self._on_joint_state, 1)
        # Depth 1: a prediction that arrives during a cycle replaces the one waiting, stale ones are dropped
        self.create_subscription(Float32MultiArray, "/interact_feed/prediction", self._on_prediction, 1)
        self.cvar_pub = self.create_publisher(Float32, "/risk/cvar", 10)
        self.var_pub  = self.create_publisher(Float32, "/risk/var", 10)

    def _on_description(self, msg: String) -> None:
        config = json.loads(Path(self.config).read_text())
        # The prediction is in `base`, the root link of the URDF
        self.monitor = RiskMonitor(robot_description = msg.data,
                                   base_pose         = np.eye(4),
                                   robot_segments    = RobotCapsules.from_config(config["capsules"]),
                                   human_segments    = Capsules.from_config(config["human_segments"]),
                                   params            = SSMParameters(**config["ssm"]),
                                   alpha             = config["risk"]["alpha"],
                                   device            = self.device)
        self.order = body_point_order(self.monitor.body_points)
        self.get_logger().info(f"Monitor ready: {self.samples} sampled futures on {self.device}, "
                               f"alpha {config['risk']['alpha']:g}, settings from {self.config}")

    def _on_joint_state(self, msg: JointStateMessage) -> None:
        self.joint_state = msg

    def _on_plan(self, msg: DisplayTrajectory) -> None:
        if self.monitor is None or self.joint_state is None or not msg.trajectory \
                or not msg.trajectory[0].joint_trajectory.points:
            return
        plan = to_plan(msg.trajectory[0].joint_trajectory, self._now())
        if starts_here(plan, self._joint_state()):
            self.plan = plan
            self.get_logger().info(f"Executing a plan of {plan.time_from_start[-1]:.2f} s")

    def _on_prediction(self, msg: Float32MultiArray) -> None:
        if self.monitor is None or self.joint_state is None:
            self.get_logger().warn("Skipping a prediction, no robot description or joint state yet",
                                   throttle_duration_sec=2.0)
            return
        begin       = time.monotonic()
        t           = self._now()
        mean, sigma = from_message(msg)
        joint_state = self._joint_state()
        result = self.monitor.step(CycleInput(
            t             = t,
            sample_times  = t + LEAD,
            human_samples = sample_futures(mean[:, self.order], sigma[:, self.order], self.samples, self.rng),
            joint_state   = joint_state,
            plans         = [current_plan(self.plan, joint_state, t)]))
        self.cvar_pub.publish(Float32(data=float(result.cvar[0])))
        self.var_pub.publish(Float32(data=float(result.var[0])))
        self._report(time.monotonic() - begin)

    def _joint_state(self) -> JointState:
        """The latest measured joint state; joints of the robot it does not carry (the fingers) hold 0."""
        msg   = self.joint_state
        names = list(msg.name)
        held  = [name for name in self.monitor.joint_names if name not in names]
        if held:
            self.get_logger().info(f"Joints {held} are not in /fer/joint_states, held at 0", once=True)
        return JointState(names=names + held, positions=np.r_[msg.position, np.zeros(len(held))])

    def _report(self, seconds: float) -> None:
        """Mean and max compute time per cycle, every TIMING_REPORT_PERIOD."""
        self.cycle_times.append(seconds)
        now = time.monotonic()
        if now - self.timing_since >= TIMING_REPORT_PERIOD:
            self.get_logger().info(f"Compute time over {len(self.cycle_times)} cycles: "
                                   f"mean {1e3 * np.mean(self.cycle_times):.1f} ms, "
                                   f"max {1e3 * np.max(self.cycle_times):.1f} ms")
            self.timing_since, self.cycle_times = now, []

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RiskNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
