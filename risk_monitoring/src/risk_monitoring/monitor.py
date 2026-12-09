from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from .backend import array_module, to_numpy
from .geometry import Capsules
from .kinematics import RobotModel
from .risk import cvar
from .ssm import SSMParameters, pair_cost


@dataclass(frozen=True)
class JointState:
    """Measured joint positions now, as sensor_msgs/JointState."""
    names:      List[str]
    positions:  np.ndarray      # (n,) [rad] or [m]


@dataclass(frozen=True)
class Plan:
    """One candidate robot trajectory, as trajectory_msgs/JointTrajectory: points at `start` + `time_from_start`."""
    joint_names:     List[str]
    start:           float          # [s]
    time_from_start: np.ndarray     # (P,) [s]
    positions:       np.ndarray     # (P, n)
    velocities:      np.ndarray     # (P, n)


@dataclass(frozen=True)
class CycleInput:
    t:              float           # [s]
    sample_times:   np.ndarray      # (K,) [s]
    human_samples:  np.ndarray      # (M, K, J, 3) sampled human futures, body points in RiskMonitor.body_points [m]
    joint_state:    JointState      # holds the joints a plan does not move
    plans:          List[Plan]      # N candidate trajectories


@dataclass(frozen=True)
class CycleResult:
    t:      float
    var:    np.ndarray      # (N,) VaR_alpha of the losses, per plan [m]
    cvar:   np.ndarray      # (N,) CVaR_alpha of the losses, per plan [m]
    passed: np.ndarray      # (N,) CVaR_alpha <= 0
    losses: np.ndarray      # (N, M) loss of every sampled future: its largest Z over steps and segment pairs [m]


@dataclass(frozen=True)
class RobotMotion:
    """The robot segments over the sample times: end points and their velocities, each (K, S, 3)."""
    starts:     np.ndarray
    ends:       np.ndarray
    v_starts:   np.ndarray
    v_ends:     np.ndarray


def sample_plan(plan: Plan, times: np.ndarray):
    """
    Joint positions and velocities of the plan at `times` (K,), each (K, n), by cubic Hermite interpolation of the
    points. Before the first point the plan holds the first, after the last point the last, with zero velocity.
    """
    elapsed = np.asarray(times, dtype=float) - plan.start
    if len(plan.time_from_start) == 1:
        return np.tile(plan.positions[0], (len(elapsed), 1)), np.zeros((len(elapsed), plan.positions.shape[1]))
    spline  = CubicHermiteSpline(plan.time_from_start, plan.positions, plan.velocities, axis=0)
    inside  = (elapsed >= plan.time_from_start[0]) & (elapsed <= plan.time_from_start[-1])
    clamped = elapsed.clip(plan.time_from_start[0], plan.time_from_start[-1])
    return spline(clamped), spline.derivative()(clamped) * inside[:, None]


class RiskMonitor:
    """
    Per cycle: the CVaR of the loss over the sampled human futures, for each candidate plan. One cycle in, one result
    out; no loop over a recording and no file access.
    """

    def __init__(self, robot_description: str, base_pose: np.ndarray, robot_segments: Capsules,
                 human_segments: Capsules, params: SSMParameters, alpha: float, device: str = "cpu",
                 batch: int = 250):
        """`batch`: sampled futures computed at once; memory grows with it."""
        self.robot          = RobotModel(robot_description, base_pose, robot_segments.points())
        self.joint_names    = self.robot.joint_names
        self.body_points    = human_segments.points()
        self.params         = params
        self.alpha          = alpha
        self.batch          = batch
        self.xp             = array_module(device)

        self._robot_ends    = ([self.robot.frames.index(name) for name in robot_segments.starts],
                               [self.robot.frames.index(name) for name in robot_segments.ends])
        self._human_ends    = ([self.body_points.index(name) for name in human_segments.starts],
                               [self.body_points.index(name) for name in human_segments.ends])
        self._robot_radii   = self.xp.asarray(robot_segments.radii, dtype=self.xp.float32)
        self._human_radii   = self.xp.asarray(human_segments.radii, dtype=self.xp.float32)

    def motion(self, plan: Plan, joint_state: JointState, times: np.ndarray) -> RobotMotion:
        """The robot segments over `times` when the robot follows the plan; other joints hold the joint state."""
        unknown = sorted(set(plan.joint_names) - set(self.joint_names))
        if unknown:
            raise ValueError(f"Plan joints {unknown} are not in the robot description.")
        missing = sorted(set(self.joint_names) - set(plan.joint_names) - set(joint_state.names))
        if missing:
            raise ValueError(f"Joints {missing} are neither in the plan nor in the joint state.")

        q     = np.zeros((len(times), len(self.joint_names)))
        q_dot = np.zeros_like(q)
        for name, value in zip(joint_state.names, joint_state.positions):
            if name in self.joint_names:
                q[:, self.joint_names.index(name)] = value
        columns = [self.joint_names.index(name) for name in plan.joint_names]
        q[:, columns], q_dot[:, columns] = sample_plan(plan, times)

        positions, velocities = self.robot.frame_motion(q, q_dot)
        start, end = self._robot_ends
        return RobotMotion(positions[:, start], positions[:, end], velocities[:, start], velocities[:, end])

    def cost(self, human, motion: RobotMotion):
        """Z and d for the body points `human` (..., K, J, 3) against the robot motion, each (..., K, H, S)."""
        xp     = self.xp
        human  = xp.asarray(human, dtype=xp.float32)
        robot  = [xp.asarray(array, dtype=xp.float32) for array in
                  (motion.starts, motion.ends, motion.v_starts, motion.v_ends)]
        start, end = self._human_ends
        z, d, _ = pair_cost(human[..., start, :], human[..., end, :], self._human_radii, *robot, self._robot_radii,
                            self.params)
        return z, d

    def step(self, cycle: CycleInput) -> CycleResult:
        xp      = self.xp
        samples = xp.asarray(cycle.human_samples, dtype=xp.float32)
        losses  = []
        for plan in cycle.plans:
            motion = self.motion(plan, cycle.joint_state, cycle.sample_times)
            losses.append(xp.concatenate([self.cost(samples[i:i + self.batch], motion)[0].max(axis=(1, 2, 3))
                                          for i in range(0, len(samples), self.batch)]))
        var, risk = (to_numpy(array) for array in cvar(xp.stack(losses), self.alpha, xp))
        return CycleResult(t=cycle.t, var=var, cvar=risk, passed=risk <= 0.0, losses=to_numpy(xp.stack(losses)))
