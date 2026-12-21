from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from .backend import array_module, to_numpy
from .geometry import Capsules, RobotCapsules
from .kinematics import RobotModel
from .risk import cvar
from .ssm import SSMParameters, braking_start, braking_state, joint_stops, pair_cost, reaction_bound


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
    """
    The robot segments over the K sample times and the robot terms of S_p at each, as fer_ssm computes them from the
    joint state, here from the plan.
    """
    starts:          np.ndarray     # (K, S, 3) end points
    ends:            np.ndarray     # (K, S, 3)
    start_jacobians: np.ndarray     # (K, S, 3, n) linear velocity Jacobians of the end points
    end_jacobians:   np.ndarray     # (K, S, 3, n)
    q_dot:           np.ndarray     # (K, n) joint velocities
    stopping_time:   np.ndarray     # (K,) T_s
    stopping_terms:  np.ndarray     # (K, S) S_s
    reaction_bounds: np.ndarray     # (K, S) S_r in the worst direction, for a person on the segment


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

    def __init__(self, robot_description: str, base_pose: np.ndarray, robot_segments: RobotCapsules,
                 human_segments: Capsules, params: SSMParameters, alpha: float, device: str = "cpu",
                 batch: int = 250):
        """`batch`: sampled futures computed at once; memory grows with it."""
        # The capsule start points first, then the end points
        self.robot          = RobotModel(robot_description, base_pose, robot_segments.frames * 2,
                                         np.concatenate([robot_segments.starts, robot_segments.ends]))
        self.joint_names    = self.robot.joint_names
        self.body_points    = human_segments.points()
        self.params         = params
        self.alpha          = alpha
        self.batch          = batch
        self.xp             = array_module(device)

        unknown = sorted(set(params.arm_joints) - set(self.joint_names))
        if unknown:
            raise ValueError(f"Arm joints {unknown} are not in the robot description.")
        # Per joint of the robot description; joints outside arm_joints (the fingers) neither accelerate nor count
        limits = np.zeros((3, len(self.joint_names)))
        for i, name in enumerate(params.arm_joints):
            limits[:, self.joint_names.index(name)] = (params.max_acceleration[i], params.max_velocity[i],
                                                       params.max_deceleration[i])
        self._max_acceleration, self._max_velocity, self._max_deceleration = limits

        self._capsules      = len(robot_segments.frames)
        self._human_ends    = ([self.body_points.index(name) for name in human_segments.starts],
                               [self.body_points.index(name) for name in human_segments.ends])
        self._robot_radii   = self.xp.asarray(robot_segments.radii, dtype=self.xp.float32)
        self._human_radii   = self.xp.asarray(human_segments.radii, dtype=self.xp.float32)
        self._acceleration  = self.xp.asarray(self._max_acceleration, dtype=self.xp.float32)

    def motion(self, plan: Plan, joint_state: JointState, times: np.ndarray) -> RobotMotion:
        """
        The robot segments over `times` when the robot follows the plan, other joints holding the joint state, and
        at each time the robot terms of S_p as fer_ssm computes them: T_s from the joint speeds when braking starts
        after T_r, S_s along the braking path, and S_r in the worst direction.
        """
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

        p, s       = self.params, self._capsules
        positions, jacobians = self.robot.point_motion(q)
        reaction   = reaction_bound(jacobians, q_dot[:, None, :], self._max_acceleration, p.T_r)

        # Braking path from every sample time: speed of each capsule (its faster end point) at braking_steps + 1
        # points in time, integrated over T_s
        start_q, start_v  = braking_start(q, q_dot, self._max_acceleration, self._max_velocity, p.T_r)
        stop_time, angle  = joint_stops(start_v, self._max_deceleration)
        stopping_time     = stop_time.max(axis=-1)
        taus              = stopping_time[:, None] * np.linspace(0.0, 1.0, p.braking_steps + 1)
        path_q, path_v    = braking_state(start_q[:, None], start_v[:, None], stop_time[:, None], angle[:, None],
                                          taus)
        _, path_jacobians = self.robot.point_motion(path_q.reshape(-1, len(self.joint_names)))
        path_jacobians    = path_jacobians.reshape(*taus.shape, *path_jacobians.shape[1:])
        speeds = np.linalg.norm((path_jacobians @ path_v[:, :, None, :, None])[..., 0], axis=-1)
        speeds = np.maximum(speeds[..., :s], speeds[..., s:])
        step   = stopping_time[:, None] / p.braking_steps
        stopping_terms = (speeds.sum(axis=1) - 0.5 * (speeds[:, 0] + speeds[:, -1])) * step

        return RobotMotion(starts          = positions[:, :s],
                           ends            = positions[:, s:],
                           start_jacobians = jacobians[:, :s],
                           end_jacobians   = jacobians[:, s:],
                           q_dot           = q_dot,
                           stopping_time   = stopping_time,
                           stopping_terms  = stopping_terms,
                           reaction_bounds = np.maximum(reaction[:, :s], reaction[:, s:]))

    def cost(self, human, motion: RobotMotion):
        """Z and d for the body points `human` (..., K, J, 3) against the robot motion, each (..., K, H, S)."""
        xp     = self.xp
        human  = xp.asarray(human, dtype=xp.float32)
        robot  = [xp.asarray(array, dtype=xp.float32) for array in
                  (motion.starts, motion.ends, motion.start_jacobians, motion.end_jacobians)]
        terms  = [xp.asarray(array, dtype=xp.float32) for array in
                  (motion.q_dot, motion.stopping_time, motion.stopping_terms, motion.reaction_bounds)]
        start, end = self._human_ends
        q_dot, stopping_time, stopping_terms, reaction_bounds = terms
        return pair_cost(human[..., start, :], human[..., end, :], self._human_radii, *robot, self._robot_radii,
                         q_dot, self._acceleration, stopping_time, stopping_terms, reaction_bounds, self.params, xp)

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
