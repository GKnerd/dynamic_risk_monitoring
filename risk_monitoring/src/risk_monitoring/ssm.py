from dataclasses import dataclass
from typing import List

import numpy as np

from .geometry import closest_fractions, segment_points


@dataclass(frozen=True)
class SSMParameters:
    """
    Protective separation distance of ISO 10218-2:2025 Annex L in the integral form, computed as in fer_ssm (see
    its README): S_p = S_h + S_r + S_s + C + Z_d + Z_r. The values are fer_ssm's (config/fer_ssm.yaml).
    """
    v_h:              float         # speed of the person [m/s] (L.2 f)
    T_r:              float         # reaction time [s]
    C:                float         # intrusion distance [m]
    Z_d:              float         # position uncertainty of the person [m]
    Z_r:              float         # position uncertainty of the robot [m]
    arm_joints:       List[str]     # joints with the limits below; all other joints neither accelerate nor count
    max_acceleration: List[float]   # reaction phase, per arm joint [rad/s^2] (L.2 h)
    max_velocity:     List[float]   # cap of the joint speed when braking starts [rad/s]
    max_deceleration: List[float]   # controlled stop, per arm joint [rad/s^2]
    braking_steps:    int           # samples of the braking path for the S_s integral


# Robot side, NumPy. Leading dimensions (time, ...) broadcast; the last axis is the joint.

def braking_start(q, q_dot, max_acceleration, max_velocity, T_r: float):
    """
    Joint positions and velocities when braking starts, after T_r: every joint speeds up at its maximum acceleration
    in the direction it already moves (positive at rest), up to its maximum velocity where one is given.
    """
    acceleration = np.where(q_dot < 0.0, -max_acceleration, max_acceleration)
    position     = q + q_dot * T_r + 0.5 * acceleration * T_r ** 2
    velocity     = q_dot + acceleration * T_r
    return position, np.where(max_velocity > 0.0, velocity.clip(-max_velocity, max_velocity), velocity)


def joint_stops(start_velocity, max_deceleration):
    """
    Stopping time and angle per joint (L.2 c, NOTE 6): braking at the maximum deceleration d, T = |v| / d and
    angle = v^2 / (2 d). Joints without a deceleration do not count.
    """
    counts       = max_deceleration > 0.0
    deceleration = np.maximum(max_deceleration, 1e-12)
    speed        = np.abs(start_velocity)
    return counts * speed / deceleration, counts * speed ** 2 / (2.0 * deceleration)


def braking_state(start_position, start_velocity, stop_time, stop_angle, tau):
    """
    Joint positions and velocities at `tau` after braking starts: each joint covers its stopping angle within its
    stopping time, in the direction it moves, with linearly falling speed. `tau` has the leading shape.
    """
    moving    = stop_time > 0.0
    time      = np.where(moving, stop_time, 1.0)
    direction = np.where(start_velocity < 0.0, -1.0, 1.0)
    x         = np.clip(np.asarray(tau)[..., None] / time, 0.0, 1.0) * moving
    position  = start_position + direction * stop_angle * x * (2.0 - x)
    velocity  = direction * 2.0 * stop_angle * (1.0 - x) / time * moving
    return position, velocity


def reaction_bound(jacobian, q_dot, max_acceleration, T_r: float):
    """S_r in the worst direction, for when the direction is unknown: |J q_dot| T_r + T_r^2 / 2 sum_i a_i |J_i|."""
    speed        = np.linalg.norm((jacobian @ q_dot[..., None])[..., 0], axis=-1)
    acceleration = (np.linalg.norm(jacobian, axis=-2) * max_acceleration).sum(axis=-1)
    return speed * T_r + 0.5 * acceleration * T_r ** 2


# Pairs of human and robot segments, NumPy or CuPy. Leading dimensions (samples, ...) broadcast.

def pair_cost(human_starts, human_ends, human_radii, robot_starts, robot_ends, start_jacobians, end_jacobians,
              robot_radii, q_dot, max_acceleration, stopping_time, stopping_terms, reaction_bounds,
              params: SSMParameters, xp=np):
    """
    Z = S_p - d for every human segment (..., K, H, 3) and robot segment (K, S, 3) at the K sample times, with the
    robot end point Jacobians (K, S, 3, n), joint velocities (K, n), T_s (K,), S_s (K, S) and the worst-direction
    S_r (K, S). d is the distance between the two segment surfaces. S_r is taken towards the closest human point:
    max(0, u^T J q_dot T_r + T_r^2 / 2 sum_i a_i |J_i^T u|), J at the closest robot point. Returns z and d, each
    (..., K, H, S).
    """
    s, u   = closest_fractions(human_starts, human_ends, robot_starts, robot_ends)
    human  = segment_points(s, human_starts[..., :, None, :], human_ends[..., :, None, :])
    robot  = segment_points(u, robot_starts[..., None, :, :], robot_ends[..., None, :, :])
    offset = human - robot
    distance  = ((offset ** 2).sum(axis=-1)) ** 0.5
    direction = offset / (distance + (distance == 0.0))[..., None]
    d = distance - human_radii[:, None] - robot_radii

    # J^T u at the closest robot point; the Jacobian is linear along a rigid segment. Multiply and sum rather than
    # einsum: CuPy's einsum needs cuBLAS, which the image does not have.
    jacobian  = (1.0 - u)[..., None, None] * start_jacobians[:, None] + u[..., None, None] * end_jacobians[:, None]
    projected = (direction[..., None] * jacobian).sum(axis=-2)
    speed        = (projected * q_dot[:, None, None, :]).sum(axis=-1)
    acceleration = (xp.abs(projected) * max_acceleration).sum(axis=-1)
    reaction     = (speed * params.T_r + 0.5 * acceleration * params.T_r ** 2).clip(0.0, None)
    reaction     = xp.where(distance > 1e-9, reaction, reaction_bounds[:, None, :])

    separation = (params.v_h * (params.T_r + stopping_time)[:, None, None] + reaction
                  + stopping_terms[:, None, :] + params.C + params.Z_d + params.Z_r)
    return separation - d, d
