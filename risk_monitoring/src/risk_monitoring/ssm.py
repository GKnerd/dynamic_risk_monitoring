from dataclasses import dataclass

from .geometry import closest_fractions, segment_points


@dataclass(frozen=True)
class SSMParameters:
    """
    Protective separation distance, linear form from ISO 10218-2:2025 Annex L (L.3, L.5) with the stopping distance
    B in place of S_s: S_p = v_h (T_r + T_s) + v_r T_r + B + C.
    """
    T_r: float      # reaction time of the robot system [s]
    T_s: float      # stopping time [s]
    B:   float      # stopping distance [m]
    C:   float      # intrusion distance [m]
    v_h: float      # speed of the person towards the robot [m/s]


def separation_distance(v_r, params: SSMParameters):
    """S_p for the robot speed `v_r` towards the person (negative when moving away)."""
    return params.v_h * (params.T_r + params.T_s) + v_r * params.T_r + params.B + params.C


def pair_cost(human_starts, human_ends, human_radii, robot_starts, robot_ends, robot_v_starts, robot_v_ends,
              robot_radii, params: SSMParameters):
    """
    Z = S_p - d for every human segment (..., H, 3) and robot segment (..., S, 3), with the robot segment end point
    velocities. d is the distance between the two segment surfaces, v_r the speed of the closest robot point towards
    the closest human point. Returns z, d and v_r, each (..., H, S). Works on NumPy and CuPy arrays; the radii must
    be of the same kind.
    """
    s, u     = closest_fractions(human_starts, human_ends, robot_starts, robot_ends)
    human    = segment_points(s, human_starts[..., :, None, :], human_ends[..., :, None, :])
    robot    = segment_points(u, robot_starts[..., None, :, :], robot_ends[..., None, :, :])
    velocity = segment_points(u, robot_v_starts[..., None, :, :], robot_v_ends[..., None, :, :])

    offset    = human - robot
    distance  = ((offset ** 2).sum(axis=-1)) ** 0.5
    direction = offset / (distance + (distance == 0.0))[..., None]

    d   = distance - human_radii[:, None] - robot_radii
    v_r = (velocity * direction).sum(axis=-1)
    return separation_distance(v_r, params) - d, d, v_r
