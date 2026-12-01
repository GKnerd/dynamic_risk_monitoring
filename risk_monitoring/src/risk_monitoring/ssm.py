from dataclasses import dataclass

import numpy as np

from .geometry import Capsules, closest_fractions, segment_points
from .recording import Recording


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


def pair_cost(points, starts, ends, v_starts, v_ends, radii, params: SSMParameters):
    """
    Z = S_p - d for every body point (..., J, 3) and capsule (..., S, 3), with the capsule end point velocities.
    Returns z, d and v_r, each (..., J, S). Works on NumPy and CuPy arrays; `radii` must be of the same kind.
    """
    fraction  = closest_fractions(points, starts, ends)
    closest   = segment_points(fraction, starts, ends)
    velocity  = segment_points(fraction, v_starts, v_ends)

    offset    = points[..., :, None, :] - closest
    distance  = ((offset ** 2).sum(axis=-1)) ** 0.5
    direction = offset / (distance + (distance == 0.0))[..., None]

    d   = distance - radii
    v_r = (velocity * direction).sum(axis=-1)
    return separation_distance(v_r, params) - d, d, v_r


@dataclass(frozen=True)
class Cost:
    """
    Z = S_p - d for every time sample, body point and capsule, all (T, J, S). Z > 0: the body point is inside the
    separation distance of that capsule.
    """
    z:      np.ndarray
    d:      np.ndarray      # distance from the body point to the capsule surface [m]
    v_r:    np.ndarray      # speed of the closest capsule point towards the body point [m/s]


def capsule_motion(recording: Recording, capsules: Capsules):
    """Capsule end points and their velocities over the recording, each (T, S, 3)."""
    starts = recording.robot_positions(capsules.starts)
    ends   = recording.robot_positions(capsules.ends)
    return (starts, ends,
            np.gradient(starts, recording.time, axis=0), np.gradient(ends, recording.time, axis=0))


def cost(recording: Recording, capsules: Capsules, params: SSMParameters) -> Cost:
    """The cost along a recording, with the recorded human positions and robot motion."""
    starts, ends, v_starts, v_ends = capsule_motion(recording, capsules)
    z, d, v_r = pair_cost(recording.human, starts, ends, v_starts, v_ends, capsules.radii, params)
    return Cost(z=z, d=d, v_r=v_r)
