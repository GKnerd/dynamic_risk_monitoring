from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Union

import numpy as np

if TYPE_CHECKING:
    import cupy

Array = Union[np.ndarray, "cupy.ndarray"]      # NumPy on the CPU, CuPy on the GPU


@dataclass(frozen=True)
class Capsules:
    """
    Line segments between two named points, with a radius: robot frames for the robot, body points for the person
    (radius 0: a stickman).
    """
    starts: List[str]
    ends:   List[str]
    radii:  np.ndarray      # (S,) [m]

    @classmethod
    def from_config(cls, segments: List[list]) -> "Capsules":
        """`segments`: one [start, end, radius] per capsule."""
        return cls(starts = [start for start, _, _ in segments],
                   ends   = [end for _, end, _ in segments],
                   radii  = np.array([radius for _, _, radius in segments], dtype=float))

    def names(self) -> List[str]:
        return [f"{start}-{end}" for start, end in zip(self.starts, self.ends)]

    def points(self) -> List[str]:
        """The named points, each once, in order of first use."""
        return list(dict.fromkeys(self.starts + self.ends))


@dataclass(frozen=True)
class RobotCapsules:
    """Robot capsules as in fer_ssm: a line segment between two points fixed in a robot frame, with a radius."""
    frames: List[str]
    starts: np.ndarray      # (S, 3) in the frame [m]
    ends:   np.ndarray      # (S, 3) in the frame [m]
    radii:  np.ndarray      # (S,) [m]

    @classmethod
    def from_config(cls, capsules: List[list]) -> "RobotCapsules":
        """`capsules`: one [frame, [x, y, z], [x, y, z], radius] per capsule."""
        return cls(frames = [frame for frame, _, _, _ in capsules],
                   starts = np.array([start for _, start, _, _ in capsules], dtype=float),
                   ends   = np.array([end for _, _, end, _ in capsules], dtype=float),
                   radii  = np.array([radius for _, _, _, radius in capsules], dtype=float))


# The functions below work on NumPy and CuPy arrays alike. Leading dimensions (samples, time, ...) broadcast.

def closest_fractions(a_starts: Array, a_ends: Array, b_starts: Array, b_ends: Array):
    """
    The closest points between every segment A (..., H, 3) and every segment B (..., S, 3), as fractions along
    each segment: (s, u), both (..., H, S), 0 at the start and 1 at the end. Zero-length segments are points.
    Ericson, Real-Time Collision Detection, 5.1.9.
    """
    d1 = (a_ends - a_starts)[..., :, None, :]                       # (..., H, 1, 3)
    d2 = (b_ends - b_starts)[..., None, :, :]                       # (..., 1, S, 3)
    r  = a_starts[..., :, None, :] - b_starts[..., None, :, :]      # (..., H, S, 3)

    a = (d1 * d1).sum(axis=-1)                                      # |A|^2
    e = (d2 * d2).sum(axis=-1)                                      # |B|^2
    b = (d1 * d2).sum(axis=-1)
    c = (d1 * r).sum(axis=-1)
    f = (d2 * r).sum(axis=-1)

    a_point, b_point = a == 0.0, e == 0.0
    a_safe,  e_safe  = a + a_point, e + b_point                     # divide by 1 where a segment is a point

    # Both segments proper: s from the infinite lines, clipped; parallel lines (denominator 0) take s = 0
    denominator = a * e - b * b
    s = ((b * f - c * e) / (denominator + (denominator == 0.0))).clip(0.0, 1.0) * (denominator != 0.0)
    # B a point: only s is free; A a point: s = 0
    s = (-c / a_safe).clip(0.0, 1.0) * b_point + s * ~b_point
    s = s * ~a_point
    # u for that s; where u had to be clipped, s again for the clipped u
    u_free  = (b * s + f) / e_safe
    u       = u_free.clip(0.0, 1.0) * ~b_point
    clipped = (u_free != u) & ~a_point & ~b_point
    s       = ((b * u - c) / a_safe).clip(0.0, 1.0) * clipped + s * ~clipped
    return s, u


def segment_points(fraction: Array, starts: Array, ends: Array) -> Array:
    """
    The points at `fraction` along the segments from `starts` to `ends` (shapes broadcast, `fraction` without the
    last axis of 3). Linear in the end points, so it gives the velocity of these points too when given the end
    point velocities.
    """
    return starts + fraction[..., None] * (ends - starts)
