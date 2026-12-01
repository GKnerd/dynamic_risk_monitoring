from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Union

import numpy as np

if TYPE_CHECKING:
    import cupy

Array = Union[np.ndarray, "cupy.ndarray"]      # NumPy on the CPU, CuPy on the GPU


@dataclass(frozen=True)
class Capsules:
    """The robot as capsules: one segment between two robot frame origins per capsule, with a radius."""
    starts: List[str]
    ends:   List[str]
    radii:  np.ndarray      # (S,) [m]

    @classmethod
    def from_config(cls, segments: List[list]) -> "Capsules":
        """`segments`: one [start frame, end frame, radius] per capsule."""
        return cls(starts = [start for start, _, _ in segments],
                   ends   = [end for _, end, _ in segments],
                   radii  = np.array([radius for _, _, radius in segments], dtype=float))

    def names(self) -> List[str]:
        return [f"{start}-{end}" for start, end in zip(self.starts, self.ends)]


# The functions below work on NumPy and CuPy arrays alike. Leading dimensions (time, samples, ...) broadcast.

def closest_fractions(points: Array, starts: Array, ends: Array) -> Array:
    """
    Where on each segment the closest point to each point lies, as a fraction of the segment. `points` (..., J, 3),
    `starts` and `ends` (..., S, 3). Returns (..., J, S): 0 at the start, 1 at the end. A segment of zero length
    gives 0.
    """
    # A -> B per segment: (..., S, 3)
    segment          = ends - starts

    # A -> P for every point against every segment: (..., J, S, 3)
    start_to_point   = points[..., :, None, :] - starts[..., None, :, :]

    # |B - A|^2 per segment: (..., 1, S)
    segment_length2  = (segment ** 2).sum(axis=-1)[..., None, :]

    # (P - A) . (B - A): the projection of P onto the segment, times its length: (..., J, S)
    projection       = (start_to_point * segment[..., None, :, :]).sum(axis=-1)

    # divided by |B - A|^2 it is the fraction of the segment; a zero-length segment divides by 1
    fraction         = projection / (segment_length2 + (segment_length2 == 0.0))

    # before A, A is closest; beyond B, B is closest
    return fraction.clip(0.0, 1.0)


def segment_points(fraction: Array, starts: Array, ends: Array) -> Array:
    """
    The points at `fraction` (..., J, S) on the segments (..., S, 3), as (..., J, S, 3). Linear in the end points, so
    it gives the velocity of these points too when given the end point velocities.
    """
    # A + fraction * (B - A) for every point and segment
    return starts[..., None, :, :] + fraction[..., None] * (ends - starts)[..., None, :, :]
