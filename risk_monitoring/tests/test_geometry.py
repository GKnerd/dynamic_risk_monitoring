import numpy as np
import pytest

from risk_monitoring import Capsules, closest_fractions, segment_points


def one(points, starts, ends):
    """Adds the time axis: points (J, 3), segments (S, 3) -> (1, J, S)."""
    return closest_fractions(np.array([points], float), np.array([starts], float), np.array([ends], float))


@pytest.mark.parametrize("point, expected", [
    ([0.5, 1.0, 0.0], 0.5),     # beside the segment
    ([-2.0, 0.0, 0.0], 0.0),    # before the start
    ([3.0, 1.0, 0.0], 1.0),     # beyond the end
])
def test_closest_point_on_segment(point, expected) -> None:
    fraction = one([point], [[0, 0, 0]], [[1, 0, 0]])
    assert fraction.shape == (1, 1, 1)
    assert fraction[0, 0, 0] == pytest.approx(expected)


def test_zero_length_segment_is_a_sphere_centre() -> None:
    fraction = one([[1.0, 2.0, 3.0]], [[0, 0, 0]], [[0, 0, 0]])
    assert fraction[0, 0, 0] == 0.0


def test_segment_points_and_velocities() -> None:
    starts, ends = np.array([[[0.0, 0, 0]]]), np.array([[[2.0, 0, 0]]])
    fraction = np.array([[[0.25]]])
    np.testing.assert_allclose(segment_points(fraction, starts, ends)[0, 0, 0], [0.5, 0, 0])
    # Start moving at 1 m/s in y, end standing: the point a quarter along moves at 0.75 m/s
    np.testing.assert_allclose(segment_points(fraction, np.array([[[0.0, 1, 0]]]), np.zeros((1, 1, 3)))[0, 0, 0],
                               [0, 0.75, 0])


def test_capsules_from_config() -> None:
    capsules = Capsules.from_config([["a", "b", 0.1], ["b", "c", 0.2]])
    assert capsules.names() == ["a-b", "b-c"]
    np.testing.assert_allclose(capsules.radii, [0.1, 0.2])
