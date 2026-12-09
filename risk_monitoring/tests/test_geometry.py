import numpy as np
import pytest

from risk_monitoring import Capsules, closest_fractions, segment_points


def distance(s, u, a0, a1, b0, b1) -> float:
    return float(np.linalg.norm(segment_points(np.array(s), a0, a1) - segment_points(np.array(u), b0, b1)))


def brute_force(a0, a1, b0, b1, n: int = 401) -> float:
    """Smallest distance over a dense grid of points on both segments."""
    f = np.linspace(0.0, 1.0, n)
    pa, pb = a0 + f[:, None] * (a1 - a0), b0 + f[:, None] * (b1 - b0)
    return float(np.linalg.norm(pa[:, None] - pb[None], axis=-1).min())


def fractions(a0, a1, b0, b1):
    """One segment each: (3,) -> fractions as scalars."""
    s, u = closest_fractions(*(np.array(x, float)[None] for x in (a0, a1, b0, b1)))
    assert s.shape == u.shape == (1, 1)
    return s[0, 0], u[0, 0]


@pytest.mark.parametrize("a0, a1, b0, b1", [
    ([0, 0, 0], [1, 0, 0], [0.5, -1, 1], [0.5, 1, 1]),        # crossing at a distance
    ([0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 0]),              # collinear direction, apart: end points closest
    ([0, 0, 0], [1, 0, 0], [0.2, 1, 0], [0.7, 1, 0]),          # parallel, overlapping
    ([0, 0, 0], [0, 0, 0], [1, -1, 0], [1, 1, 0]),             # A a point
    ([0, 0, 0], [1, 1, 0], [3, 0, 0], [3, 0, 0]),              # B a point
    ([0, 0, 0], [0, 0, 0], [1, 2, 3], [1, 2, 3]),              # both points
    ([0, 0, 0], [1, 0, 0], [-2, -1, 0.3], [-1.5, 3, -0.2]),    # skew, B beyond the start of A
])
def test_closest_points_match_brute_force(a0, a1, b0, b1) -> None:
    a0, a1, b0, b1 = (np.array(x, float) for x in (a0, a1, b0, b1))
    s, u = fractions(a0, a1, b0, b1)
    assert 0.0 <= s <= 1.0 and 0.0 <= u <= 1.0
    assert distance(s, u, a0, a1, b0, b1) == pytest.approx(brute_force(a0, a1, b0, b1), abs=2e-3)
    assert distance(s, u, a0, a1, b0, b1) <= brute_force(a0, a1, b0, b1) + 1e-12


def test_every_pair_and_leading_axes_broadcast() -> None:
    rng = np.random.default_rng(0)
    a0, a1 = rng.normal(size=(4, 2, 3)), rng.normal(size=(4, 2, 3))     # 4 time steps, 2 segments
    b0, b1 = rng.normal(size=(4, 3, 3)), rng.normal(size=(4, 3, 3))     # 4 time steps, 3 segments
    s, u = closest_fractions(a0, a1, b0, b1)
    assert s.shape == u.shape == (4, 2, 3)
    for k in range(4):
        for h in range(2):
            for j in range(3):
                assert distance(s[k, h, j], u[k, h, j], a0[k, h], a1[k, h], b0[k, j], b1[k, j]) <= \
                    brute_force(a0[k, h], a1[k, h], b0[k, j], b1[k, j]) + 1e-12


def test_segment_points_and_velocities() -> None:
    starts, ends = np.array([[0.0, 0, 0]]), np.array([[2.0, 0, 0]])
    np.testing.assert_allclose(segment_points(np.array([0.25]), starts, ends)[0], [0.5, 0, 0])
    # Start moving at 1 m/s in y, end standing: the point a quarter along moves at 0.75 m/s
    np.testing.assert_allclose(segment_points(np.array([0.25]), np.array([[0.0, 1, 0]]), np.zeros((1, 3)))[0],
                               [0, 0.75, 0])


def test_capsules_from_config() -> None:
    capsules = Capsules.from_config([["a", "b", 0.1], ["b", "c", 0.2]])
    assert capsules.names() == ["a-b", "b-c"]
    assert capsules.points() == ["a", "b", "c"]
    np.testing.assert_allclose(capsules.radii, [0.1, 0.2])
