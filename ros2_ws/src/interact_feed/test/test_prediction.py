import numpy as np
from scipy.spatial.transform import Rotation

from interact_feed.prediction import (ARM_JOINTS, BODY_POINTS, INTERACT_JOINTS, NECK, STEPS, TORSO, fit_sigma,
                                      from_message, mean_future, spread, to_message)


def base_from_seyond() -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    matrix[:3, 3]  = [1.0, -2.0, 0.5]
    return matrix


def test_message_round_trip() -> None:
    rng   = np.random.default_rng(0)
    mean  = rng.normal(size=(STEPS, len(BODY_POINTS), 3)).astype(np.float32)
    sigma = spread(rng.uniform(0.05, 0.2, len(BODY_POINTS))).astype(np.float32)
    msg   = to_message(mean, sigma)

    assert len(msg.data) == 660
    assert [(d.label, d.size, d.stride) for d in msg.layout.dim] == [("step", 15, 660), ("point", 11, 44),
                                                                     ("value", 4, 4)]
    mean_back, sigma_back = from_message(msg)
    np.testing.assert_array_equal(mean_back, mean)
    np.testing.assert_array_equal(sigma_back, sigma)


def test_spread_grows_linearly_to_sigma() -> None:
    sigma = spread([0.15, 0.3])
    np.testing.assert_allclose(sigma[0], [0.01, 0.02])
    np.testing.assert_allclose(sigma[-1], [0.15, 0.3])


def test_mean_future_shifts_torso_by_the_neck() -> None:
    rng        = np.random.default_rng(1)
    prediction = rng.normal(size=(STEPS, INTERACT_JOINTS, 3))
    neck_now   = rng.normal(size=3)
    torso_now  = rng.normal(size=(len(TORSO), 3))
    pose       = base_from_seyond()
    mean       = mean_future(prediction, neck_now, torso_now, pose)

    assert mean.shape == (STEPS, len(BODY_POINTS), 3)
    displacement = (prediction[:, NECK] - neck_now) @ pose[:3, :3].T
    for i, name in enumerate(TORSO):
        np.testing.assert_allclose(mean[:, BODY_POINTS.index(name)], torso_now[i] + displacement)
    for name, joint in ARM_JOINTS.items():
        np.testing.assert_allclose(mean[:, BODY_POINTS.index(name)],
                                   prediction[:, joint] @ pose[:3, :3].T + pose[:3, 3])


def test_mean_future_on_a_batch() -> None:
    rng        = np.random.default_rng(2)
    prediction = rng.normal(size=(4, STEPS, INTERACT_JOINTS, 3))
    neck_now   = rng.normal(size=(4, 3))
    torso_now  = rng.normal(size=(4, len(TORSO), 3))
    batch      = mean_future(prediction, neck_now, torso_now, base_from_seyond())
    for n in range(4):
        np.testing.assert_allclose(batch[n], mean_future(prediction[n], neck_now[n], torso_now[n],
                                                         base_from_seyond()))


def test_fit_sigma_recovers_a_known_sigma() -> None:
    sigma  = np.array([0.05, 0.1, 0.3])
    rng    = np.random.default_rng(3)
    errors = rng.standard_normal((5000, STEPS, 3, 3)) * spread(sigma)[None, :, :, None]
    np.testing.assert_allclose(fit_sigma(errors), sigma, rtol=0.02)
