from typing import Tuple

import numpy as np
from scipy.spatial.transform import Rotation
from std_msgs.msg import Float32MultiArray, MultiArrayDimension

# The body points in the order of the published layout (as in mock_feed/config/v5.json)
BODY_POINTS = ("head", "chest", "pelvis",
               "left_shoulder", "left_elbow", "left_wrist", "left_hand",
               "right_shoulder", "right_elbow", "right_wrist", "right_hand")

# Tracker frame of each body point in the v5 setup
TRACKER_FRAMES = {"head":           "LHR-B39919B0",
                  "chest":          "LHR-E9AC1D21",
                  "pelvis":         "LHR-841D51AC",
                  "left_shoulder":  "LHR-B39F62B5",
                  "left_elbow":     "LHR-38FF5AED",
                  "left_wrist":     "LHR-175A7E9E",
                  "left_hand":      "LHR-D2D52850",
                  "right_shoulder": "LHR-CE9D692D",
                  "right_elbow":    "LHR-0F1F3893",
                  "right_wrist":    "LHR-94AECC86",
                  "right_hand":     "LHR-7C7A93A1"}

# InterACT joints [Neck, L_Sh, R_Sh, L_El, R_El, L_Wr, R_Wr, L_Hand, R_Hand], as hpp_deployment's skeleton mapper
# fills them from the trackers of the same names; its Neck is the head tracker.
INTERACT_JOINTS = 9
NECK            = 0
ARM_JOINTS      = {"left_shoulder": 1, "right_shoulder": 2, "left_elbow": 3, "right_elbow": 4,
                   "left_wrist": 5, "right_wrist": 6, "left_hand": 7, "right_hand": 8}
TORSO           = ("head", "chest", "pelvis")      # moved by the predicted Neck displacement

STEPS = 15      # predicted steps, at t + k / 15 s for k = 1 .. 15


def transform_matrix(transform) -> np.ndarray:
    """(4, 4) matrix of a geometry_msgs/Transform."""
    t, q = transform.translation, transform.rotation
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    matrix[:3, 3]  = [t.x, t.y, t.z]
    return matrix


def mean_future(prediction, neck_now, torso_now, base_from_seyond) -> np.ndarray:
    """
    The mean future (..., K, 11, 3) in `base` from InterACT predictions (..., K, 9, 3) and the Neck of their input
    (..., 3), both in `seyond`. Arm points are the predicted joints. The TORSO points are their positions now
    (..., 3, 3) in `base`, moved by the predicted Neck displacement: p_k = p_now + neck_k - neck_now.
    `base_from_seyond` (4, 4).
    """
    rotation, translation = base_from_seyond[:3, :3], base_from_seyond[:3, 3]
    joints = prediction @ rotation.T + translation
    shift  = (prediction[..., NECK, :] - neck_now[..., None, :]) @ rotation.T
    points = [joints[..., ARM_JOINTS[name], :] if name in ARM_JOINTS
              else torso_now[..., None, TORSO.index(name), :] + shift for name in BODY_POINTS]
    return np.stack(points, axis=-2)


def spread(sigma) -> np.ndarray:
    """Spread (K, J) at steps k = 1 .. K from the spread `sigma` (J,) at the last step: sigma k / K."""
    return np.arange(1, STEPS + 1)[:, None] / STEPS * np.asarray(sigma)


def fit_sigma(errors) -> np.ndarray:
    """
    Spread sigma (J,) of errors (N, K, J, 3), model e ~ N(0, (sigma k / K)^2) per axis. Maximum likelihood:
    sigma^2 = sum_{n,k,axis} e^2 / sum_{n,k,axis} (k / K)^2.
    """
    lead = np.arange(1, STEPS + 1) / STEPS
    return np.sqrt((errors ** 2).sum(axis=(0, 1, 3)) / (len(errors) * 3 * (lead ** 2).sum()))


def to_message(mean, sigma) -> Float32MultiArray:
    """Float32MultiArray (step, point, value) of the mean (K, J, 3) and the spread (K, J); value = x, y, z, sigma."""
    data = np.concatenate([mean, np.asarray(sigma)[..., None]], axis=-1).astype(np.float32)
    msg  = Float32MultiArray()
    msg.layout.dim = [MultiArrayDimension(label=label, size=size, stride=int(np.prod(data.shape[i:])))
                      for i, (label, size) in enumerate(zip(("step", "point", "value"), data.shape))]
    msg.data = data.ravel().tolist()
    return msg


def from_message(msg: Float32MultiArray) -> Tuple[np.ndarray, np.ndarray]:
    """The mean (K, J, 3) and the spread (K, J) of a message from `to_message`."""
    data = np.array(msg.data, dtype=np.float32).reshape([dim.size for dim in msg.layout.dim])
    return data[..., :3], data[..., 3]
