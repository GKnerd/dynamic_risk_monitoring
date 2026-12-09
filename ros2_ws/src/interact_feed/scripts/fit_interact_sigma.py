"""
Fits the spread sigma_j of the InterACT feed per body point on a bag with InterACT outputs. For each prediction at
bag time t, the mean future is built as in the node and compared with the trackers at t + k / 15, interpolated in
time. Predictions whose window leaves the tracker data or crosses a gap are skipped, and so are predictions with an
error above MAX_ERROR_M at any step and point: these come from tracker glitches (jumps of several metres), not from
the prediction. Writes the parameter file of the node and prints the tail check at the last step.
"""
import argparse
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from interact_feed.prediction import (BODY_POINTS, INTERACT_JOINTS, NECK, STEPS, TORSO, TRACKER_FRAMES, fit_sigma,
                                      mean_future, transform_matrix)

TOPICS       = ["/tf", "/tf_static", "/interact/prediction_trajectory", "/interact/model_input"]
TRACKER_ROOT = "libsurvive_world"
MAX_GAP_S    = 0.05
MAX_ERROR_M  = 2.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bag", type=Path, help="Bag folder with /tf, /tf_static and the InterACT topics.")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "interact_v5.yaml",
                   help="Parameter file; if it exists, a new name with a number is used.")
    return p.parse_args()


def read_bag(path: Path):
    """
    Tracker samples per frame: header stamps (T,) [s] and positions (T, 3) in TRACKER_ROOT. Static transforms by
    (parent, child). Predictions (N, K, 9, 3) at their receive time (N,) [s], each with the Neck (N, 3) of the
    latest model input before it.
    """
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {topic.name: get_message(topic.type) for topic in reader.get_all_topics_and_types()
             if topic.name in TOPICS}
    reader.set_filter(rosbag2_py.StorageFilter(topics=TOPICS))

    tracks = {frame: [] for frame in TRACKER_FRAMES.values()}
    static, times, predictions, necks = {}, [], [], []
    neck_now = None
    while reader.has_next():
        topic, data, t = reader.read_next()
        msg = deserialize_message(data, types[topic])
        if topic == "/interact/model_input":
            neck_now = np.array(msg.data[3 * NECK:3 * NECK + 3])
        elif topic == "/interact/prediction_trajectory":
            if neck_now is not None:
                times.append(t * 1e-9)
                predictions.append(np.array(msg.data).reshape(STEPS, INTERACT_JOINTS, 3))
                necks.append(neck_now)
        elif topic == "/tf_static":
            for tf in msg.transforms:
                static[(tf.header.frame_id, tf.child_frame_id)] = transform_matrix(tf.transform)
        else:
            for tf in msg.transforms:
                if tf.child_frame_id in tracks and tf.header.frame_id == TRACKER_ROOT:
                    p = tf.transform.translation
                    tracks[tf.child_frame_id].append((tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9,
                                                      p.x, p.y, p.z))

    samples = {}
    for frame, rows in tracks.items():
        rows = np.array(rows)
        stamps, first = np.unique(rows[:, 0], return_index=True)
        samples[frame] = (stamps, rows[first, 1:])
    return samples, static, np.array(times), np.array(predictions), np.array(necks)


def interpolate(stamps, positions, times) -> np.ndarray:
    """Positions at `times` (...,) -> (..., 3), linear in time; NaN outside the samples or across a gap."""
    i     = np.searchsorted(stamps, times)
    valid = (i > 0) & (i < len(stamps))
    i     = np.clip(i, 1, len(stamps) - 1)
    valid &= stamps[i] - stamps[i - 1] <= MAX_GAP_S
    out = np.stack([np.interp(times, stamps, positions[:, axis]) for axis in range(3)], axis=-1)
    out[~valid] = np.nan
    return out


def free_path(path: Path) -> Path:
    """`path`, or <stem>_<n> with the first free n if it exists."""
    candidate, n = path, 1
    while candidate.exists():
        candidate, n = path.with_name(f"{path.stem}_{n}{path.suffix}"), n + 1
    return candidate


def main() -> None:
    args = parse_args()
    samples, static, t, prediction, neck_now = read_bag(args.bag)
    base_from_seyond = np.linalg.inv(static[("seyond", "base")])
    base_from_root   = base_from_seyond @ static[("seyond", TRACKER_ROOT)]

    # Tracker truth in base at t (now) and t + k / 15, (N, K + 1, J, 3)
    times = t[:, None] + np.arange(STEPS + 1) / STEPS
    truth = np.stack([interpolate(*samples[TRACKER_FRAMES[name]], times) for name in BODY_POINTS], axis=2)
    truth = truth @ base_from_root[:3, :3].T + base_from_root[:3, 3]
    valid = ~np.isnan(truth).any(axis=(1, 2, 3))

    torso_now = truth[:, 0, [BODY_POINTS.index(name) for name in TORSO]]
    errors    = (mean_future(prediction, neck_now, torso_now, base_from_seyond) - truth[:, 1:])[valid]
    glitch    = np.linalg.norm(errors, axis=-1).max(axis=(1, 2)) > MAX_ERROR_M
    errors    = errors[~glitch]
    sigma     = fit_sigma(errors)

    print(f"{len(t)} predictions, {len(errors)} used, {len(t) - valid.sum()} skipped (window outside the data "
          f"or a tracker gap > {MAX_GAP_S * 1e3:.0f} ms), {glitch.sum()} skipped (error > {MAX_ERROR_M:.0f} m)")
    print("Per-axis absolute error at k = 15 [m] against the Gaussian of the fitted sigma")
    print(f"{'point':<16}{'sigma':>8}{'p50':>8}{'p50 N':>8}{'p99':>8}{'p99 N':>8}")
    for j, name in enumerate(BODY_POINTS):
        p50, p99 = np.percentile(np.abs(errors[:, -1, j]), [50, 99])
        print(f"{name:<16}{sigma[j]:8.3f}{p50:8.3f}{0.674 * sigma[j]:8.3f}{p99:8.3f}{2.576 * sigma[j]:8.3f}")

    out = free_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Spread of the InterACT error per axis at t + 1 s [m]; at step k it is sigma k / 15.",
             f"# Fitted by scripts/fit_interact_sigma.py on {args.bag.name}, {len(errors)} predictions.",
             "interact_feed:", "  ros__parameters:", "    sigma_m:"]
    lines += [f"      {name}: {sigma[j]:.4f}" for j, name in enumerate(BODY_POINTS)]
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
