import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np


@dataclass(frozen=True)
class Recording:
    """
    One recording on a common time grid, as written by offline_rosbag_prep. Human positions are in the frame the
    processing expressed them in. `gap` is True where any human stream or joint stream lies inside a gap.
    """
    time:           np.ndarray      # (T,) [s] from the start of the common window
    stamp:          np.ndarray      # (T,) [s] the same grid in the time of the recorded messages
    human_names:    List[str]
    human:          np.ndarray      # (T, J, 3) body point positions [m]
    joint_names:    List[str]
    q:              np.ndarray      # (T, n) joint positions of all joint streams [rad] or [m]
    gap:            np.ndarray      # (T,) bool


def load_recording(path: str | Path, human_group: str = "human",
                   joint_streams: Sequence[str] = ("arm_states", "gripper_states")) -> Recording:
    """Reads the data folder of one processed recording: the streams of `human_group` and the joint streams."""
    path        = Path(path)
    streams     = json.loads((path / "streams.json").read_text())
    human_names = [name for name, info in streams.items() if info["group"] == human_group]
    if not human_names:
        raise ValueError(f"No streams in group '{human_group}' in {path}.")
    missing = [name for name in joint_streams if name not in streams]
    if missing:
        raise ValueError(f"No streams {missing} in {path}.")
    joint_names = [label for name in joint_streams for label in streams[name]["channels"]["position"]["labels"]]
    groups = sorted({streams[name]["group"] for name in joint_streams})

    times   = [json.loads(line) for line in (path / "time.jsonl").open()]
    humans  = [json.loads(line) for line in (path / "groups" / f"{human_group}.jsonl").open()]
    joints  = [[json.loads(line) for line in (path / "groups" / f"{group}.jsonl").open()] for group in groups]
    joints  = [{name: value for rows in row for name, value in rows.items()} for row in zip(*joints)]
    flags   = [json.loads(line) for line in (path / "gap_flags.jsonl").open()]

    lengths = {len(times), len(humans), len(joints), len(flags)}
    if len(lengths) != 1:
        raise ValueError(f"Files in {path} have different numbers of samples: {sorted(lengths)}.")

    return Recording(time        = np.array([row["time"] for row in times]),
                     stamp       = np.array([row["stamp"] for row in times]),
                     human_names = human_names,
                     human       = np.array([[row[name]["translation"] for name in human_names] for row in humans]),
                     joint_names = joint_names,
                     q           = np.array([[value for name in joint_streams for value in row[name]["position"]]
                                             for row in joints]),
                     gap         = np.array([any(row[name] for name in human_names + list(joint_streams))
                                             for row in flags]))
