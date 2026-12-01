import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np


@dataclass(frozen=True)
class Recording:
    """
    One recording on a common time grid, as written by offline_rosbag_prep. Human and robot positions share one
    frame. `gap` is True where any human or robot stream lies inside a gap.
    """
    time:           np.ndarray      # (T,) [s] from the start of the common window
    human_names:    List[str]
    human:          np.ndarray      # (T, J, 3) body point positions [m]
    robot_frames:   List[str]
    robot:          np.ndarray      # (T, F, 3) robot frame origins [m]
    gap:            np.ndarray      # (T,) bool

    def robot_positions(self, names: List[str]) -> np.ndarray:
        """Positions (T, len(names), 3) of the named robot frames."""
        unknown = sorted(set(names) - set(self.robot_frames))
        if unknown:
            raise ValueError(f"Unknown robot frames {unknown}.")
        return self.robot[:, [self.robot_frames.index(name) for name in names]]


def load_recording(path: str | Path, robot: str = "fer", human_group: str = "human") -> Recording:
    """Reads the data folder of one processed recording: the streams of `human_group` and the frames of `robot`."""
    path        = Path(path)
    streams     = json.loads((path / "streams.json").read_text())
    human_names = [name for name, info in streams.items() if info["group"] == human_group]
    if not human_names:
        raise ValueError(f"No streams in group '{human_group}' in {path}.")

    time        = np.array([json.loads(line)["time"] for line in (path / "time.jsonl").open()])
    rows        = [json.loads(line) for line in (path / "groups" / f"{human_group}.jsonl").open()]
    human       = np.array([[row[name]["translation"] for name in human_names] for row in rows])
    flags       = [json.loads(line) for line in (path / "gap_flags.jsonl").open()]
    human_gap   = np.array([any(row[name] for name in human_names) for row in flags])

    poses        = np.load(path / "kinematics" / robot / "frame_poses.npz")
    robot_frames = [name[:-len("_translation")] for name in poses.files if name.endswith("_translation")]
    robot_pos    = np.stack([poses[f"{name}_translation"] for name in robot_frames], axis=1)

    lengths = {len(time), len(human), len(human_gap), len(robot_pos), len(poses["gap_flag"])}
    if len(lengths) != 1:
        raise ValueError(f"Files in {path} have different numbers of samples: {sorted(lengths)}.")

    return Recording(time         = time,
                     human_names  = human_names,
                     human        = human,
                     robot_frames = robot_frames,
                     robot        = robot_pos,
                     gap          = human_gap | poses["gap_flag"])
