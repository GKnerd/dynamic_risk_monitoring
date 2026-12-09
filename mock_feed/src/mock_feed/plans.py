import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

from .recording import Recording

# A recorded plan counts as executed when its first point lies this close to the measured arm pose [rad]
START_TOLERANCE = 0.01


@dataclass(frozen=True)
class Trajectory:
    """One joint trajectory, as trajectory_msgs/JointTrajectory: points at `start` + `time_from_start`."""
    joint_names:     List[str]
    start:           float          # [s], in the time of the recorded messages
    time_from_start: np.ndarray     # (P,) [s]
    positions:       np.ndarray     # (P, n) [rad]
    velocities:      np.ndarray     # (P, n) [rad/s]


def load_plans(path: str | Path) -> List[Trajectory]:
    """
    Reads the extracted /display_planned_path topic. The messages carry no start time, so each plan starts at the
    time it was recorded.
    """
    plans = []
    for line in Path(path).open():
        message = json.loads(line)
        joint_trajectory = message["trajectory"][0]["joint_trajectory"]
        points = joint_trajectory["points"]
        plans.append(Trajectory(
            joint_names     = joint_trajectory["joint_names"],
            start           = message["recorded_timestamp"] * 1e-9,
            time_from_start = np.array([p["time_from_start"]["sec"] + p["time_from_start"]["nanosec"] * 1e-9
                                        for p in points]),
            positions       = np.array([p["positions"] for p in points]),
            velocities      = np.array([p["velocities"] for p in points])))
    return plans


def executed_plans(plans: List[Trajectory], recording: Recording) -> List[Trajectory]:
    """
    The plans whose first point matches the measured arm pose at their start, sorted by start. Plans published
    before they run start elsewhere and are left out, as are plans outside the recording.
    """
    executed = []
    for plan in plans:
        if not recording.stamp[0] <= plan.start <= recording.stamp[-1]:
            continue
        missing = sorted(set(plan.joint_names) - set(recording.joint_names))
        if missing:
            raise ValueError(f"Plan joints {missing} are not in the recording.")
        columns = [recording.joint_names.index(name) for name in plan.joint_names]
        measured = np.array([np.interp(plan.start, recording.stamp, recording.q[:, j]) for j in columns])
        if np.abs(plan.positions[0] - measured).max() <= START_TOLERANCE:
            executed.append(plan)
    return sorted(executed, key=lambda plan: plan.start)
