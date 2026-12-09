import bisect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List

import numpy as np

from .plans import Trajectory, executed_plans, load_plans
from .predictor import NoisyTruth
from .recording import Recording, load_recording


@dataclass(frozen=True)
class FeedStart:
    """Handed over once, before the first cycle."""
    robot_description:  str            # URDF text
    base_pose:          np.ndarray     # (4, 4) pose of the robot base in the frame of the human positions


@dataclass(frozen=True)
class FeedCycle:
    """
    One cycle. `recorded_future` and `gap` serve the evaluation against the recording only; they are not monitor
    input.
    """
    t:                  float          # [s], in the time of the recorded messages
    sample_times:       np.ndarray     # (K,) [s]
    body_points:        List[str]      # (J,) in the order of `human_samples`
    human_samples:      np.ndarray     # (M, K, J, 3) sampled human futures at `sample_times` [m]
    joint_names:        List[str]      # (n,) in the order of `joint_positions`
    joint_positions:    np.ndarray     # (n,) measured joint positions at `t`
    plans:              List[Trajectory]
    recorded_future:    np.ndarray     # (K, J, 3) [m]
    gap:                bool           # a gap lies inside the window


class MockFeed:
    """
    Plays one processed recording as a feed, one cycle per grid sample whose window ends inside the recording.
    Stands in for the predictor (NoisyTruth on the recorded human motion) and for the planner (the latest executed
    recorded plan, or a hold at the measured pose before the first one).
    """

    def __init__(self, recording: Recording, plans: List[Trajectory], predictor: NoisyTruth, window_steps: int,
                 n_samples: int, robot_description: str, seed: int = 0):
        self.recording          = recording
        self.plans              = executed_plans(plans, recording)
        self.predictor          = predictor
        self.window_steps       = window_steps
        self.n_samples          = n_samples
        self.robot_description  = robot_description
        self.rng                = np.random.default_rng(seed)
        self._starts            = [plan.start for plan in self.plans]
        self._human             = recording.human.astype(np.float32)

    def start(self) -> FeedStart:
        # The processed positions are expressed in the robot base frame
        return FeedStart(robot_description=self.robot_description, base_pose=np.eye(4))

    def __iter__(self) -> Iterator[FeedCycle]:
        k = self.window_steps
        for i in range(len(self.recording.stamp) - k + 1):
            future = self._human[i:i + k]
            yield FeedCycle(t               = float(self.recording.stamp[i]),
                            sample_times    = self.recording.stamp[i:i + k],
                            body_points     = self.recording.human_names,
                            human_samples   = self.predictor.sample(future[None], self.n_samples, self.rng)[0],
                            joint_names     = self.recording.joint_names,
                            joint_positions = self.recording.q[i],
                            plans           = [self._plan(i)],
                            recorded_future = future,
                            gap             = bool(self.recording.gap[i:i + k].any()))

    def _plan(self, i: int) -> Trajectory:
        """The latest executed plan that started at or before sample i; before the first one a hold."""
        t = self.recording.stamp[i]
        latest = bisect.bisect_right(self._starts, t) - 1
        if latest >= 0:
            return self.plans[latest]
        q = self.recording.q[i]
        return Trajectory(joint_names=self.recording.joint_names, start=float(t), time_from_start=np.zeros(1),
                          positions=q[None], velocities=np.zeros((1, len(q))))


def window_steps(recording: Recording, window_s: float) -> int:
    """Grid samples K in a window of `window_s`, both ends included."""
    return int(round(window_s / float(np.median(np.diff(recording.time))))) + 1


def load_feed(scenario_dir: str | Path, data_dir: str | Path, config: Dict[str, Any], seed: int = 0) -> MockFeed:
    """
    `scenario_dir`: the extracted topics of the recording (display_planned_path, robot_description).
    `data_dir`: the processed data folder of the same recording. `config`: window_s, samples, sigma_m.
    """
    scenario_dir = Path(scenario_dir)
    recording    = load_recording(data_dir)
    description  = (scenario_dir / "robot_description" / "robot_description.jsonl").read_text().splitlines()[0]
    return MockFeed(recording         = recording,
                    plans             = load_plans(scenario_dir / "display_planned_path"
                                                   / "display_planned_path.jsonl"),
                    predictor         = NoisyTruth.from_config(config["sigma_m"], recording.human_names),
                    window_steps      = window_steps(recording, config["window_s"]),
                    n_samples         = config["samples"],
                    robot_description = json.loads(description)["data"],
                    seed              = seed)
