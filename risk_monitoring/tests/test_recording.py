import json
from pathlib import Path

import numpy as np

from risk_monitoring import load_recording


def write_processed(path: Path, n: int = 4) -> None:
    """A minimal data folder as written by offline_rosbag_prep: two body points, one joint stream, three frames."""
    (path / "groups").mkdir(parents=True)
    (path / "kinematics" / "fer").mkdir(parents=True)
    streams = {"head": {"group": "human"}, "right_hand": {"group": "human"}, "arm_states": {"group": "robot"}}
    (path / "streams.json").write_text(json.dumps(streams))
    with (path / "time.jsonl").open("w") as f:
        for i in range(n):
            f.write(json.dumps({"time": i / 15}) + "\n")
    with (path / "groups" / "human.jsonl").open("w") as f:
        for i in range(n):
            f.write(json.dumps({"head": {"translation": [0, 0, 1.6 + i], "rotation": [0, 0, 0, 1]},
                                "right_hand": {"translation": [0.5, 0, 1.0], "rotation": [0, 0, 0, 1]}}) + "\n")
    with (path / "gap_flags.jsonl").open("w") as f:
        for i in range(n):
            f.write(json.dumps({"head": False, "right_hand": i == 1, "arm_states": False}) + "\n")
    frames = {f"{name}_translation": np.full((n, 3), k, float) for k, name in enumerate(["universe", "base", "tcp"])}
    gap_flag = np.zeros(n, bool)
    gap_flag[3] = True
    np.savez(path / "kinematics" / "fer" / "frame_poses.npz", gap_flag=gap_flag, **frames)


def test_load_recording(tmp_path: Path) -> None:
    write_processed(tmp_path)
    rec = load_recording(tmp_path)

    assert rec.human_names == ["head", "right_hand"]
    assert rec.human.shape == (4, 2, 3)
    assert rec.human[2, 0, 2] == 3.6
    assert rec.robot_frames == ["universe", "base", "tcp"]
    np.testing.assert_array_equal(rec.robot_positions(["tcp", "base"])[0], [[2, 2, 2], [1, 1, 1]])
    # Human gap at sample 1, robot gap at sample 3
    np.testing.assert_array_equal(rec.gap, [False, True, False, True])
