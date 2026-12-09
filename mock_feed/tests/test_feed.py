import json
from pathlib import Path

import numpy as np
import pytest

from mock_feed import executed_plans, load_feed, load_plans, load_recording

T0      = 1000.0                    # first grid stamp [s]
N       = 30                        # grid samples at 15 Hz
URDF    = "<robot name='arm'/>"
CONFIG  = {"window_s": 0.4, "samples": 500, "sigma_m": {"head": 0.1, "hand": 0.2}}


def measured_q(stamp: np.ndarray) -> np.ndarray:
    """Arm pose over time: j1 ramps, j2 stays."""
    return np.column_stack([0.5 * (stamp - T0), np.full_like(stamp, -1.0)])


def gripper(stamp: np.ndarray) -> np.ndarray:
    """Finger joint closing over time."""
    return 0.04 - 0.01 * (stamp - T0)[:, None]


def write_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def plan_message(start: float, first: list, joint_names: list = ("j1", "j2")) -> dict:
    points = [{"positions": first, "velocities": [0.0, 0.0], "time_from_start": {"sec": 0, "nanosec": 0}},
              {"positions": [first[0] + 0.1, first[1]], "velocities": [0.0, 0.0],
               "time_from_start": {"sec": 0, "nanosec": 500_000_000}}]
    return {"trajectory": [{"joint_trajectory": {"joint_names": list(joint_names), "points": points}}],
            "recorded_timestamp": int(round(start * 1e9))}


def make_scenario(folder: Path) -> tuple:
    """Extracted topics in `folder`, processed data in `folder`/data. Returns both folders."""
    data   = folder / "data"
    stamp  = T0 + np.arange(N) / 15
    q      = measured_q(stamp)
    head   = np.column_stack([np.arange(N) * 0.01, np.zeros(N), np.full(N, 1.6)])
    hand   = np.column_stack([np.full(N, 0.5), np.arange(N) * 0.02, np.full(N, 1.0)])

    data.mkdir(parents=True)
    (data / "streams.json").write_text(json.dumps({
        "head": {"group": "human"}, "hand": {"group": "human"},
        "arm_states": {"group": "robot", "channels": {"position": {"labels": ["j1", "j2"]}}},
        "gripper_states": {"group": "robot", "channels": {"position": {"labels": ["f1"]}}}}))
    write_jsonl(data / "time.jsonl", [{"time": s - T0, "stamp": s} for s in stamp])
    write_jsonl(data / "groups" / "human.jsonl", [{"head": {"translation": h.tolist()}, "hand": {"translation": r.tolist()}}
                                                  for h, r in zip(head, hand)])
    write_jsonl(data / "groups" / "robot.jsonl", [{"arm_states": {"position": row.tolist()},
                                                   "gripper_states": {"position": f.tolist()}}
                                                  for row, f in zip(q, gripper(stamp))])
    write_jsonl(data / "gap_flags.jsonl", [{"head": False, "hand": i == 20, "arm_states": i == 25,
                                            "gripper_states": i == 27} for i in range(N)])

    def at(t: float) -> list:
        return measured_q(np.array([t]))[0].tolist()

    write_jsonl(folder / "display_planned_path" / "display_planned_path.jsonl", [
        plan_message(T0 - 1.0, at(T0)),                         # before the recording
        plan_message(T0 + 0.5, at(T0 + 0.5)[::-1], ["j2", "j1"]),   # executed, joints in another order
        plan_message(T0 + 0.6, [2.0, 2.0]),                     # published before it runs: starts elsewhere
        plan_message(T0 + 1.2, at(T0 + 1.2)),                   # executed
    ])
    write_jsonl(folder / "robot_description" / "robot_description.jsonl", [{"data": URDF}])
    return folder, data


def test_load_recording(tmp_path: Path) -> None:
    _, data = make_scenario(tmp_path)
    rec = load_recording(data)

    assert rec.human_names == ["head", "hand"] and rec.joint_names == ["j1", "j2", "f1"]
    assert rec.human.shape == (N, 2, 3) and rec.q.shape == (N, 3)
    np.testing.assert_allclose(rec.q[:, 2:], gripper(rec.stamp))
    np.testing.assert_allclose(rec.stamp - rec.time, T0)
    # Human gap at sample 20, arm gap at sample 25, gripper gap at sample 27
    np.testing.assert_array_equal(np.flatnonzero(rec.gap), [20, 25, 27])


def test_only_executed_plans_inside_the_recording_count(tmp_path: Path) -> None:
    folder, data = make_scenario(tmp_path)
    plans = executed_plans(load_plans(folder / "display_planned_path" / "display_planned_path.jsonl"),
                           load_recording(data))

    assert [plan.start for plan in plans] == pytest.approx([T0 + 0.5, T0 + 1.2])


def test_start_hands_over_the_robot_description(tmp_path: Path) -> None:
    feed = load_feed(*make_scenario(tmp_path), CONFIG)
    start = feed.start()

    assert start.robot_description == URDF
    np.testing.assert_array_equal(start.base_pose, np.eye(4))


def test_cycles_follow_the_grid(tmp_path: Path) -> None:
    feed = load_feed(*make_scenario(tmp_path), CONFIG)
    rec = feed.recording
    cycles = list(feed)

    k = 7                                       # 0.4 s at 15 Hz, both ends
    assert len(cycles) == N - k + 1
    for i, cycle in enumerate(cycles):
        assert cycle.t == rec.stamp[i]
        np.testing.assert_array_equal(cycle.sample_times, rec.stamp[i:i + k])
        assert cycle.gap == bool(rec.gap[i:i + k].any())
    assert cycles[0].body_points == ["head", "hand"]


def test_human_samples_centre_on_the_recorded_future(tmp_path: Path) -> None:
    feed = load_feed(*make_scenario(tmp_path), CONFIG)
    cycle = next(iter(feed))

    assert cycle.human_samples.shape == (500, 7, 2, 3)
    np.testing.assert_allclose(cycle.recorded_future, feed.recording.human[:7], atol=1e-6)
    # Lead 0 is the recorded position; the mean of the samples stays at the recorded future
    np.testing.assert_allclose(cycle.human_samples[:, 0], np.broadcast_to(cycle.recorded_future[0], (500, 2, 3)))
    np.testing.assert_allclose(cycle.human_samples.mean(axis=0), cycle.recorded_future, atol=0.03)


def test_plan_is_a_hold_before_the_first_plan_then_the_latest(tmp_path: Path) -> None:
    feed = load_feed(*make_scenario(tmp_path), CONFIG)
    by_time = {round(cycle.t - T0, 4): cycle.plans for cycle in feed}

    hold = by_time[round(4 / 15, 4)]
    assert len(hold) == 1 and hold[0].start == pytest.approx(T0 + 4 / 15)
    t_hold = np.array([T0 + 4 / 15])
    np.testing.assert_allclose(hold[0].positions, np.hstack([measured_q(t_hold), gripper(t_hold)]))
    np.testing.assert_array_equal(hold[0].velocities, np.zeros((1, 3)))

    assert by_time[round(10 / 15, 4)][0].start == pytest.approx(T0 + 0.5)
    assert by_time[round(17 / 15, 4)][0].start == pytest.approx(T0 + 0.5)
    assert by_time[round(19 / 15, 4)][0].start == pytest.approx(T0 + 1.2)


def test_joint_state_is_the_measured_pose_now(tmp_path: Path) -> None:
    feed = load_feed(*make_scenario(tmp_path), CONFIG)
    for i, cycle in enumerate(feed):
        assert cycle.joint_names == ["j1", "j2", "f1"]
        np.testing.assert_allclose(cycle.joint_positions, feed.recording.q[i])
