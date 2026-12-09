from pathlib import Path

import numpy as np
import pytest

from mock_feed import load_feed, to_cycle_input
from test_feed import CONFIG, make_scenario


def test_cycle_input_in_the_monitor_order(tmp_path: Path) -> None:
    feed  = load_feed(*make_scenario(tmp_path), CONFIG)
    cycle = next(iter(feed))
    cycle_input = to_cycle_input(cycle, ["hand", "head"])

    assert cycle.body_points == ["head", "hand"]
    np.testing.assert_array_equal(cycle_input.human_samples, cycle.human_samples[:, :, [1, 0]])
    assert cycle_input.t == cycle.t
    np.testing.assert_array_equal(cycle_input.sample_times, cycle.sample_times)
    assert cycle_input.joint_state.names == cycle.joint_names
    np.testing.assert_array_equal(cycle_input.joint_state.positions, cycle.joint_positions)

    plan, source = cycle_input.plans[0], cycle.plans[0]
    assert (plan.joint_names, plan.start) == (source.joint_names, source.start)
    for field in ("time_from_start", "positions", "velocities"):
        np.testing.assert_array_equal(getattr(plan, field), getattr(source, field))
    # The evaluation fields stay with the feed
    assert not hasattr(cycle_input, "recorded_future") and not hasattr(cycle_input, "gap")


def test_missing_body_point_fails(tmp_path: Path) -> None:
    cycle = next(iter(load_feed(*make_scenario(tmp_path), CONFIG)))
    with pytest.raises(ValueError, match="pelvis"):
        to_cycle_input(cycle, ["head", "pelvis"])
