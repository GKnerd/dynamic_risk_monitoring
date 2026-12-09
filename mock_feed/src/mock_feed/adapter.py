from typing import List

from risk_monitoring import CycleInput, JointState, Plan

from .feed import FeedCycle


def to_cycle_input(cycle: FeedCycle, body_points: List[str]) -> CycleInput:
    """
    The monitor input of one feed cycle, with the body points in the order the monitor expects. The evaluation
    fields of the cycle are not passed on.
    """
    missing = sorted(set(body_points) - set(cycle.body_points))
    if missing:
        raise ValueError(f"The feed has no body points {missing}.")
    order = [cycle.body_points.index(name) for name in body_points]
    return CycleInput(t             = cycle.t,
                      sample_times  = cycle.sample_times,
                      human_samples = cycle.human_samples[:, :, order],
                      joint_state   = JointState(names=cycle.joint_names, positions=cycle.joint_positions),
                      plans         = [Plan(joint_names     = plan.joint_names,
                                            start           = plan.start,
                                            time_from_start = plan.time_from_start,
                                            positions       = plan.positions,
                                            velocities      = plan.velocities) for plan in cycle.plans])
