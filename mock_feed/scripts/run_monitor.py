"""
The risk monitor on a recording played by the mock feed: feed -> adapter -> monitor, one cycle at a time. Writes the
run file (run.npz) with the result of every cycle and the evaluation against the recording, and prints a summary.
Plotting is separate: risk_monitoring/scripts/plot_run.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from mock_feed import load_feed, to_cycle_input
from risk_monitoring import Capsules, RiskMonitor, RobotCapsules, SSMParameters, to_numpy

ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenario", type=Path, help="Folder of the recording: extracted topics and processed/.")
    p.add_argument("--data", type=Path, help="Processed data folder. Default: the one under <scenario>/processed.")
    p.add_argument("--feed-config", type=Path, default=ROOT / "mock_feed" / "config" / "v5.json")
    p.add_argument("--monitor-config", type=Path, default=ROOT / "risk_monitoring" / "config" / "fer_stage1.json")
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--batch", type=int, default=250, help="Sampled futures computed at once.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--every", type=int, default=1, help="Run only every N-th cycle.")
    p.add_argument("--save-losses", action="store_true", help="Also store the loss of every sampled future.")
    p.add_argument("--out", type=Path, help="Output folder. Default: data/runs/<scenario> in this repository.")
    return p.parse_args()


def data_folder(scenario: Path) -> Path:
    folders = sorted((scenario / "processed").glob("*/*_data"))
    if len(folders) != 1:
        raise ValueError(f"Expected one processed data folder under {scenario / 'processed'}, found "
                         f"{[str(f) for f in folders]}; choose one with --data.")
    return folders[0]


def main() -> None:
    args    = parse_args()
    config  = json.loads(args.monitor_config.read_text())
    feed    = load_feed(args.scenario, args.data or data_folder(args.scenario),
                        json.loads(args.feed_config.read_text()), seed=args.seed)
    start   = feed.start()
    monitor = RiskMonitor(robot_description = start.robot_description,
                          base_pose         = start.base_pose,
                          robot_segments    = RobotCapsules.from_config(config["capsules"]),
                          human_segments    = Capsules.from_config(config["human_segments"]),
                          params            = SSMParameters(**config["ssm"]),
                          alpha             = config["risk"]["alpha"],
                          device            = args.device,
                          batch             = args.batch)
    out = args.out or ROOT / "data" / "runs" / args.scenario.name
    out.mkdir(parents=True, exist_ok=True)

    rows, runtimes = [], []
    for i, cycle in enumerate(feed):
        if i % args.every:
            continue
        cycle_input = to_cycle_input(cycle, monitor.body_points)
        begin  = time.perf_counter()
        result = monitor.step(cycle_input)
        runtimes.append(time.perf_counter() - begin)

        # Evaluation against the recording, with the same cost as the monitor
        order    = [cycle.body_points.index(name) for name in monitor.body_points]
        motion   = monitor.motion(cycle_input.plans[0], cycle_input.joint_state, cycle.sample_times)
        z, d     = (to_numpy(array) for array in monitor.cost(cycle.recorded_future[:, order], motion))
        rows.append({"t": result.t, "var": result.var, "cvar": result.cvar, "passed": result.passed,
                     "gap": cycle.gap, "true_loss": z.max(), "d_now": d[0].min(),
                     **({"losses": result.losses.astype(np.float32)} if args.save_losses else {})})

    run = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    t0  = feed.recording.stamp[0]
    np.savez(out / "run.npz", **run, time=run["t"] - t0, alpha=config["risk"]["alpha"],
             samples=feed.n_samples, window_steps=feed.window_steps, runtime=np.array(runtimes))

    fail, breach = ~run["passed"][:, 0], run["true_loss"] > 0.0
    miss = breach & ~fail
    print(f"{len(rows)} cycles (every {args.every}), {feed.n_samples} sampled futures, {feed.window_steps} steps, "
          f"alpha {config['risk']['alpha']:g}, device {args.device}")
    print(f"Runtime per cycle: median {1e3 * np.median(runtimes):.1f} ms, max {1e3 * np.max(runtimes):.1f} ms")
    print(f"Plan fails (CVaR > 0) in {fail.mean():.1%} of the cycles ({fail[~run['gap']].mean():.1%} outside gaps)")
    print(f"Recorded future inside the separation distance (loss > 0) in {breach.mean():.1%} of the cycles")
    print(f"Misses (recorded loss > 0, CVaR <= 0): {miss.sum()} cycles ({miss[~run['gap']].sum()} outside gaps)")
    print(f"Run file: {out / 'run.npz'}")


if __name__ == "__main__":
    main()
